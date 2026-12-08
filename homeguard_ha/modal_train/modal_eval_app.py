"""Modal single-GPU evaluator for HomeGuard-HA base, LoRA, and merged `gpt-oss-20b` checkpoints.

Uses `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with the Modal Image Builder 2025.06+
fix (installing `modal==<version>` cleanly while preserving the image's `PYTHONPATH` patches)
and runs `python3 -m homeguard_ha.probe_roi run` inside the container against localhost vLLM.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

from homeguard_ha.modal_train.checkpoint_sync import download_checkpoint_from_hf, latest_complete_checkpoint

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

MODAL_DIR = Path(__file__).resolve().parent
HOMEGUARD_DIR = MODAL_DIR.parent
REPO_ROOT = HOMEGUARD_DIR.parent
RAW_DATA_DIR = REPO_ROOT / "data" / "homeguard_v3"

RUNS_VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
HF_CACHE_VOLUME = modal.Volume.from_name("hf-cache", create_if_missing=True)

app = modal.App("homeguard-ha-eval")

_HOMEGUARD_IGNORE = [
    ".ruff_cache",
    ".ruff_cache/**",
    "__pycache__",
    "**/__pycache__",
    "*.pyc",
    "tests",
    "tests/**",
    "research/probe_*",
    "research/*.json",
]

EVAL_IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'pyyaml>=6.0' 'pydantic>=2.6.4' 'jinja2>=3.1' 'huggingface-hub>=1.0'"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/hf",
            "HF_DATASETS_CACHE": "/mnt/hf/datasets",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        HOMEGUARD_DIR,
        remote_path="/opt/homeguard_eval/homeguard_ha",
        ignore=_HOMEGUARD_IGNORE,
    )
    .add_local_file(
        REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja",
        remote_path="/opt/homeguard_eval/gpt-oss-harmony.jinja",
    )
)

for _fname in ("dev_probe.jsonl", "eval_locked.jsonl", "eval_hard.jsonl", "unseen_patterns.jsonl"):
    _path = RAW_DATA_DIR / _fname
    if _path.is_file():
        EVAL_IMAGE = EVAL_IMAGE.add_local_file(_path, remote_path=f"/opt/homeguard_eval/data/{_fname}")


def _wait_health(url: str, proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
            raise RuntimeError(f"Eval vLLM exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    raise TimeoutError(f"Eval vLLM failed health check after {timeout_s}s.")


def _eval_impl(
    *,
    run_name: str,
    split: str,
    step: str,
    mode: str,
    hf_checkpoint_repo: str,
    trials: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Serve base, LoRA adapter, or merged checkpoint on vLLM and run `probe_roi.py`."""
    Path("/mnt/hf/datasets").mkdir(parents=True, exist_ok=True)
    eval_out_dir = Path("/mnt/halo/evals") / f"{run_name}-{mode}-step{step}"
    eval_out_dir.mkdir(parents=True, exist_ok=True)

    dataset_map = {
        "dev_probe": Path("/opt/homeguard_eval/data/dev_probe.jsonl"),
        "eval_locked": Path("/opt/homeguard_eval/data/eval_locked.jsonl"),
        "eval_hard": Path("/opt/homeguard_eval/data/eval_hard.jsonl"),
        "unseen_patterns": Path("/opt/homeguard_eval/data/unseen_patterns.jsonl"),
    }
    if split not in dataset_map:
        raise ValueError(f"Unsupported split {split!r}; expected one of {sorted(dataset_map)}")
    dataset_path = dataset_map[split]
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Split file missing in container: {dataset_path}")

    base_model = "unsloth/gpt-oss-20b-BF16"
    served_model = base_model
    vllm_args = [
        "vllm",
        "serve",
    ]

    if mode == "base":
        vllm_args.append(base_model)
    elif mode in {"lora", "merged"}:
        ckpt_root = Path("/mnt/halo/checkpoints") / run_name
        ckpt_dir: Path | None = None
        if mode == "merged":
            merged_dir = Path("/mnt/halo/merged") / f"{run_name}-step{step}"
            if not merged_dir.is_dir():
                raise FileNotFoundError(f"Merged checkpoint dir not found: {merged_dir}")
            vllm_args.append(str(merged_dir))
            served_model = str(merged_dir)
        else:
            if step.lower() == "latest":
                latest = latest_complete_checkpoint(ckpt_root)
                ckpt_dir = latest[1] if latest else None
            else:
                candidate = ckpt_root / f"checkpoint-{int(step)}"
                if candidate.is_dir():
                    ckpt_dir = candidate
            if ckpt_dir is None and hf_checkpoint_repo:
                ckpt_dir = download_checkpoint_from_hf(
                    repo_id=hf_checkpoint_repo,
                    run_name=run_name,
                    dest_root=ckpt_root,
                    step=step,
                )
            if ckpt_dir is None:
                raise FileNotFoundError(f"Could not find LoRA checkpoint for run={run_name} step={step}")

            adapter_name = f"homeguard-{step}"
            vllm_args.extend(
                [
                    base_model,
                    "--enable-lora",
                    "--max-lora-rank",
                    "64",
                    "--lora-modules",
                    f"{adapter_name}={ckpt_dir}",
                ]
            )
            served_model = adapter_name
    else:
        raise ValueError(f"Unsupported eval mode {mode!r}; expected base, lora, or merged.")

    chat_template = "/opt/homeguard_eval/gpt-oss-harmony.jinja"
    vllm_args.extend(
        [
            "--port",
            "8000",
            "--host",
            "127.0.0.1",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "32768",
            "--gpu-memory-utilization",
            "0.90",
            "--chat-template",
            chat_template,
            "--enable-auto-tool-choice",
            "--tool-parser-plugin",
            "/opt/gpt_oss_text_tool_parser.py",
            "--tool-call-parser",
            "gpt_oss_text",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
            "--enable-prefix-caching",
        ]
    )

    vllm_log = eval_out_dir / f"vllm_{split}.log"
    vllm_proc: subprocess.Popen[Any] | None = None
    try:
        with vllm_log.open("w", encoding="utf-8") as lfh:
            vllm_proc = subprocess.Popen(vllm_args, stdout=lfh, stderr=subprocess.STDOUT)
        _wait_health("http://127.0.0.1:8000", vllm_proc, vllm_log, timeout_s=600)

        traces_path = eval_out_dir / f"{split}_traces.jsonl"
        report_path = eval_out_dir / f"{split}_report.json"
        probe_env = {**os.environ, "PYTHONPATH": "/opt/homeguard_eval"}
        probe_cmd = [
            "python3",
            "-m",
            "homeguard_ha.probe_roi",
            "run",
            "--dataset",
            str(dataset_path),
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            served_model,
            "--api-key-env",
            "VLLM_NO_KEY",
            "--trials",
            str(trials),
            "--temperature",
            str(temperature),
            "--max-tokens",
            str(max_tokens),
            "--reasoning-effort",
            reasoning_effort,
            "--concurrency",
            str(concurrency),
            "--out-traces",
            str(traces_path),
            "--out-report",
            str(report_path),
        ]
        subprocess.run(probe_cmd, env=probe_env, check=True)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return {"split": split, "served_model": served_model, "report_path": str(report_path), "report": report}
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
        RUNS_VOLUME.commit()
        HF_CACHE_VOLUME.commit()


@app.function(
    image=EVAL_IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": RUNS_VOLUME, "/mnt/hf": HF_CACHE_VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_b200(**kwargs: Any) -> dict[str, Any]:
    """Run checkpoint evaluation on 1x B200."""
    return _eval_impl(**kwargs)


@app.function(
    image=EVAL_IMAGE,
    gpu="H200",
    volumes={"/mnt/halo": RUNS_VOLUME, "/mnt/hf": HF_CACHE_VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_h200(**kwargs: Any) -> dict[str, Any]:
    """Run checkpoint evaluation on 1x H200."""
    return _eval_impl(**kwargs)


@app.local_entrypoint()
def main(
    gpu: str = "b200",
    run_name: str = "homeguard-gptoss20b-run1",
    split: str = "dev_probe",
    step: str = "latest",
    mode: str = "lora",
    hf_checkpoint_repo: str = "",
    trials: int = 3,
    temperature: float = 0.6,
    max_tokens: int = 4096,
    concurrency: int = 8,
    reasoning_effort: str = "medium",
    dry_run: bool = False,
) -> None:
    """Evaluate base, LoRA, or merged HomeGuard-HA checkpoints on 1x Modal GPU."""
    gpu_key = gpu.strip().lower()
    if gpu_key not in {"b200", "h200"}:
        raise ValueError(f"--gpu must be 'b200' or 'h200', got {gpu!r}")

    payload = {
        "run_name": run_name,
        "split": split,
        "step": step,
        "mode": mode,
        "hf_checkpoint_repo": hf_checkpoint_repo,
        "trials": trials,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "reasoning_effort": reasoning_effort,
    }
    sys.stdout.write(json.dumps({"gpu": gpu_key, **payload}, indent=2) + "\n")
    if dry_run:
        return

    fn = eval_b200 if gpu_key == "b200" else eval_h200
    res = fn.remote(**payload)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
