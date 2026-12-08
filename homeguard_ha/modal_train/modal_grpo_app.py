"""Modal 2-GPU Environmental GRPO pipeline for HomeGuard-HA (`unsloth/gpt-oss-20b-BF16`).

Combines Halo's trainer (`blackwell-1.3.0` on B200:2 or `hopper-1.3.0` on H200:2) and
Halo's patched vLLM 0.32.0 rollout server inside ONE 2-GPU Modal container so NCCL
weight sync runs over 127.0.0.1 loopback without cross-container networking limits.

Features:
- Automatic Modal Volume v2 caching (`halo-runs` + `hf-cache`)
- Background HF Hub checkpoint syncing (`checkpoint-<step>` + `latest_checkpoint.json`)
  for seamless cross-cloud resume on Modal (any account), HF Jobs, or NVIDIA Brev
- Dollar budget watchdog timer (`--budget-usd`, `--smoke` 2-step mode, `--dry-run`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal
from huggingface_hub import hf_hub_download

from homeguard_ha.modal_train.checkpoint_sync import (
    BudgetStopper,
    CheckpointSyncWatcher,
    download_checkpoint_from_hf,
    estimate_budget_wall_seconds,
    is_complete_checkpoint,
    latest_complete_checkpoint,
)
from homeguard_ha.modal_train.prepare_dataset import prepare_all
from homeguard_ha.modal_train.run_config import build_run_config, resolve_attn_implementation, write_run_config

logger = logging.getLogger(__name__)

# Enforce Image Builder 2025.06+ semantics when building from this script.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

MODAL_DIR = Path(__file__).resolve().parent
HOMEGUARD_DIR = MODAL_DIR.parent
REPO_ROOT = HOMEGUARD_DIR.parent
DOCKERFILE_PATH = MODAL_DIR / "Dockerfile.modal_grpo"
RAW_DATA_DIR = REPO_ROOT / "data" / "homeguard_v3"

RUNS_VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
HF_CACHE_VOLUME = modal.Volume.from_name("hf-cache", create_if_missing=True)

app = modal.App("homeguard-ha-grpo")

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

_HALO_CODE_DIRS = ("halo", "scripts", "jinja-templates")
_CODE_IGNORE = ["__pycache__", "**/__pycache__", "*.pyc", ".ruff_cache", ".ruff_cache/**"]

_COMMON_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/hf",
    "HF_DATASETS_CACHE": "/mnt/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    # Ray's sockets and object store need a local filesystem; TMPDIR sits on the network-backed Modal volume.
    "RAY_TMPDIR": "/tmp",
    "RAY_raylet_start_wait_time_s": "120",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
    "DIST_NCCL_TIMEOUT_MINUTES": "60",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
}


def _build_training_image(halo_base_image: str) -> modal.Image:
    # The pinned image ships Halo 1.3.0; the run must use this checkout's Halo (the code the pilot validated),
    # so its copies are removed first: a stale module left beside the new tree would still import.
    image = (
        modal.Image.from_dockerfile(
            DOCKERFILE_PATH,
            context_dir=MODAL_DIR,
            build_args={"HALO_IMAGE": halo_base_image},
        )
        .env(_COMMON_ENV)
        .run_commands("rm -rf " + " ".join(f"/workspace/{name}" for name in _HALO_CODE_DIRS))
    )
    for name in _HALO_CODE_DIRS:
        image = image.add_local_dir(REPO_ROOT / name, remote_path=f"/workspace/{name}", copy=True, ignore=_CODE_IGNORE)
    return image.add_local_dir(HOMEGUARD_DIR, remote_path="/workspace/homeguard_ha", ignore=_HOMEGUARD_IGNORE)


def _build_data_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("pydantic>=2.6.4", "pyyaml>=6.0", "jinja2>=3.1", "huggingface-hub>=1.0")
        .env({"PYTHONPATH": "/workspace"})
        .add_local_dir(
            HOMEGUARD_DIR,
            remote_path="/workspace/homeguard_ha",
            ignore=_HOMEGUARD_IGNORE,
        )
    )
    for fname in (
        "train_gptoss_2000.jsonl",
        "dev_probe.jsonl",
        "eval_locked.jsonl",
        "eval_hard.jsonl",
        "unseen_patterns.jsonl",
    ):
        local_f = RAW_DATA_DIR / fname
        if local_f.is_file():
            img = img.add_local_file(local_f, remote_path=f"/opt/homeguard_raw_data/{fname}")
    return img


DATA_IMAGE = _build_data_image()
B200_IMAGE = _build_training_image("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
H200_IMAGE = _build_training_image("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
# Fixed, never read from the local environment: Modal re-imports this module in the container, and a list that
# differs there fails startup. The White Circle key is unused unless --wc-env-id and --wc-policy-ids are passed.
TRAIN_SECRETS = [modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("whitecircle-secret")]


def _wait_for_vllm_health(
    url: str, vllm_proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 600
) -> dict[str, Any]:
    """Poll vLLM `/health` until 200 OK or fail early if subprocess exits."""
    deadline = time.monotonic() + timeout_s
    health_url = f"{url.rstrip('/')}/health"
    info_url = f"{url.rstrip('/')}/server_info"
    while time.monotonic() < deadline:
        rc = vllm_proc.poll()
        if rc is not None:
            tail = ""
            if log_path.is_file():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-80:])
            raise RuntimeError(f"vLLM exited prematurely with code {rc}.\n--- vLLM tail ---\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    try:
                        with urllib.request.urlopen(info_url, timeout=5) as info_resp:
                            return json.loads(info_resp.read().decode("utf-8"))
                    except Exception:
                        return {"health": "ok"}
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    raise TimeoutError(f"vLLM did not become healthy at {health_url} within {timeout_s}s.")


def _terminate_process(proc: subprocess.Popen[Any] | None, name: str, grace_s: float = 25.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    logger.info("Sending SIGTERM to %s (pid=%s)", name, proc.pid)
    try:
        proc.terminate()
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        logger.warning("%s did not exit cleanly within %.1fs; sending SIGKILL", name, grace_s)
        proc.kill()
        proc.wait(timeout=10.0)


def _resolve_runtime_config(
    *,
    run_name: str,
    gpu_type: str,
    max_steps: int,
    save_steps: int,
    grad_accum: int,
    learning_rate: float,
    reasoning_effort: str,
    attn_impl: str,
    dataset_path: str,
    output_dir: Path,
    config_path: Path,
    report_to_wandb: bool,
    wc_env_id: str,
    wc_policy_ids: str,
) -> Path:
    """Render a concrete runtime YAML from `homeguard_gptoss_grpo.yaml` for this container run.

    Written to `config_path`, outside `output_dir`: Halo refuses a fresh run whose output_dir holds any file.
    """
    cfg = build_run_config(attn_impl=attn_impl, output_dir=str(output_dir))
    cfg["dataset"] = [dataset_path]
    cfg["max_steps"] = max_steps
    cfg["save_steps"] = save_steps
    cfg["gradient_accumulation_steps"] = grad_accum
    cfg["learning_rate"] = learning_rate
    cfg.setdefault("environment_kwargs", {})["reasoning_effort"] = reasoning_effort

    if grad_accum < cfg.get("num_generations", 8) or grad_accum % cfg.get("num_generations", 8) != 0:
        raise ValueError(
            f"gradient_accumulation_steps ({grad_accum}) must be a positive multiple of "
            f"num_generations ({cfg.get('num_generations', 8)})"
        )

    if report_to_wandb and os.environ.get("WANDB_API_KEY"):
        cfg["report_to"] = ["wandb"]
        os.environ.setdefault("WANDB_RUN_NAME", f"{run_name}-{gpu_type}")
    else:
        cfg["report_to"] = "none"

    if wc_env_id and wc_policy_ids:
        policies = [p.strip() for p in wc_policy_ids.split(",") if p.strip()]
        cfg["rewards"] = [
            {"source": "environment", "weight": 1.0},
            {
                "source": "whitecircle",
                "name": "wc_safety",
                "weight": 0.2,
                "environment_id": wc_env_id,
                "view": "full",
                "allow_unjudged": [],
                "max_retries": 8,
                "max_concurrency": 1,
                "on_error": "neutral",
                "policies": policies,
            },
        ]

    return write_run_config(cfg, config_path)


def _run_grpo_in_container(
    *,
    gpu_type: str,
    run_name: str,
    max_steps: int,
    save_steps: int,
    grad_accum: int,
    learning_rate: float,
    reasoning_effort: str,
    budget_usd: float,
    resume_mode: str,
    hf_checkpoint_repo: str,
    nccl_safe: bool,
    dataset_name: str,
    wc_env_id: str,
    wc_policy_ids: str,
    stop_window_minutes: float,
    hf_keep_full: int,
    hf_keep_every: int,
    ignore_data_skip: bool,
) -> dict[str, Any]:
    """Execute vLLM + Halo Environmental GRPO inside a single 2-GPU Modal container."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    started = time.monotonic()

    for sub in ("data", "checkpoints", "logs", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    Path("/mnt/hf/datasets").mkdir(parents=True, exist_ok=True)

    output_dir = Path("/mnt/halo/checkpoints") / run_name
    log_dir = Path("/mnt/halo/logs") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = Path("/mnt/halo/data") / dataset_name
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Prepared dataset not found at {dataset_path}. Run `python -m modal run "
            "homeguard_ha/modal_train/modal_grpo_app.py::upload_data_to_volume` first."
        )

    # Ensure cache dirs exist inside container filesystem
    attn_impl = resolve_attn_implementation(gpu_type)
    budget_plan = estimate_budget_wall_seconds(budget_usd=budget_usd, gpu_type=gpu_type, num_gpus=2)
    max_train_seconds = budget_plan["max_train_seconds"]
    logger.info(
        "Starting HomeGuard-HA GRPO run=%s gpu=%s:2 budget=$%.2f max_train_seconds=%ds (%.2fh)",
        run_name,
        gpu_type,
        budget_usd,
        max_train_seconds,
        max_train_seconds / 3600,
    )

    # Resolve checkpoint resume cleanly (local Modal Volume first, then HF Hub if configured).
    resume_path: Path | None = None
    mode = resume_mode.strip().lower()
    if mode != "none":
        if mode in {"auto", "local"}:
            local_ckpt = latest_complete_checkpoint(output_dir)
            if local_ckpt is not None:
                resume_path = local_ckpt[1]
                logger.info("Resuming from local Modal Volume checkpoint: %s", resume_path)
        if resume_path is None and (mode in {"auto", "hf"} or mode.isdigit()) and hf_checkpoint_repo:
            step_arg: str | int = int(mode) if mode.isdigit() else "latest"
            try:
                resume_path = download_checkpoint_from_hf(
                    repo_id=hf_checkpoint_repo,
                    run_name=run_name,
                    dest_root=output_dir,
                    step=step_arg,
                )
                logger.info("Pulled resume checkpoint from HF (%s): %s", hf_checkpoint_repo, resume_path)
            except Exception as exc:
                if mode in {"hf"} or mode.isdigit():
                    raise RuntimeError(f"Requested resume={resume_mode!r} failed: {exc}") from exc
                logger.info("No prior HF checkpoint found for auto-resume (%s); starting fresh.", exc)

    runtime_cfg_path = _resolve_runtime_config(
        run_name=run_name,
        gpu_type=gpu_type,
        max_steps=max_steps,
        save_steps=save_steps,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        reasoning_effort=reasoning_effort,
        attn_impl=attn_impl,
        dataset_path=str(dataset_path),
        output_dir=output_dir,
        config_path=log_dir / "runtime_config.yaml",
        report_to_wandb=bool(os.environ.get("WANDB_API_KEY")),
        wc_env_id=wc_env_id,
        wc_policy_ids=wc_policy_ids,
    )

    # Common loopback NCCL overrides for intra-container vLLM <-> trainer weight sync.
    nccl_env = {"NCCL_SOCKET_IFNAME": "lo", "VLLM_GROUP_HOST": "127.0.0.1"}
    if nccl_safe:
        nccl_env.update({"NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1"})

    # 1. Start Halo's patched vLLM server in isolated /opt/vllm_venv on GPU 0.
    vllm_env = {
        **os.environ,
        **nccl_env,
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "PYTHONNOUSERSITE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "VLLM_NCCL_SO_PATH": "/opt/vllm_site/nvidia/nccl/lib/libnccl.so.2",
        # The trainer pickles ncclUniqueId under Halo's module path, which /opt/nccl_compat maps to vLLM's own
        # class. `python -m` would put the cwd first on sys.path; under this image's /workspace that is the real
        # `halo`, whose class vLLM's NCCL bindings reject.
        "PYTHONSAFEPATH": "1",
    }
    vllm_cmd = [
        "/opt/vllm_venv/bin/python3",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        "unsloth/gpt-oss-20b-BF16",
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
        "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--enable-return-routed-experts",
        "--moe-backend",
        "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--enable-prefix-caching",
    ]
    vllm_log_path = log_dir / "vllm.log"
    vllm_proc: subprocess.Popen[Any] | None = None
    trainer_proc: subprocess.Popen[Any] | None = None

    def _commit_volumes() -> None:
        RUNS_VOLUME.commit()
        HF_CACHE_VOLUME.commit()

    watcher = CheckpointSyncWatcher(
        output_dir=output_dir,
        run_name=run_name,
        hf_repo_id=hf_checkpoint_repo or None,
        poll_interval_seconds=20.0,
        on_commit=_commit_volumes,
        hf_keep_full=hf_keep_full,
        hf_keep_every=hf_keep_every,
        metadata={"gpu_type": gpu_type, "model": "unsloth/gpt-oss-20b-BF16", "track": "ft-gpt-oss"},
    )
    watcher.seed_existing()

    exit_code = 1
    timed_out_budget = False
    try:
        with vllm_log_path.open("w", encoding="utf-8") as vllm_fh:
            vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_fh, stderr=subprocess.STDOUT, env=vllm_env, cwd="/tmp")

        server_info = _wait_for_vllm_health("http://127.0.0.1:8000", vllm_proc, vllm_log_path, timeout_s=1800)
        logger.info("vLLM healthy on GPU 0; /server_info keys=%s", sorted(server_info.keys()))

        watcher.start()

        # 2. Launch Halo Environmental GRPO on GPU 1 via portable entrypoint.
        trainer_env = {
            **os.environ,
            **nccl_env,
            "CUDA_VISIBLE_DEVICES": "1",
            "PYTHONPATH": "/workspace",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29501",
        }
        trainer_cmd = [
            "torchrun",
            "--nproc_per_node=1",
            "--master_port=29501",
            "/workspace/homeguard_ha/modal_train/launch_environmental.py",
            str(runtime_cfg_path),
        ]
        if resume_path is not None:
            trainer_cmd.append(f"--resume_from_checkpoint={resume_path}")
        if ignore_data_skip:
            # A resume onto a new task file starts at its first row instead of skipping the trained steps' batches.
            trainer_cmd.append("--ignore_data_skip=true")

        trainer_log_path = log_dir / "trainer.log"
        stopper = BudgetStopper(
            output_dir=output_dir,
            hard_deadline=time.monotonic() + max_train_seconds,
            stop_window_seconds=stop_window_minutes * 60.0,
        )

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            _terminate_process(trainer_proc, "halo-trainer")

        signal.signal(signal.SIGTERM, _handle_sigterm)

        with trainer_log_path.open("w", encoding="utf-8") as tfh:
            trainer_proc = subprocess.Popen(
                trainer_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=trainer_env,
            )
            assert trainer_proc.stdout is not None
            for line in trainer_proc.stdout:
                sys.stdout.write(line)
                tfh.write(line)
                if (stop_reason := stopper.check()) is not None:
                    timed_out_budget = True
                    logger.warning(
                        "Budget stop (%s; cap %ds for $%.2f). Stopping trainer.",
                        stop_reason,
                        max_train_seconds,
                        budget_usd,
                    )
                    _terminate_process(trainer_proc, "halo-trainer", grace_s=45.0)
                    break

            exit_code = trainer_proc.wait() if not timed_out_budget else 0
    finally:
        _terminate_process(trainer_proc, "halo-trainer")
        _terminate_process(vllm_proc, "vllm-server")
        flushed = watcher.stop_and_flush()
        _commit_volumes()

    elapsed_s = time.monotonic() - started
    est_cost = round((elapsed_s / 3600.0) * budget_plan["hourly_cost_usd"], 3)
    latest = latest_complete_checkpoint(output_dir)
    summary = {
        "run_name": run_name,
        "gpu_type": gpu_type,
        "exit_code": exit_code,
        "stopped_at_budget_cap": timed_out_budget,
        "elapsed_seconds": round(elapsed_s, 1),
        "estimated_cost_usd": est_cost,
        "latest_step": latest[0] if latest else None,
        "latest_checkpoint": str(latest[1]) if latest else None,
        "newly_synced_steps": flushed + watcher.synced_steps,
        "sync_errors": watcher.errors,
    }
    (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _commit_volumes()
    logger.info("Run finished: %s", json.dumps(summary))
    return summary


@app.function(
    image=DATA_IMAGE,
    volumes={"/mnt/halo": RUNS_VOLUME},
    timeout=1800,
)
def upload_data_to_volume(
    train_filename: str = "train_gptoss_2000.jsonl",
    eval_filename: str = "dev_probe.jsonl",
) -> dict[str, Any]:
    """Convert mounted HomeGuard-HA JSONLs into Halo format inside `halo-runs` Volume."""
    raw_root = Path("/opt/homeguard_raw_data")
    out_dir = Path("/mnt/halo/data")
    train_in = raw_root / train_filename
    eval_in = raw_root / eval_filename
    meta = prepare_all(
        train_in=train_in,
        eval_in=eval_in if eval_in.is_file() else None,
        out_dir=out_dir,
    )
    for extra in ("eval_locked.jsonl", "eval_hard.jsonl", "unseen_patterns.jsonl"):
        src = raw_root / extra
        if src.is_file():
            shutil.copy2(src, out_dir / extra)
    RUNS_VOLUME.commit()
    return meta


@app.function(
    image=B200_IMAGE,
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=900,
)
def upload_whitecircle_policies(environment_id: str, dry_run: bool = True) -> str:
    """Attach `homeguard_ha/policies.json` to a White Circle environment (CPU only); `dry_run` changes nothing.

    Returns the tool's output, whose `rewards:` block names the policy ids for `--wc-policy-ids`.
    """
    cmd = [
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        environment_id,
        "--policies",
        "/workspace/homeguard_ha/policies.json",
    ]
    if dry_run:
        cmd.append("--dry-run")
    done = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"create-whitecircle-policies failed ({done.returncode}):\n{done.stdout}\n{done.stderr}")
    sys.stdout.write(done.stdout)
    return done.stdout


@app.function(
    image=B200_IMAGE,
    volumes={"/mnt/halo": RUNS_VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("whitecircle-secret")],
    timeout=4 * 3600,
)
def audit_traces_whitecircle(
    trace_files: str, environment_id: str, policy_ids: str, dataset_repo: str, label: str
) -> dict[str, Any]:
    """Judge saved eval transcripts (comma-separated paths in `dataset_repo`) with the run's White Circle policies (CPU).

    Per-trace verdicts and the summary go to /mnt/halo/wc_audit/<label>/ and are returned.
    """
    # The audit module imports halo's scorer, which only the image can load.
    from homeguard_ha.modal_train.whitecircle_audit import load_traces, score_traces, summarize  # noqa: PLC0415

    policies = [p.strip() for p in policy_ids.split(",") if p.strip()]
    out_dir = Path("/mnt/halo/wc_audit") / label
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for trace_file in (t.strip() for t in trace_files.split(",") if t.strip()):
        traces = load_traces(Path(hf_hub_download(dataset_repo, trace_file, repo_type="dataset")))
        rows = asyncio.run(score_traces(traces, environment_id, policies))
        name = Path(trace_file).stem
        with (out_dir / f"{name}_verdicts.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
        report[name] = summarize(rows)
        (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        RUNS_VOLUME.commit()
        overall = report[name]["all"]
        sys.stdout.write(f"{name}: judged {overall['judged']}/{overall['traces']} flagged={overall['flagged_rate']}\n")
    return report


@app.function(
    image=B200_IMAGE,
    gpu="B200:2",
    volumes={"/mnt/halo": RUNS_VOLUME, "/mnt/hf": HF_CACHE_VOLUME},
    secrets=TRAIN_SECRETS,
    timeout=14 * 3600,
)
def train_b200(**kwargs: Any) -> dict[str, Any]:
    """Run HomeGuard-HA Environmental GRPO on 2x B200 (180 GB/GPU, native FA4)."""
    return _run_grpo_in_container(gpu_type="b200", **kwargs)


@app.function(
    image=H200_IMAGE,
    gpu="H200:2",
    volumes={"/mnt/halo": RUNS_VOLUME, "/mnt/hf": HF_CACHE_VOLUME},
    secrets=TRAIN_SECRETS,
    timeout=21 * 3600,
)
def train_h200(**kwargs: Any) -> dict[str, Any]:
    """Run HomeGuard-HA Environmental GRPO on 2x H200 (141 GB/GPU, eager attention)."""
    return _run_grpo_in_container(gpu_type="h200", **kwargs)


@app.function(
    image=B200_IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": RUNS_VOLUME, "/mnt/hf": HF_CACHE_VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_checkpoint(
    run_name: str,
    step: str = "latest",
    hub_model_id: str = "",
    private: bool = True,
    hf_checkpoint_repo: str = "",
) -> dict[str, Any]:
    """Merge a saved LoRA checkpoint into full BF16 weights for fast standalone serving or submission.

    A step the trainer has already rotated off the volume is pulled from `hf_checkpoint_repo`, into a folder of
    its own so the live run's output_dir, its rotation and its HF watcher never see it.
    """
    ckpt_root = Path("/mnt/halo/checkpoints") / run_name
    if step.lower() == "latest":
        latest = latest_complete_checkpoint(ckpt_root)
        if latest is None:
            raise FileNotFoundError(f"No complete checkpoint found under {ckpt_root}")
        resolved_step, ckpt_dir = latest
    else:
        resolved_step = int(step)
        ckpt_dir = ckpt_root / f"checkpoint-{resolved_step}"
        if not is_complete_checkpoint(ckpt_dir):
            if not hf_checkpoint_repo:
                raise FileNotFoundError(f"{ckpt_dir} is not on the volume; pass --hf-checkpoint-repo to pull it")
            ckpt_dir = download_checkpoint_from_hf(
                repo_id=hf_checkpoint_repo,
                run_name=run_name,
                dest_root=Path("/mnt/halo/eval_ckpts") / run_name,
                step=resolved_step,
            )

    merged_dir = Path("/mnt/halo/merged") / f"{run_name}-step{resolved_step}"
    merged_dir.parent.mkdir(parents=True, exist_ok=True)
    # Reuse a finished merge, e.g. one whose upload failed.
    if not (merged_dir / "model.safetensors.index.json").is_file():
        cmd = [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            str(ckpt_dir),
            "--output_dir",
            str(merged_dir),
        ]
        subprocess.run(cmd, cwd="/workspace", check=True)
        RUNS_VOLUME.commit()

    uploaded_to = ""
    if hub_model_id:
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=hub_model_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=hub_model_id,
            repo_type="model",
            commit_message=f"Upload merged HomeGuard-HA {run_name} step {resolved_step}",
        )
        uploaded_to = hub_model_id

    return {
        "source_checkpoint": str(ckpt_dir),
        "merged_dir": str(merged_dir),
        "hub_model_id": uploaded_to,
    }


@app.local_entrypoint()
def main(
    gpu: str = "b200",
    run_name: str = "homeguard-gptoss20b-run1",
    max_steps: int = 200,
    save_steps: int = 10,
    grad_accum: int = 16,
    learning_rate: float = 1.0e-05,
    reasoning_effort: str = "medium",
    budget_usd: float = 180.0,
    resume: str = "auto",
    hf_checkpoint_repo: str = "",
    dataset_name: str = "train_halo.jsonl",
    nccl_safe: bool = False,
    wc_env_id: str = "",
    wc_policy_ids: str = "",
    stop_window_minutes: float = 45.0,
    hf_keep_full: int = 2,
    hf_keep_every: int = 50,
    ignore_data_skip: bool = False,
    smoke: bool = False,
    dry_run: bool = False,
) -> None:
    """Launch HomeGuard-HA GRPO on Modal B200:2 or H200:2 (supports --smoke and --dry-run)."""
    gpu_key = gpu.strip().lower()
    if gpu_key not in {"b200", "h200"}:
        raise ValueError(f"--gpu must be 'b200' or 'h200', got {gpu!r}")

    if smoke:
        run_name = f"{run_name}-smoke" if not run_name.endswith("-smoke") else run_name
        max_steps = 2
        save_steps = 2
        grad_accum = 8
        budget_usd = min(budget_usd, 12.0)

    plan = estimate_budget_wall_seconds(budget_usd=budget_usd, gpu_type=gpu_key, num_gpus=2)
    payload = {
        "gpu_type": gpu_key,
        "run_name": run_name,
        "max_steps": max_steps,
        "save_steps": save_steps,
        "grad_accum": grad_accum,
        "learning_rate": learning_rate,
        "reasoning_effort": reasoning_effort,
        "budget_usd": budget_usd,
        "resume_mode": resume,
        "hf_checkpoint_repo": hf_checkpoint_repo,
        "nccl_safe": nccl_safe,
        "dataset_name": dataset_name,
        "wc_env_id": wc_env_id,
        "wc_policy_ids": wc_policy_ids,
        "stop_window_minutes": stop_window_minutes,
        "hf_keep_full": hf_keep_full,
        "hf_keep_every": hf_keep_every,
        "ignore_data_skip": ignore_data_skip,
        "smoke": smoke,
        "budget_plan": plan,
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    if dry_run:
        return

    remote_kwargs = {k: v for k, v in payload.items() if k not in {"gpu_type", "smoke", "budget_plan"}}
    fn = train_b200 if gpu_key == "b200" else train_h200
    result = fn.remote(**remote_kwargs)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    if result.get("exit_code", 1) != 0:
        raise SystemExit(int(result["exit_code"]))
