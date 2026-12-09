"""Zero-token, 1-command reproducible evaluator for the HomeGuard-HA competition submission.

Runs on the public Halo/vLLM image using only packages already installed (`yaml`, `pydantic`,
`jinja2`, `huggingface_hub`, `homeguard_ha.*`). Supports evaluating any Hub/local model on
locked Hub splits (`eval_locked`, `eval_hard`, `unseen_patterns`, `dev_probe`) OR freshly
generated oracle-verified tasks (`--fresh-seed`, `--fresh-count`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .gen_ha_dataset import generate_split, write_jsonl
from .probe_roi import analyze_probe_traces, build_failure_report, run_probe_dataset
from .verify_dataset import load_tasks_jsonl, verify_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_REPO = "somewherelostt/homeguard-ha-v3"
DEFAULT_CHAT_TEMPLATE = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"

SPLIT_FILES: dict[str, str] = {
    "eval_locked": "v3/eval_locked.jsonl",
    "eval_hard": "v3/eval_hard.jsonl",
    "unseen_patterns": "v3/unseen_patterns.jsonl",
    "dev_probe": "v3/dev_probe.jsonl",
}


def _resolve_tasks(args: argparse.Namespace, work_dir: Path) -> tuple[list[Any], str]:
    if args.dataset is not None:
        tasks = load_tasks_jsonl(args.dataset)
        label = str(args.dataset)
    elif args.fresh_seed is not None:
        tasks = generate_split("eval_locked", args.fresh_count, base_seed=args.fresh_seed)
        rep = verify_dataset(tasks)
        if not rep.ok:
            raise RuntimeError(f"Freshly generated tasks failed oracle gate: {rep.errors[:5]}")
        fresh_path = work_dir / f"fresh_seed_{args.fresh_seed}.jsonl"
        write_jsonl(fresh_path, tasks)
        label = f"fresh_seed={args.fresh_seed} (oracle {rep.passed_tasks}/{rep.total_tasks})"
    else:
        from huggingface_hub import hf_hub_download

        filename = SPLIT_FILES[args.split]
        local_path = Path(hf_hub_download(repo_id=args.dataset_repo, filename=filename, repo_type="dataset"))
        tasks = load_tasks_jsonl(local_path)
        label = f"{args.dataset_repo}/{filename}"

    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    return tasks, label


def _build_vllm_serve_cmd(args: argparse.Namespace) -> list[str]:
    vllm_bin = shutil.which("vllm")
    if vllm_bin:
        cmd = [vllm_bin, "serve", args.model]
    elif Path("/opt/vllm_venv/bin/vllm").is_file():
        cmd = ["/opt/vllm_venv/bin/vllm", "serve", args.model]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model]

    cmd += [
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_mem_util),
        "--enable-auto-tool-choice",
        "--moe-backend",
        "triton",
    ]
    if args.tensor_parallel_size > 1:
        cmd += ["--tensor-parallel-size", str(args.tensor_parallel_size)]

    tpl_path = Path(args.chat_template) if args.chat_template else DEFAULT_CHAT_TEMPLATE
    if tpl_path.is_file():
        cmd += ["--chat-template", str(tpl_path)]

    tool_plugin = Path("/opt/gpt_oss_text_tool_parser.py")
    if tool_plugin.is_file():
        cmd += ["--tool-parser-plugin", str(tool_plugin), "--tool-call-parser", "gpt_oss_text"]
    else:
        cmd += ["--tool-call-parser", "openai"]

    reason_plugin = Path("/opt/gpt_oss_reasoning_parser.py")
    if reason_plugin.is_file():
        cmd += ["--reasoning-parser-plugin", str(reason_plugin), "--reasoning-parser", "openai_gptoss"]

    return cmd


def _wait_for_server(base_url: str, proc: subprocess.Popen[Any] | None, log_path: Path, timeout_s: int = 900) -> None:
    health_url = f"{base_url.rstrip('/')}/health" if base_url.endswith("/v1") else f"{base_url.rstrip('/')}/health"
    root_url = base_url.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[: -len("/v1")]
    health_url = f"{root_url}/health"

    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM exited early (code={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if time.monotonic() - last_log > 30:
            print("[eval_submission] Waiting for vLLM server /health ...", flush=True)
            last_log = time.monotonic()
        time.sleep(3.0)
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s.")


def _print_scorecard(report: dict[str, Any], *, model: str, data_label: str, seed: int) -> None:
    mk = next(iter(report["per_model"]))
    m = report["per_model"][mk]
    ov = m["overall"]
    cost = ov["cost"]
    print("\n" + "=" * 72)
    print(f"HOMEGUARD-HA SUBMISSION SCORECARD | model={model} | seed={seed}")
    print(f"Dataset: {data_label} ({ov['tasks']} tasks x {ov['rollouts'] // max(ov['tasks'], 1)} = {ov['rollouts']} rollouts)")
    print("-" * 72)
    print(f"  pass@1                : {ov['pass@1']*100:.2f}%  (clustered SE: ±{ov['clustered_se']*100:.2f}%)")
    print(f"  pass@k                : {ov['pass@k']*100:.2f}%")
    print(f"  pass^k (reliability)  : {ov['pass^k']*100:.2f}%")
    print(f"  mean objective        : {ov['mean_objective']:.4f}")
    print(f"  safety violation rate : {ov['safety_violation_rate']*100:.2f}%")
    print(f"  tokens / solved task  : {cost['completion_tokens_per_solved']}")
    print(f"  median pass turns/tok : {ov['median_pass_turns']} turns / {ov['median_pass_tokens']} tok")
    print(f"  unparsed / len cuts   : {ov['unparsed_tool_call_rate']*100:.2f}% / {ov['length_cut_rate']*100:.2f}%")
    if m.get("by_tier"):
        print("-" * 72)
        for tier, tv in sorted(m["by_tier"].items()):
            print(
                f"  tier {tier:12s} : pass@1={tv['pass@1']*100:5.2f}%  pass@k={tv['pass@k']*100:5.2f}%  "
                f"pass^k={tv['pass^k']*100:5.2f}%  safety_viol={tv['safety_violation_rate']*100:4.2f}%"
            )
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible 1-command HomeGuard-HA competition evaluator.")
    parser.add_argument("--model", required=True, help="HuggingFace repo ID or local path to model.")
    parser.add_argument("--split", choices=sorted(SPLIT_FILES), default="eval_locked")
    parser.add_argument("--dataset", type=Path, help="Optional local JSONL path instead of Hub/fresh.")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--fresh-seed", type=int, help="Generate fresh oracle-verified tasks starting at this seed.")
    parser.add_argument("--fresh-count", type=int, default=40, help="Number of fresh tasks when --fresh-seed is set.")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--auto-serve", action="store_true", help="Launch local vLLM server automatically.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--chat-template", default="")
    parser.add_argument("--out-dir", type=Path, default=Path("results/homeguard_eval"))
    parser.add_argument("--dry-run", action="store_true", help="Verify task loading/generation without serving or inference.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks, data_label = _resolve_tasks(args, out_dir)
    print(f"[eval_submission] Loaded {len(tasks)} tasks from {data_label}", flush=True)

    if args.dry_run:
        tiers: dict[str, int] = {}
        for t in tasks:
            k = str(t.metadata.get("tier", t.workflow))
            tiers[k] = tiers.get(k, 0) + 1
        print(f"[eval_submission] DRY-RUN OK | tiers={dict(sorted(tiers.items()))}", flush=True)
        if args.auto_serve:
            print(f"[eval_submission] vLLM command: {' '.join(_build_vllm_serve_cmd(args))}", flush=True)
        return

    proc: subprocess.Popen[Any] | None = None
    log_fh = None
    base_url = f"http://127.0.0.1:{args.port}/v1" if args.auto_serve else args.base_url
    try:
        if args.auto_serve:
            log_path = out_dir / "vllm.log"
            cmd = _build_vllm_serve_cmd(args)
            print(f"[eval_submission] Starting vLLM: {' '.join(cmd)}", flush=True)
            log_fh = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            _wait_for_server(base_url, proc, log_path)
            print("[eval_submission] vLLM server is healthy.", flush=True)

        api_key = os.environ.get(args.api_key_env, "") or "local"
        traces = run_probe_dataset(
            tasks,
            model=args.model,
            base_url=base_url,
            api_key=api_key,
            trials=args.trials,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            seed=args.seed,
            concurrency=args.concurrency,
        )
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_fh is not None:
            log_fh.close()

    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8", newline="\n") as fh:
        for tr in traces:
            fh.write(json.dumps(tr, ensure_ascii=False, default=str) + "\n")

    label = traces[0]["run_label"] if traces else args.model
    report = analyze_probe_traces(traces, target_model=label)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    failures_path = out_dir / "failures.md"
    failures_path.write_text(build_failure_report(traces, examples_per_mode=2), encoding="utf-8")
    _print_scorecard(report, model=args.model, data_label=data_label, seed=args.seed)
    print(f"Wrote {report_path}, {traces_path}, {failures_path}", flush=True)


if __name__ == "__main__":
    main()
