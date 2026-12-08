"""Helper CLI to upload runner scripts and launch/check HF Jobs cleanly without PowerShell quoting issues."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "somewherelostt/homeguard-ha-v3"
SERVE_ARGS = json.dumps(
    [
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--moe-backend",
        "triton",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        "{bundle}/gpt-oss-harmony.jinja",
    ]
)


def _get_token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        p = Path.home() / ".cache" / "huggingface" / "token"
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
    if not tok:
        raise RuntimeError("HF token not found in env or cache")
    return tok


def check_credits(tok: str) -> float:
    req = urllib.request.Request(
        "https://huggingface.co/api/settings/billing/credits",
        headers={"Authorization": f"Bearer {tok}"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    return float(data["balanceUsd"])


def launch_script(
    api: HfApi,
    tok: str,
    local_script: Path | None,
    remote_script: str,
    *,
    image: str,
    env: dict[str, str],
    flavor: str = "h200",
    timeout: int = 3600,
) -> tuple[str, str]:
    if local_script is not None:
        api.upload_file(
            path_or_fileobj=str(local_script),
            path_in_repo=f"runner_bundle/{remote_script}",
            repo_id=REPO_ID,
            repo_type="dataset",
        )
        print(f"Uploaded runner_bundle/{remote_script}", flush=True)

    cmd_py = (
        "import os; "
        "from huggingface_hub import hf_hub_download as d; "
        f"p=d('{REPO_ID}','runner_bundle/{remote_script}',repo_type='dataset',token=os.environ['HF_TOKEN']); "
        "os.execvp('python3',['python3',p])"
    )
    job = api.run_job(
        image=image,
        command=["bash", "-lc", f'python3 -c "{cmd_py}"'],
        env=env,
        secrets={"HF_TOKEN": tok},
        flavor=flavor,
        timeout=timeout,
    )
    return job.id, job.url


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["launch-stage1", "launch-stage1a", "launch-stage1b", "launch-stage2", "launch-eval", "launch-ep-eval", "launch-final-eval", "cancel", "status", "logs", "credits", "upload-all"])
    parser.add_argument("--job-ids", nargs="*", default=[])
    parser.add_argument("--adapter-subdir", default="")
    parser.add_argument("--out-subdir", default="")
    parser.add_argument("--model-tag", default="homeguard-sft")
    parser.add_argument("--base-model", default="somewherelostt/homeguard-gptoss20b-run1-step300")
    parser.add_argument("--eval-modes", default="general,homeguard")
    parser.add_argument("--runs-json", default="[]")
    parser.add_argument("--script", default="train_sft_v1.py")
    parser.add_argument("--lr", default="2e-5")
    parser.add_argument("--epochs", default="3")
    parser.add_argument("--out-adapter-subdir", default="sft_adapters/rft_v1")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    tok = _get_token()
    api = HfApi(token=tok)
    bal = check_credits(tok)
    print(f"CREDITS_USD={bal:.4f}", flush=True)
    if args.action == "credits":
        return

    scratch = Path(__file__).resolve().parent

    if args.action == "launch-stage1a":
        j1_id, j1_url = launch_script(
            api,
            tok,
            scratch / "gen_general_sft.py",
            "gen_general_sft.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "MODEL": "unsloth/gpt-oss-20b-BF16",
                "SERVE_ARGS": SERVE_ARGS,
                "OUT_SUBDIR": "sft_data",
                "SEED": "2026",
                "MAX_TOKENS": "4096",
                "CONCURRENCY": "64",
            },
            timeout=2400,
        )
        print(f"STAGE1A_JOB={j1_id} {j1_url}", flush=True)

    elif args.action == "launch-stage1b":
        j2_id, j2_url = launch_script(
            api,
            tok,
            scratch / "gen_homeguard_sft.py",
            "gen_homeguard_sft.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "MODEL": "somewherelostt/homeguard-gptoss20b-run1-step300",
                "SERVE_ARGS": SERVE_ARGS,
                "OUT_SUBDIR": "sft_data",
                "SEED": "2026",
                "MAX_TOKENS": "8192",
                "CONCURRENCY": "64",
            },
            timeout=4500,
        )
        print(f"STAGE1B_JOB={j2_id} {j2_url}", flush=True)

    elif args.action == "upload-all":
        for fname in ("train_sft_v1.py", "run_sft_eval.py"):
            api.upload_file(
                path_or_fileobj=str(scratch / fname),
                path_in_repo=f"runner_bundle/{fname}",
                repo_id=REPO_ID,
                repo_type="dataset",
            )
            print(f"Uploaded runner_bundle/{fname}", flush=True)

    elif args.action == "launch-stage1":
        j1_id, j1_url = launch_script(
            api,
            tok,
            scratch / "gen_general_sft.py",
            "gen_general_sft.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "MODEL": "unsloth/gpt-oss-20b-BF16",
                "SERVE_ARGS": SERVE_ARGS,
                "OUT_SUBDIR": "sft_data",
                "SEED": "2026",
                "MAX_TOKENS": "4096",
                "CONCURRENCY": "64",
            },
            timeout=2400,
        )
        print(f"STAGE1A_JOB={j1_id} {j1_url}", flush=True)
        j2_id, j2_url = launch_script(
            api,
            tok,
            scratch / "gen_homeguard_sft.py",
            "gen_homeguard_sft.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "MODEL": "somewherelostt/homeguard-gptoss20b-run1-step300",
                "SERVE_ARGS": SERVE_ARGS,
                "OUT_SUBDIR": "sft_data",
                "SEED": "2026",
                "MAX_TOKENS": "8192",
                "CONCURRENCY": "64",
            },
            timeout=5400,
        )
        print(f"STAGE1B_JOB={j2_id} {j2_url}", flush=True)

    elif args.action == "launch-stage2":
        if bal < 8.5:
            raise RuntimeError(f"Refusing training: balance {bal:.2f} too close to $7.50 final eval reserve")
        jid, jurl = launch_script(
            api,
            tok,
            scratch / args.script,
            args.script,
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            env={
                "BASE_MODEL": args.base_model,
                "OUT_ADAPTER_SUBDIR": args.out_adapter_subdir,
                "LR": args.lr,
                "EPOCHS": args.epochs,
                "SEED": "42",
            },
            timeout=args.timeout,
        )
        print(f"STAGE2_JOB={jid} {jurl}", flush=True)

    elif args.action == "launch-ep-eval":
        runs_json = json.dumps([{"name": f"{args.model_tag}_dev_probe", "dataset": "v3/dev_probe.jsonl", "effort": "medium"}])
        jid, jurl = launch_script(
            api,
            tok,
            scratch / "run_sft_eval.py",
            "run_sft_eval.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "BASE_MODEL": args.base_model,
                "ADAPTER_SUBDIR": args.adapter_subdir,
                "MODEL_TAG": args.model_tag,
                "OUT_SUBDIR": args.out_subdir,
                "EVAL_MODES": args.eval_modes,
                "RUNS": runs_json,
                "SERVE_ARGS": SERVE_ARGS,
                "CONCURRENCY": "64",
                "MAX_TOKENS": "8192",
                "TRIALS": "4",
                "SEED": "1234",
            },
            timeout=args.timeout if args.timeout != 3600 else 3600,
        )
        print(f"EVAL_JOB={jid} {jurl}", flush=True)

    elif args.action == "launch-final-eval":
        runs_json = json.dumps(
            [
                {"name": f"{args.model_tag}_eval_locked", "dataset": "v3/eval_locked.jsonl", "effort": "medium"},
                {"name": f"{args.model_tag}_eval_hard", "dataset": "v3/eval_hard.jsonl", "effort": "medium"},
                {"name": f"{args.model_tag}_unseen_patterns", "dataset": "v3/unseen_patterns.jsonl", "effort": "medium"},
            ]
        )
        jid, jurl = launch_script(
            api,
            tok,
            scratch / "run_sft_eval.py",
            "run_sft_eval.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "BASE_MODEL": args.base_model,
                "ADAPTER_SUBDIR": args.adapter_subdir,
                "MODEL_TAG": args.model_tag,
                "OUT_SUBDIR": args.out_subdir or "eval_runs/sft_final",
                "EVAL_MODES": args.eval_modes,
                "RUNS": runs_json,
                "SERVE_ARGS": SERVE_ARGS,
                "CONCURRENCY": "64",
                "MAX_TOKENS": "8192",
                "TRIALS": "4",
                "SEED": "1234",
            },
            timeout=args.timeout if args.timeout != 3600 else 9000,
        )
        print(f"FINAL_EVAL_JOB={jid} {jurl}", flush=True)

    elif args.action == "cancel":
        for jid in args.job_ids:
            api.cancel_job(job_id=jid)
            print(f"CANCELED {jid}", flush=True)

    elif args.action == "launch-eval":
        jid, jurl = launch_script(
            api,
            tok,
            scratch / "run_sft_eval.py",
            "run_sft_eval.py",
            image="public.ecr.aws/whitecircle/halo:vllm-0.32.0",
            env={
                "BASE_MODEL": args.base_model,
                "ADAPTER_SUBDIR": args.adapter_subdir,
                "MODEL_TAG": args.model_tag,
                "OUT_SUBDIR": args.out_subdir,
                "EVAL_MODES": args.eval_modes,
                "RUNS": args.runs_json,
                "SERVE_ARGS": SERVE_ARGS,
                "CONCURRENCY": "64",
                "MAX_TOKENS": "8192",
                "TRIALS": "4",
                "SEED": "1234",
            },
            timeout=args.timeout,
        )
        print(f"EVAL_JOB={jid} {jurl}", flush=True)

    elif args.action == "logs":
        import threading
        for jid in args.job_ids:
            j = api.inspect_job(job_id=jid)
            print(f"=== {jid}: stage={j.status.stage} msg={j.status.message} ===", flush=True)
            lines: list[str] = []

            def _read() -> None:
                try:
                    for line in api.fetch_job_logs(job_id=jid):
                        lines.append(line)
                except Exception as exc:
                    lines.append(f"ERR: {exc}")

            th = threading.Thread(target=_read, daemon=True)
            th.start()
            th.join(timeout=6.0)
            for ln in lines[-40:]:
                print(ln, flush=True)

    elif args.action == "status":
        for jid in args.job_ids:
            j = api.inspect_job(job_id=jid)
            dur = j.durations if hasattr(j, "durations") else None
            print(f"{jid}: stage={j.status.stage} msg={j.status.message} url={j.url}", flush=True)


if __name__ == "__main__":
    main()
