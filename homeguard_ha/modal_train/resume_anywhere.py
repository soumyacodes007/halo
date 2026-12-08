"""Cross-cloud checkpoint helper: pull synced HF checkpoints or emit resume commands.

Works across Modal (any workspace/profile), Hugging Face Jobs (`--network-group`),
and NVIDIA Brev (`docker compose` + single/multi-GPU launcher).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from homeguard_ha.modal_train.checkpoint_sync import download_checkpoint_from_hf
from homeguard_ha.modal_train.run_config import build_run_config, write_run_config


def build_modal_resume_command(
    *,
    repo: str,
    run_name: str,
    gpu: str = "b200",
    budget_usd: float = 180.0,
    max_steps: int = 200,
    modal_profile: str = "ddmpersonalworkspace",
) -> str:
    """Return a ready-to-run PowerShell command to resume training on any Modal profile."""
    return (
        f'$env:MODAL_PROFILE="{modal_profile}"; '
        f"python -m modal run homeguard_ha/modal_train/modal_grpo_app.py "
        f"--gpu {gpu} --run-name {run_name} --max-steps {max_steps} "
        f"--budget-usd {budget_usd:.2f} --resume hf --hf-checkpoint-repo {repo}"
    )


def build_hf_jobs_resume_command(
    *,
    repo: str,
    run_name: str,
    hf_bucket: str,
    max_steps: int = 200,
    vllm_flavor: str = "h200",
    trainer_flavor: str = "h200",
    timeout: str = "6h",
) -> str:
    """Return ready-to-run two-job Hugging Face Jobs `--network-group` commands with HF resume."""
    group_name = f"hg-{run_name}"[:32]
    server_cmd = (
        f"hf jobs run --detach --name {group_name}-vllm --flavor {vllm_flavor} --timeout {timeout} "
        f"--network-group {group_name} --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 "
        f"--secrets HF_TOKEN public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- "
        f"vllm serve unsloth/gpt-oss-20b-BF16 --port 8000 --dtype bfloat16 --max-model-len 32768 "
        f'--weight-transfer-config \'{{"backend":"nccl"}}\' --moe-backend triton '
        f"--enable-return-routed-experts --return-tokens-as-token-ids --logprobs-mode processed_logprobs "
        f"--enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text "
        f"--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss "
        f"--enable-prefix-caching"
    )
    trainer_cmd = (
        f"hf jobs run --detach --name {group_name}-train --flavor {trainer_flavor} --timeout {timeout} "
        f"--network-group {group_name} --secrets HF_TOKEN "
        f"-v hf://buckets/{hf_bucket}:/mnt/halo "
        f"-v ./homeguard_ha:/workspace/homeguard_ha:ro "
        f"public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash -lc '"
        f"python3 -m homeguard_ha.modal_train.resume_anywhere pull --repo {repo} --run-name {run_name} "
        f"--dest /mnt/halo/checkpoints/{run_name} && "
        f"CKPT=$(ls -dt /mnt/halo/checkpoints/{run_name}/checkpoint-* | head -1) && "
        f"python3 -m homeguard_ha.modal_train.resume_anywhere render-config --attn-impl eager "
        f"--output-dir /mnt/halo/checkpoints/{run_name} "
        f"--rollout-url http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000 --out /tmp/run.yaml && "
        f"torchrun --nproc_per_node=1 /workspace/homeguard_ha/modal_train/launch_environmental.py /tmp/run.yaml "
        f"--max_steps={max_steps} "
        f"--resume_from_checkpoint=$CKPT --allow_optimizer_warm_restart=true --report_to=none'"
    )
    return f"# 1) Start patched vLLM rollout server:\n{server_cmd}\n\n# 2) Pull latest HF checkpoint & resume Halo trainer:\n{trainer_cmd}"


def build_brev_resume_command(
    *,
    repo: str,
    run_name: str,
    output_dir: str = "",
    max_steps: int = 200,
    nproc: int = 1,
    attn_impl: str = "flash_attention_4",
) -> str:
    """Return bash commands to resume on NVIDIA Brev (multi-GPU node with local vLLM server)."""
    dest = output_dir or f"/workspace/checkpoints/{run_name}"
    return (
        f"# 1) Pull synced checkpoint from HF Hub:\n"
        f"python3 -m homeguard_ha.modal_train.resume_anywhere pull --repo {repo} --run-name {run_name} --dest {dest}\n\n"
        f"# 2) Resume Halo Environmental GRPO (start vLLM on GPU 0, run trainer on remaining GPU(s)):\n"
        f"CKPT=$(ls -dt {dest}/checkpoint-* | head -1)\n"
        f"python3 -m homeguard_ha.modal_train.resume_anywhere render-config --attn-impl {attn_impl} "
        f"--output-dir {dest} --out {dest}/runtime_config.yaml\n"
        f"CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node={nproc} "
        f"homeguard_ha/modal_train/launch_environmental.py {dest}/runtime_config.yaml "
        f"--max_steps={max_steps} "
        f"--resume_from_checkpoint=$CKPT --allow_optimizer_warm_restart=true"
    )


def fetch_remote_status(*, repo: str, run_name: str, token: str | None = None) -> dict[str, object]:
    """Read `runs/<run_name>/latest_checkpoint.json` from HF Hub."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    manifest_file = hf_hub_download(
        repo_id=repo,
        repo_type="model",
        filename=f"runs/{run_name}/latest_checkpoint.json",
        token=tok,
    )
    return json.loads(Path(manifest_file).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume HomeGuard-HA checkpoints across Modal, HF Jobs, and Brev.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull", help="Download a synced checkpoint from HF Hub to a local directory.")
    p_pull.add_argument("--repo", required=True, help="HF model repo ID storing synced checkpoints.")
    p_pull.add_argument("--run-name", required=True, help="Run name subfolder under runs/.")
    p_pull.add_argument("--step", default="latest", help="Checkpoint step number or 'latest'.")
    p_pull.add_argument("--dest", type=Path, required=True, help="Destination run directory.")

    p_stat = sub.add_parser("status", help="Show latest synced step manifest from HF Hub.")
    p_stat.add_argument("--repo", required=True)
    p_stat.add_argument("--run-name", required=True)

    p_modal = sub.add_parser("print-modal-cmd", help="Print copy-paste Modal resume command.")
    p_modal.add_argument("--repo", required=True)
    p_modal.add_argument("--run-name", required=True)
    p_modal.add_argument("--gpu", default="b200", choices=["b200", "h200"])
    p_modal.add_argument("--budget-usd", type=float, default=180.0)
    p_modal.add_argument("--max-steps", type=int, default=200)
    p_modal.add_argument("--modal-profile", default="ddmpersonalworkspace")

    p_hf = sub.add_parser("print-hf-jobs-cmd", help="Print HF Jobs --network-group resume commands.")
    p_hf.add_argument("--repo", required=True)
    p_hf.add_argument("--run-name", required=True)
    p_hf.add_argument("--hf-bucket", required=True, help="<user>/halo-runs bucket name.")
    p_hf.add_argument("--max-steps", type=int, default=200)

    p_brev = sub.add_parser("print-brev-cmd", help="Print NVIDIA Brev resume bash commands.")
    p_brev.add_argument("--repo", required=True)
    p_brev.add_argument("--run-name", required=True)
    p_brev.add_argument("--output-dir", default="")
    p_brev.add_argument("--max-steps", type=int, default=200)
    p_brev.add_argument("--nproc", type=int, default=1)
    p_brev.add_argument("--attn-impl", default="flash_attention_4", choices=["flash_attention_4", "eager"])

    p_cfg = sub.add_parser("render-config", help="Write this machine's run YAML (attention, row cap, server).")
    p_cfg.add_argument("--attn-impl", required=True, choices=["flash_attention_4", "eager"])
    p_cfg.add_argument("--output-dir", required=True, help="Trainer output_dir (checkpoints).")
    p_cfg.add_argument("--rollout-url", default=None, help="vLLM URL when the server runs on another machine.")
    p_cfg.add_argument("--out", type=Path, required=True, help="Where to write the YAML.")

    args = parser.parse_args()
    if args.cmd == "pull":
        ckpt = download_checkpoint_from_hf(
            repo_id=args.repo,
            run_name=args.run_name,
            dest_root=args.dest,
            step=args.step,
        )
        sys.stdout.write(f"Downloaded verified checkpoint to: {ckpt}\n")
    elif args.cmd == "render-config":
        cfg = build_run_config(attn_impl=args.attn_impl, output_dir=args.output_dir, rollout_url=args.rollout_url)
        sys.stdout.write(f"{write_run_config(cfg, args.out)}\n")
    elif args.cmd == "status":
        status = fetch_remote_status(repo=args.repo, run_name=args.run_name)
        sys.stdout.write(json.dumps(status, indent=2) + "\n")
    elif args.cmd == "print-modal-cmd":
        sys.stdout.write(
            build_modal_resume_command(
                repo=args.repo,
                run_name=args.run_name,
                gpu=args.gpu,
                budget_usd=args.budget_usd,
                max_steps=args.max_steps,
                modal_profile=args.modal_profile,
            )
            + "\n"
        )
    elif args.cmd == "print-hf-jobs-cmd":
        sys.stdout.write(
            build_hf_jobs_resume_command(
                repo=args.repo,
                run_name=args.run_name,
                hf_bucket=args.hf_bucket,
                max_steps=args.max_steps,
            )
            + "\n"
        )
    else:
        sys.stdout.write(
            build_brev_resume_command(
                repo=args.repo,
                run_name=args.run_name,
                output_dir=args.output_dir,
                max_steps=args.max_steps,
                nproc=args.nproc,
                attn_impl=args.attn_impl,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
