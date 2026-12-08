# HomeGuard-HA on Modal (`$200` Budget + Cross-Cloud Checkpoint Resume)

Complete pipeline to run **Halo 1.3.0 live Environmental GRPO** on `unsloth/gpt-oss-20b-BF16` for **HomeGuard-HA** (`whitecircle` competition `ft-gpt-oss` track), using your **Modal `$200` credits** and saving every completed checkpoint (`save_only_model: false`) both to Modal Volume v2 `halo-runs` and a private Hugging Face repo so you can resume anywhere (**Modal <-> HF Jobs <-> NVIDIA Brev**).

## Architecture (Why Single-Container `B200:2` / `H200:2`)

- **GPU 0 (`CUDA_VISIBLE_DEVICES=0`):** Isolated `/opt/vllm_venv` copied from `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with all Halo patches (`gpt_oss_text_tool_parser.py`, `gpt_oss_reasoning_parser.py`, R3 `--enable-return-routed-experts`, `--moe-backend triton`, NCCL weight transfer).
- **GPU 1 (`CUDA_VISIBLE_DEVICES=1`):** Halo `blackwell-1.3.0` (on B200 with native `flash_attention_4` sinks) or `hopper-1.3.0` (on H200 with `eager` and `max_train_row_tokens: 10240`), with this checkout's `halo/`, `scripts/` and `jinja-templates/` replacing the image's copies (the code the HF pilot ran), launching `homeguard_ha/modal_train/launch_environmental.py` (`torchrun --nproc_per_node=1`).
- **Loopback Sync (`127.0.0.1`):** Both processes share one pod so NCCL weight updates travel over loopback / NVLink without needing cross-container network groups.
- **Zero-Loss Checkpoint Sync:** `CheckpointSyncWatcher` commits `halo-runs` (`volume.commit()`) and pushes every verified `checkpoint-<step>` (containing `trainer_state.json`) + `runs/<run>/latest_checkpoint.json` to `--hf-checkpoint-repo`.
- **Hard Spend Cap:** `--budget-usd` computes exact wall-clock deadline (`max_train_seconds`) with a 10-minute clean shutdown & sync buffer. In the last `--stop-window-minutes` (45) the run stops at the first checkpoint that completes, so no trained step is lost; only if none completes is it stopped at the cap.
- **HF storage:** the newest `--hf-keep-full` (2) checkpoints on HF keep their optimizer state (exact resume). Older ones on a multiple of `--hf-keep-every` (50) keep only their weights (evals, warm restart); the rest are deleted, and their storage freed.

| GPU Config | Rate | `$180` Train Budget | `$20` Eval/Merge Reserve | Attention |
|---|---|---|---|---|
| `B200:2` *(Recommended)* | `$14.98/hr` | `~12.0 hrs` (`11.8h` cap) | `~1.3 hrs` (`1x B200` eval/merge) | `flash_attention_4` (native sinks) |
| `H200:2` | `$9.98/hr` | `~18.0 hrs` (`17.8h` cap) | `~2.0 hrs` (`1x H200` eval/merge) | `eager` fallback |

---

## Step 1: Select `$200` Modal Profile & Create Secrets (Windows PowerShell)

On Windows with App Control, invoke Modal with `python -m modal`:

```powershell
# Use your $200 workspace profile
$env:MODAL_PROFILE = "ddmpersonalworkspace"
python -m modal profile current

# Required: Hugging Face token (repo.write permission so checkpoints sync privately)
python -m modal secret create huggingface-secret HF_TOKEN=hf_YOUR_TOKEN_HERE

# Required: White Circle key (the reward term runs only with --wc-env-id and --wc-policy-ids)
python -m modal secret create whitecircle-secret WHITECIRCLE_API_KEY=YOUR_WC_KEY
```

---

## Step 2: Prepare & Upload Dataset Once (`$0` GPU)

Converts `data/homeguard_v3/train_gptoss_2000.jsonl` + `dev_probe.jsonl` to Halo `{prompt, task_json}` format and stores them inside Modal Volume `halo-runs` (`/mnt/halo/data/`):

```powershell
$env:MODAL_PROFILE = "ddmpersonalworkspace"
python -m modal run homeguard_ha/modal_train/modal_grpo_app.py::upload_data_to_volume
```

---

## Step 3: Dry Run (`$0`) + 2-Step Smoke Test (`<$2`)

Always verify NCCL weight sync & vLLM startup in `--smoke` mode (2 steps) before a multi-hour run:

```powershell
# 1. Free dry-run check of exact parameters and budget wall-clock limit
python -m modal run homeguard_ha/modal_train/modal_grpo_app.py --gpu b200 --budget-usd 180 --hf-checkpoint-repo YOUR_USER/homeguard-ha-ckpts --dry-run

# 2. 2-step smoke test (stops after step 2; capped at $12) on 2x B200
python -m modal run homeguard_ha/modal_train/modal_grpo_app.py --gpu b200 --smoke --hf-checkpoint-repo YOUR_USER/homeguard-ha-ckpts
```

*Tip:* If Modal's gVisor container hits an intra-node NCCL P2P/SHM error on weight transfer, re-run `--smoke` with `--nccl-safe` (sets `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1`).

---

## Step 4: Launch Full Training (`$180` Cap, Reserves `$20` for Eval & Merge)

```powershell
$env:MODAL_PROFILE = "ddmpersonalworkspace"
python -m modal run homeguard_ha/modal_train/modal_grpo_app.py `
  --gpu b200 `
  --run-name homeguard-gptoss20b-run1 `
  --max-steps 200 `
  --save-steps 10 `
  --budget-usd 180 `
  --resume auto `
  --hf-checkpoint-repo YOUR_USER/homeguard-ha-ckpts
```

Defaults: 16 episodes per step (`--grad-accum 16`, 2 tasks x 8), learning rate `1e-5` constant after 5 warmup steps, as in the HF pilot. Checkpoints save every 10 steps (`save_only_model: false`) to `/mnt/halo/checkpoints/homeguard-gptoss20b-run1` AND sync automatically to `hf://YOUR_USER/homeguard-ha-ckpts/runs/homeguard-gptoss20b-run1/`.

---

## Step 5: Evaluate Checkpoints & Merge Final Winner (`1x B200`)

```powershell
# Evaluate baseline gpt-oss-20b vs trained LoRA checkpoint on 1x B200
python -m modal run homeguard_ha/modal_train/modal_eval_app.py --gpu b200 --mode base --split dev_probe --trials 3
python -m modal run homeguard_ha/modal_train/modal_eval_app.py --gpu b200 --run-name homeguard-gptoss20b-run1 --mode lora --step latest --split eval_locked --trials 3

# Merge winning LoRA adapter into full BF16 weights and upload to HF Hub
python -m modal run homeguard_ha/modal_train/modal_grpo_app.py::merge_checkpoint --run-name homeguard-gptoss20b-run1 --step latest --hub-model-id YOUR_USER/homeguard-gptoss-20b
```

---

## Step 6: Resume Anywhere

Exact resume (optimizer, RNG and data position restored) needs the same layout: one trainer GPU. Every printed command keeps it. A checkpoint whose optimizer state was pruned from HF resumes as a warm restart (fresh optimizer, same weights, schedule and data position). The HF Jobs command is untested; the vLLM job there also needs the harmony `--chat-template` the Modal run passes.
 (`abumaaz2004` Modal, HF Jobs, or NVIDIA Brev)

Generate copy-paste resume commands pointing at your synced HF checkpoint repo:

```powershell
# Resume on another Modal workspace (e.g. abumaaz2004):
python -m homeguard_ha.modal_train.resume_anywhere print-modal-cmd --repo YOUR_USER/homeguard-ha-ckpts --run-name homeguard-gptoss20b-run1 --modal-profile abumaaz2004

# Resume on Hugging Face Jobs (--network-group):
python -m homeguard_ha.modal_train.resume_anywhere print-hf-jobs-cmd --repo YOUR_USER/homeguard-ha-ckpts --run-name homeguard-gptoss20b-run1 --hf-bucket YOUR_USER/halo-runs

# Resume on NVIDIA Brev:
python -m homeguard_ha.modal_train.resume_anywhere print-brev-cmd --repo YOUR_USER/homeguard-ha-ckpts --run-name homeguard-gptoss20b-run1
```
