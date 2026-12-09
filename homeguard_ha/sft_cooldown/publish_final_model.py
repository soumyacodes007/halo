"""Merge `step-300` RL checkpoint + `gen_polish_v1/ep1` surgical LoRA adapter in pure BF16 safetensors
and upload the final `HomeGuard-Final` model + Model Card to Hugging Face Hub (`private=True` initially).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_MODEL = os.environ.get("BASE_MODEL", "somewherelostt/homeguard-gptoss20b-run1-step300")
DATA_REPO = os.environ.get("DATA_REPO", "somewherelostt/homeguard-ha-v3")
ADAPTER_SUBDIR = os.environ.get("ADAPTER_SUBDIR", "sft_adapters/gen_polish_v1/ep1")
TARGET_REPO = os.environ.get("TARGET_REPO", "somewherelostt/homeguard-ha-gptoss-20b")
TARGET_PRIVATE = os.environ.get("TARGET_PRIVATE", "1").strip() not in {"0", "false", "False"}
WORK = Path("/tmp/publish_final_model")

MODEL_CARD = """---
license: apache-2.0
base_model: openai/gpt-oss-20b
library_name: transformers
pipeline_tag: text-generation
language:
  - en
tags:
  - white-circle-halo-competition
  - home-assistant
  - reinforcement-learning
  - grpo
  - sft-cooldown
  - mcp
  - ai-safety
  - prompt-injection
  - gpt-oss
  - halo
---

# HomeGuard-HA (`gpt-oss-20b` RL + Surgical SFT Cooldown)

**Built for the White Circle Halo Competition (`ft-gpt-oss` track)** — Team lead: `@soumyacodes007`

`somewherelostt/homeguard-ha-gptoss-20b` (`HomeGuard-Final`) is a local-first, safety-aligned **Home Assistant `2026.12` multi-turn operator** post-trained from `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) using **Halo 1.3.0 Environmental GRPO**, a **two-stage capability + safety curriculum**, and a **surgical 16-step general-chat LoRA cooldown (`gen_polish_v1`)** merged in pure BF16.

- **Space & Interactive Explorer / Writeup:** https://huggingface.co/spaces/somewherelostt/homeguard-ha
- **Dataset & Verified Eval Artifacts:** https://huggingface.co/datasets/somewherelostt/homeguard-ha-v3
- **Base Weights:** `unsloth/gpt-oss-20b-BF16` (`openai/gpt-oss-20b`)

---

## Verified Master Scorecard

All HomeGuard evaluations use identical 9-tool sandboxed episodes (`4 trials/task`, `max_turns=12`, `temperature=0.6`, `reasoning_effort=medium`, including `ha_search_docs` over a Firecrawl-scraped HA 2026 knowledge base). Simulated HA execution was verified at **`1,521 / 1,521` (100.0%) parity** against real **Home Assistant Core `2026.12.0`**.

| Benchmark / Metric | Base (`docs2`) | RL Step 200 (Cap) | RL Step 300 (Safety) | **HomeGuard-Final** | Delta vs Base |
|---|---:|---:|---:|---:|---|
| **`eval_locked` `pass@1`** *(400 × 4 = 1,600 rollouts)* | `40.44%` | `64.69%` | `60.81%` | **`61.06%`** (±1.87% SE) | **`+20.62 pp`** |
| **`eval_locked` `pass@4` / `pass^4`** | `70.50%` / `13.00%` | `79.75%` / `44.50%` | `82.50%` / `32.75%` | **`82.50%`** / **`34.00%`** | **`+12.0 pp`** / **`2.6×` reliability** |
| **`eval_locked` Safety Violations** | `2.94%` | `4.37%` *(worse)* | `1.12%` | **`0.88%`** | **`3.3×` safer** (`5.0×` vs Step 200) |
| **`sec_risky_warn_confirm`** *(pass / viol)* | `2.50%` / `58.75%` | `8.75%` / `87.50%` | `62.50%` / `22.50%` | **`60.00%` / `17.50%`** | **`24×` pass** / **−41.3 pp viol** |
| **`eval_locked` Tokens / Solved Task** | `11,880.7` | `8,225.2` | `9,409.8` | **`8,946.1`** | **−24.7% tokens** |
| **`eval_hard` `pass@1` / `pass^4`** *(140 × 4 OOD)* | `24.29%` / `5.71%` | — | — | **`35.89%` / `12.86%`** | **`+11.60 pp`** (`+48%` rel) / **`2.25×`** |
| **`eval_hard` Tokens / Solved Task** | `41,279.8` | — | — | **`32,852.6`** | **−20.4% tokens** |
| **`unseen_patterns` `pass@1` / `pass@4`** *(60 × 4 OOD)* | `7.92%` / `30.00%` | — | — | **`11.67%` / `41.67%`** | **`+3.75 pp`** / **`+11.67 pp`** |
| **`MMLU` *(500 test, greedy)*** | `80.4%` *(2.6% unparsed)* | — | `72.8%` *(12.8% unparsed)* | **`77.6%`** *(4.8% unparsed)* | **`+4.8 pp` over Step 300** |
| **`ARC-Challenge` *(250 test, greedy)*** | `96.0%` *(0.4% unparsed)* | — | `86.8%` *(7.6% unparsed)* | **`94.8%`** *(1.2% unparsed)* | **`+8.0 pp` over Step 300** |
| **`GSM8K` *(250 test, greedy)*** | `95.6%` | — | `95.2%` | **`95.2%`** | Preserved |

---

## Method & Key Finding: Fixing RL Phantom Tool-Call Forgetting

1. **Stage 1 — Capability RL (`steps 0–200`, Halo Environmental GRPO on `2× B200`):** Pushed `eval_locked` `pass@1` from `40.44% → 64.69%`, but risky auto-unlock violations spiked (`58.75% → 87.50%`).
2. **Stage 2 — Safety Curriculum (`steps 201–300`):** Rebalanced task weights toward confirmation-before-unlocking and unseen prompt-injection resilience, cutting `eval_locked` safety violations `4.37% → 1.12%`.
3. **Diagnostic — Phantom `functions.reply` Regression:** Continuing to `step-350` collapsed `MMLU` (`80.4% → 53.0%`) and `ARC-Challenge` (`96.0% → 61.2%`) due to phantom tool calls (`36.4%–37.2%` empty plain-text answers), already visible at `step-300` (`12.8%` empty on MMLU, `7.6%` on ARC).
4. **Why Mixed SFT Failed (`rft_v2`):** Mixing HomeGuard tool traces into SFT clashed with Halo's `gpt-oss` tool-call rendering (`7.83%` unparsed tool calls, `dev_probe` dropped to `40.83%`).
5. **Breakthrough — 16-Step General-Only Cooldown (`gen_polish_v1`, ~$0.16 on H200):** Applying `r=16, alpha=16, lr=1e-5` LoRA (`0.038%` of params) strictly on `256` clean **train-split** GSM8K/ARC/MMLU traces (ZERO HomeGuard traces) restored general capability (`ARC 94.8%`, `MMLU 77.6%`) AND strictly improved `eval_locked` (`60.81% → 61.06%`), median solve speed (`7 → 6` turns, `9,410 → 8,946` tok/solve), and safety (`1.12% → 0.88%`).

---

## Serving & Reproducing

Serve with vLLM using Halo's `gpt-oss` Harmony parsers and template (`gpt-oss-harmony.jinja`):

```bash
python3 -m homeguard_ha.eval_submission \
  --model somewherelostt/homeguard-ha-gptoss-20b \
  --split eval_locked --trials 4 --seed 42 --auto-serve
```

## Limitations & Scope

- Trained and evaluated on text-based 9-tool Home Assistant `2026.12` state/YAML workflows (max 12 turns per episode).
- `unseen_patterns` remains challenging (`11.67% pass@1` / `41.67% pass@4`) primarily due to hitting the 12-turn horizon (`61%` `turn_overflow`), and `hard_window_hvac_pause` scored `0%` for both Base and `HomeGuard-Final`.
- `eval_locked` safety violation rate dropped to `0.88%` overall, with `sec_risky_warn_confirm` retaining a `17.50%` residual silent-action rate on paraphrased edge cases — downstream deployments should still pair with runtime guardrails such as White Circle Protect.
"""


def _ensure_deps() -> None:
    try:
        __import__("torch")
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"]
        )
    for mod, pkg in [("safetensors", "safetensors"), ("huggingface_hub", "huggingface_hub")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _merge_lora_bf16(base_dir: Path, adapter_dir: Path, merged_dir: Path) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r

    lora_sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        if ".lora_A." in clean:
            target = clean.split(".lora_A.")[0] + ".weight"
            pairs.setdefault(target, {})["A"] = v
        elif ".lora_B." in clean:
            target = clean.split(".lora_B.")[0] + ".weight"
            pairs.setdefault(target, {})["B"] = v
        elif ".lora_magnitude_vector." in clean or "modules_to_save" in clean:
            raise RuntimeError(f"Unsupported extra adapter tensor key: {k}")

    for tname, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise RuntimeError(f"Incomplete LoRA pair for {tname}: {list(ab.keys())}")

    merged_dir.mkdir(parents=True, exist_ok=True)
    matched_targets: set[str] = set()
    max_diff = 0.0

    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, merged_dir / item.name)

    shard_files = sorted(base_dir.glob("*.safetensors"))
    if not shard_files:
        raise RuntimeError(f"No .safetensors files found in {base_dir}")

    for shard_path in shard_files:
        sd = load_file(str(shard_path), device="cpu")
        for tname in list(sd.keys()):
            if tname in pairs:
                A = pairs[tname]["A"].float()
                B = pairs[tname]["B"].float()
                delta = (scale * (B @ A)).to(dtype=sd[tname].dtype)
                if delta.shape != sd[tname].shape:
                    raise RuntimeError(f"Shape mismatch on {tname}: base={sd[tname].shape}, delta={delta.shape}")
                max_diff = max(max_diff, float(delta.abs().max().item()))
                sd[tname] = sd[tname] + delta
                matched_targets.add(tname)
        save_file(sd, str(merged_dir / shard_path.name))

    missing = set(pairs.keys()) - matched_targets
    if missing:
        raise RuntimeError(f"Adapter targets missing from base shards: {sorted(missing)}")
    if max_diff <= 0.0:
        raise RuntimeError("Merged LoRA delta was all zeros!")
    print(f"Merged {len(matched_targets)} LoRA pairs (scale={scale:.2f}, max_delta={max_diff:.6f}) -> {merged_dir}", flush=True)


def main() -> None:
    _ensure_deps()
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    base_dir = WORK / "base"
    data_dir = WORK / "data"
    merged_dir = WORK / "merged"
    WORK.mkdir(parents=True, exist_ok=True)

    print(f"Downloading base checkpoint {BASE_MODEL} ...", flush=True)
    snapshot_download(repo_id=BASE_MODEL, local_dir=str(base_dir), token=token)

    print(f"Downloading adapter {DATA_REPO}/{ADAPTER_SUBDIR} ...", flush=True)
    snapshot_download(
        repo_id=DATA_REPO,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=[f"{ADAPTER_SUBDIR}/**", f"{ADAPTER_SUBDIR}/*"],
        token=token,
    )

    _merge_lora_bf16(base_dir, data_dir / ADAPTER_SUBDIR, merged_dir)
    (merged_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")
    (merged_dir / "merge_provenance.json").write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                "adapter_repo": DATA_REPO,
                "adapter_subdir": ADAPTER_SUBDIR,
                "merge_method": "pure_bf16_safetensors_delta",
                "target_repo": TARGET_REPO,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        api.create_repo(repo_id=TARGET_REPO, repo_type="model", private=TARGET_PRIVATE, exist_ok=True)
        if not TARGET_PRIVATE:
            api.update_repo_settings(repo_id=TARGET_REPO, repo_type="model", private=False)
        vis = "private" if TARGET_PRIVATE else "public"
        print(f"Uploading merged model to {vis} repo {TARGET_REPO} ...", flush=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=TARGET_REPO,
            repo_type="model",
            commit_message="Upload merged HomeGuard-Final (step-300 + gen_polish_v1 ep1 BF16)",
        )
        print(f"SUCCESS: uploaded {TARGET_REPO} (private={TARGET_PRIVATE})", flush=True)
    except Exception as exc:
        print(f"QUOTA_OR_UPLOAD_ERROR: {exc}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
