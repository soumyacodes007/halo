"""HF Jobs H200 entrypoint: Ultra-light 16-step General-Chat-Only LoRA polish (`r=16, scale=1.0, lr=1e-5`)
on `step-300` using 256 clean general_sft_clean.jsonl traces (ZERO HomeGuard traces -> zero tool-call conflict).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ID = "somewherelostt/homeguard-ha-v3"
BASE_MODEL = os.environ.get("BASE_MODEL", "somewherelostt/homeguard-gptoss20b-run1-step300")
OUT_ADAPTER_SUBDIR = os.environ.get("OUT_ADAPTER_SUBDIR", "sft_adapters/gen_polish_v1")
LR = float(os.environ.get("LR", "1e-5"))
EPOCHS = int(os.environ.get("EPOCHS", "1"))
SEED = int(os.environ.get("SEED", "42"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "16"))
N_GENERAL = int(os.environ.get("N_GENERAL", "256"))
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "4096"))
BASE = Path("/tmp/sft_gen_polish")


def _ensure_deps() -> None:
    for mod, pkg in [("peft", "peft"), ("safetensors", "safetensors"), ("huggingface_hub", "huggingface_hub")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _clean_reasoning(text: str) -> str:
    s = (text or "").strip()
    while s.startswith("analysis"):
        s = s[len("analysis") :].lstrip()
    s = re.sub(r"(?:\s*(?:assistant(?:analysis|commentary|final)?|analysis|commentary))+$", "", s)
    return s.strip()


def _tokenize_general(tokenizer, msgs: list[dict], reasoning_effort: str = "medium") -> tuple[list[int], list[int], str] | None:
    kwargs = {"reasoning_effort": reasoning_effort}
    prefix = tokenizer.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True, **kwargs)
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kwargs)

    for m in ("<|channel|>analysis<|message|>analysis", "assistantanalysis<|end|>", "assistant<|end|>"):
        if m in full_text:
            raise AssertionError(f"Artifact {m!r} found in rendered text")
    if not full_text.startswith(prefix) or len(full_text) <= len(prefix):
        return None

    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
    if len(input_ids) > MAX_SEQ_LEN:
        return None

    s0, s1 = len(prefix), len(full_text)
    labels = [-100] * len(input_ids)
    for tidx, (c0, c1) in enumerate(offsets):
        if c1 <= c0:
            continue
        if (c0 >= s0 and c1 <= s1) or (c0 < s1 and c1 > s0 and c0 >= s0):
            labels[tidx] = input_ids[tidx]

    if sum(1 for y in labels if y != -100) == 0:
        return None
    return input_ids, labels, full_text


def main() -> None:
    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    BASE.mkdir(parents=True, exist_ok=True)
    model_dir = BASE / "base_model"
    data_dir = BASE / "data"
    out_dir = BASE / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=["runner_bundle/gpt-oss-harmony.jinja", "sft_data/general_sft_clean.jsonl"],
        token=token,
    )
    snapshot_download(repo_id=BASE_MODEL, local_dir=str(model_dir), token=token)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer.chat_template = (data_dir / "runner_bundle/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    gen_rows = [json.loads(line) for line in (data_dir / "sft_data/general_sft_clean.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(SEED)
    rng.shuffle(gen_rows)
    selected = gen_rows[:N_GENERAL]

    encoded: list[dict] = []
    for idx, row in enumerate(selected):
        msgs = [
            {"role": "user", "content": row["messages"][0]["content"]},
            {"role": "assistant", "thinking": _clean_reasoning(row["messages"][1].get("thinking") or ""), "content": row["messages"][1]["content"]},
        ]
        tok_out = _tokenize_general(tokenizer, msgs)
        if tok_out is None:
            continue
        input_ids, labels, _ = tok_out
        if idx < 5:
            active_txt = tokenizer.decode([t for t, l in zip(input_ids, labels) if l != -100], skip_special_tokens=False)
            masked_txt = tokenizer.decode([t for t, l in zip(input_ids, labels) if l == -100], skip_special_tokens=False)
            assert "<|start|>user" not in active_txt and "<|channel|>final<|message|>" in active_txt and "<|return|>" in active_txt
            assert "<|start|>user<|message|>" in masked_txt
            if idx == 0:
                print(f"[SAMPLE general] active_head={active_txt[:220]!r} active_tail={active_txt[-180:]!r}", flush=True)
        encoded.append({"kind": row["source"], "input_ids": input_ids, "labels": labels})

    print(f"Encoded {len(encoded)} general-only examples: {dict(Counter(s['kind'] for s in encoded))}", flush=True)

    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    total_steps = math.ceil(len(encoded) / GRAD_ACCUM) * EPOCHS
    warmup_steps = min(2, total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    print(f"Training {EPOCHS} epoch: {len(encoded)} examples, grad_accum={GRAD_ACCUM}, total_steps={total_steps}, lr={LR}", flush=True)

    t0 = time.time()
    train_log: list[dict] = []
    global_step = 0
    model.train()

    for epoch in range(1, EPOCHS + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        accum_count = 0

        for idx_in_ep, s_idx in enumerate(order, start=1):
            sample = encoded[s_idx]
            input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device="cuda:0")
            labels = torch.tensor([sample["labels"]], dtype=torch.long, device="cuda:0")
            out = model(input_ids=input_ids, labels=labels)
            (out.loss / GRAD_ACCUM).backward()
            running_loss += float(out.loss.detach().item())
            accum_count += 1

            if (accum_count >= GRAD_ACCUM) or (idx_in_ep == len(order)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                mean_loss = running_loss / accum_count
                cur_lr = scheduler.get_last_lr()[0]
                print(f"epoch={epoch} step={global_step}/{total_steps} loss={mean_loss:.4f} lr={cur_lr:.2e}", flush=True)
                train_log.append({"epoch": epoch, "step": global_step, "loss": round(mean_loss, 5), "lr": cur_lr})
                running_loss = 0.0
                accum_count = 0

        ep_dir = out_dir / f"ep{epoch}"
        model.save_pretrained(str(ep_dir))
        api.upload_folder(folder_path=str(ep_dir), path_in_repo=f"{OUT_ADAPTER_SUBDIR}/ep{epoch}", repo_id=REPO_ID, repo_type="dataset")
        print(f"Uploaded {OUT_ADAPTER_SUBDIR}/ep{epoch} in {time.time() - t0:.0f}s", flush=True)

    metrics_path = out_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps({"base_model": BASE_MODEL, "lr": LR, "r": 16, "lora_alpha": 16, "num_samples": len(encoded), "steps": train_log}, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(metrics_path), path_in_repo=f"{OUT_ADAPTER_SUBDIR}/train_metrics.json", repo_id=REPO_ID, repo_type="dataset")
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
