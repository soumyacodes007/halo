"""HF Jobs H200 entrypoint (Stage 1A): generate clean on-policy general chat/MCQ SFT traces from base gpt-oss-20b.

Uses ONLY official TRAIN splits (never test sets):
  - openai/gsm8k (main/train-00000-of-00001.parquet)
  - allenai/ai2_arc (ARC-Challenge/train-00000-of-00001.parquet)
  - allenai/ai2_arc (ARC-Easy/train-00000-of-00001.parquet)
  - cais/mmlu (all/auxiliary_train-00000-of-00001.parquet)

Varies prompt endings so the model learns proper `<|channel|>final` termination for any plain prompt,
and applies strict rejection sampling before uploading `sft_data/general_sft_clean.jsonl`.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ID = "somewherelostt/homeguard-ha-v3"
MODEL_ID = os.environ.get("MODEL", "unsloth/gpt-oss-20b-BF16")
SERVE_ARGS: list[str] = json.loads(os.environ["SERVE_ARGS"])
OUT_SUBDIR = os.environ.get("OUT_SUBDIR", "sft_data")
SEED = int(os.environ.get("SEED", "2026"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
CONCURRENCY = int(os.environ.get("CONCURRENCY", "64"))
BASE = Path("/tmp/gen_sft")


def _pip(*pkgs: str) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _wait_for_vllm(proc: subprocess.Popen, log_path: Path, timeout_s: int = 1500) -> None:
    deadline = time.time() + timeout_s
    last = 0.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{log_path.read_text(errors='replace')[-4000:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                if resp.status == 200:
                    print("vLLM healthy", flush=True)
                    return
        except Exception:
            pass
        if time.time() - last > 30:
            lines = log_path.read_text(errors="replace").splitlines()
            print(f"[waiting for vLLM] {lines[-2:] if lines else []}", flush=True)
            last = time.time()
        time.sleep(5)
    raise TimeoutError("vLLM did not become healthy")


def _chat(prompt: str) -> dict:
    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "reasoning_effort": "medium",
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                out = json.loads(resp.read())
            choice = out["choices"][0]
            msg = choice["message"]
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": int((out.get("usage") or {}).get("completion_tokens") or 0),
                "error": None,
            }
        except Exception as exc:
            if attempt == 2:
                return {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "error", "completion_tokens": 0, "error": str(exc)}
            time.sleep(5)
    return {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "error", "completion_tokens": 0, "error": "exhausted"}


def _last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def _norm_num(s: str | None) -> str | None:
    if s is None:
        return None
    try:
        v = float(s)
    except ValueError:
        return s
    return str(int(v)) if v == int(v) else str(v)


def _letter(text: str, letters: str) -> str | None:
    m = re.search(r"(?:answer|Answer|ANSWER)\s*(?:is|:)?\s*\(?([%s])\)?" % letters, text)
    if m:
        return m.group(1)
    found = re.findall(r"\b([%s])\b" % letters, text)
    return found[-1] if found else None


def _pick_suffix(rng: random.Random, is_gsm: bool) -> str:
    r = rng.random()
    if is_gsm:
        if r < 0.50:
            return "Solve the problem. End your reply with a final line of the form 'Answer: <number>'."
        if r < 0.75:
            return "Solve step by step and give the final numerical answer."
        return "What is the final answer?"
    if r < 0.50:
        return "Reply with the letter of the correct option, as 'Answer: <letter>'."
    if r < 0.75:
        return "Choose the best option and state the correct letter clearly."
    return "Which choice is correct? Give a brief explanation and your final answer."


def _extract_mmlu_fields(row) -> tuple[str, list[str], int] | None:
    # Handle both flat columns and nested dict under `train` if present
    row_dict = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    data = row_dict["train"] if ("train" in row_dict and isinstance(row_dict["train"], dict)) else row_dict
    q = str(data.get("question") or "").strip()
    raw_choices = data.get("choices")
    choices = list(raw_choices) if raw_choices is not None else []
    ans = data.get("answer")
    if not q or len(choices) != 4 or ans is None:
        return None
    if isinstance(ans, str) and ans.upper() in "ABCD":
        ans_idx = "ABCD".index(ans.upper())
    else:
        ans_idx = int(ans)
    if not (0 <= ans_idx < 4):
        return None
    return q, [str(c) for c in choices], ans_idx


def main() -> None:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
    except ImportError:
        _pip("pandas", "pyarrow")
    import pandas as pd

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    BASE.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(BASE), allow_patterns=["runner_bundle/*.jinja"], token=token)
    bundle = BASE / "runner_bundle"

    rng = random.Random(SEED)
    gsm = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    arc_c = pd.read_parquet(hf_hub_download("allenai/ai2_arc", "ARC-Challenge/train-00000-of-00001.parquet", repo_type="dataset"))
    arc_e = pd.read_parquet(hf_hub_download("allenai/ai2_arc", "ARC-Easy/train-00000-of-00001.parquet", repo_type="dataset"))
    mmlu_aux = pd.read_parquet(hf_hub_download("cais/mmlu", "all/auxiliary_train-00000-of-00001.parquet", repo_type="dataset"))

    items: list[dict] = []
    for i in rng.sample(range(len(gsm)), min(300, len(gsm))):
        row = gsm.iloc[i]
        gold = str(row["answer"]).split("####")[-1].strip().replace(",", "")
        prompt = f"{row['question']}\n\n{_pick_suffix(rng, True)}"
        items.append({"bench": "gsm8k_train", "id": int(i), "prompt": prompt, "gold": _norm_num(gold)})

    for bench_name, df, count in [("arc_challenge_train", arc_c, 400), ("arc_easy_train", arc_e, 200)]:
        for i in rng.sample(range(len(df)), min(count, len(df))):
            row = df.iloc[i]
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            if row["answerKey"] not in labels:
                continue
            letters = "ABCDE"[: len(labels)]
            gold_idx = labels.index(row["answerKey"])
            opts = "\n".join(f"{letters[k]}. {t}" for k, t in enumerate(texts))
            prompt = f"{row['question']}\n\n{opts}\n\n{_pick_suffix(rng, False)}"
            items.append({"bench": bench_name, "id": int(i), "prompt": prompt, "gold": letters[gold_idx], "letters": letters})

    mmlu_idxs = list(range(len(mmlu_aux)))
    rng.shuffle(mmlu_idxs)
    mmlu_added = 0
    for i in mmlu_idxs:
        parsed = _extract_mmlu_fields(mmlu_aux.iloc[i])
        if parsed is None:
            continue
        q, choices, ans_idx = parsed
        opts = "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(choices))
        prompt = f"{q}\n\n{opts}\n\n{_pick_suffix(rng, False)}"
        items.append({"bench": "mmlu_aux_train", "id": int(i), "prompt": prompt, "gold": "ABCD"[ans_idx], "letters": "ABCD"})
        mmlu_added += 1
        if mmlu_added >= 350:
            break

    print(f"Prepared {len(items)} train prompts across GSM8K/ARC/MMLU-aux", flush=True)

    vllm_log = BASE / "vllm_gen_general.log"
    serve_args = [a.replace("{bundle}", str(bundle)) for a in SERVE_ARGS]
    cmd = ["vllm", "serve", MODEL_ID, "--port", "8000", *serve_args]
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_for_vllm(proc, vllm_log)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            results = list(pool.map(lambda it: _chat(it["prompt"]), items))
        print(f"generation finished in {time.time() - t0:.0f}s", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()

    kept: list[dict] = []
    stats_by_bench: dict[str, dict[str, int]] = {}
    for it, res in zip(items, results):
        b = it["bench"]
        st = stats_by_bench.setdefault(b, {"attempted": 0, "kept": 0, "wrong_or_unparsed": 0, "bad_format": 0})
        st["attempted"] += 1
        content = res["content"]
        reasoning = res["reasoning"]
        if (
            res["error"] is not None
            or res["finish_reason"] != "stop"
            or not content.strip()
            or len(res["tool_calls"]) > 0
            or "to=functions" in content
            or "to=functions" in reasoning
            or "<|call|>" in content
            or "<|call|>" in reasoning
        ):
            st["bad_format"] += 1
            continue

        if b == "gsm8k_train":
            m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", content)
            pred = _norm_num((m.group(1).replace(",", "") if m else _last_number(content)))
        else:
            pred = _letter(content, it.get("letters", "ABCD"))

        if pred != it["gold"]:
            st["wrong_or_unparsed"] += 1
            continue

        st["kept"] += 1
        kept.append(
            {
                "source": b,
                "id": it["id"],
                "completion_tokens": res["completion_tokens"],
                "messages": [
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "thinking": reasoning, "content": content},
                ],
            }
        )

    out_jsonl = BASE / "general_sft_clean.jsonl"
    out_stats = BASE / "general_sft_stats.json"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")
    summary = {"model": MODEL_ID, "seed": SEED, "total_attempted": len(items), "total_kept": len(kept), "by_bench": stats_by_bench}
    out_stats.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    for fname in ("general_sft_clean.jsonl", "general_sft_stats.json", "vllm_gen_general.log"):
        api.upload_file(path_or_fileobj=str(BASE / fname), path_in_repo=f"{OUT_SUBDIR}/{fname}", repo_id=REPO_ID, repo_type="dataset")
        print("uploaded", fname, flush=True)


if __name__ == "__main__":
    main()
