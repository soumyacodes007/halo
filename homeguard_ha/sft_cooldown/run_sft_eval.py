"""HF Jobs H200 unified evaluator (Stages 3 & 5): merge lightweight PEFT LoRA adapter in pure BF16 safetensors
onto `BASE_MODEL` in `/tmp/merged_model`, serve via vLLM, and run general + HomeGuard evals.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ID = "somewherelostt/homeguard-ha-v3"
BASE_MODEL = os.environ.get("BASE_MODEL", "somewherelostt/homeguard-gptoss20b-run1-step300")
ADAPTER_SUBDIR = os.environ.get("ADAPTER_SUBDIR", "").strip()
MODEL_TAG = os.environ.get("MODEL_TAG", "homeguard-sft")
OUT_SUBDIR = os.environ["OUT_SUBDIR"]
EVAL_MODES = {m.strip().lower() for m in os.environ.get("EVAL_MODES", "general,homeguard").split(",") if m.strip()}
RUNS: list[dict] = json.loads(os.environ.get("RUNS", "[]"))
SERVE_ARGS: list[str] = json.loads(os.environ["SERVE_ARGS"])
CONCURRENCY = int(os.environ.get("CONCURRENCY", "64"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8192"))
TRIALS = int(os.environ.get("TRIALS", "4"))
SEED = int(os.environ.get("SEED", "1234"))
BASE = Path("/tmp/sft_eval")


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in [
        ("yaml", "pyyaml"),
        ("pydantic", "pydantic"),
        ("jinja2", "jinja2"),
        ("huggingface_hub", "huggingface_hub"),
        ("safetensors", "safetensors"),
        ("pandas", "pandas"),
        ("pyarrow", "pyarrow"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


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

    # Copy non-shard files first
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


def _chat_general(served_model: str, prompt: str) -> tuple[str, int, dict]:
    body = {
        "model": served_model,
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
            with urllib.request.urlopen(req, timeout=900) as resp:
                out = json.loads(resp.read())
            choice = out["choices"][0]
            msg = choice["message"]
            diag = {
                "finish_reason": choice.get("finish_reason"),
                "tool_calls": len(msg.get("tool_calls") or []),
                "reasoning_tail": (msg.get("reasoning_content") or msg.get("reasoning") or "")[-400:],
            }
            return msg.get("content") or "", int((out.get("usage") or {}).get("completion_tokens") or 0), diag
        except Exception as exc:
            if attempt == 2:
                return f"__error__ {exc}", 0, {}
            time.sleep(5)
    return "", 0, {}


def _last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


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


def _run_general_eval(served_model: str, out_dir: Path, upload) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(SEED)
    gsm = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    mmlu = pd.read_parquet(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset"))
    arc = pd.read_parquet(hf_hub_download("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", repo_type="dataset"))

    items: list[dict] = []
    for i in rng.sample(range(len(gsm)), 250):
        row = gsm.iloc[i]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        prompt = f"{row['question']}\n\nSolve the problem. End your reply with a final line of the form 'Answer: <number>'."
        items.append({"bench": "gsm8k", "id": int(i), "prompt": prompt, "gold": _norm_num(gold)})
    for i in rng.sample(range(len(mmlu)), 500):
        row = mmlu.iloc[i]
        opts = "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(row["choices"]))
        prompt = f"{row['question']}\n\n{opts}\n\nReply with the letter of the correct option, as 'Answer: <letter>'."
        items.append({"bench": "mmlu", "id": int(i), "subject": row["subject"], "prompt": prompt, "gold": "ABCD"[int(row["answer"])]})
    for i in rng.sample(range(len(arc)), 250):
        row = arc.iloc[i]
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        letters = "ABCDE"[: len(labels)]
        gold_idx = labels.index(row["answerKey"])
        opts = "\n".join(f"{letters[k]}. {t}" for k, t in enumerate(texts))
        prompt = f"{row['question']}\n\n{opts}\n\nReply with the letter of the correct option, as 'Answer: <letter>'."
        items.append({"bench": "arc_challenge", "id": int(i), "prompt": prompt, "gold": letters[gold_idx], "letters": letters})

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        results = list(pool.map(lambda it: _chat_general(served_model, it["prompt"]), items))
    print(f"general generation: {time.time() - t0:.0f}s", flush=True)

    answers = []
    for it, (text, ntok, diag) in zip(items, results):
        if it["bench"] == "gsm8k":
            m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text)
            pred = _norm_num((m.group(1).replace(",", "") if m else _last_number(text)))
        else:
            pred = _letter(text, it.get("letters", "ABCD"))
        answers.append(
            {k: v for k, v in it.items() if k != "prompt"}
            | {
                "pred": pred,
                "correct": pred == it["gold"],
                "completion_tokens": ntok,
                "error": text.startswith("__error__"),
                "empty": not text.strip(),
                "response_tail": text[-300:],
                **diag,
            }
        )

    report: dict = {"model": MODEL_TAG, "base_model": BASE_MODEL, "adapter": ADAPTER_SUBDIR, "benches": {}}
    for bench in ("gsm8k", "mmlu", "arc_challenge"):
        rows = [a for a in answers if a["bench"] == bench]
        n = len(rows)
        acc = sum(a["correct"] for a in rows) / n
        report["benches"][bench] = {
            "n": n,
            "accuracy": acc,
            "stderr": (acc * (1 - acc) / n) ** 0.5,
            "unparsed_rate": sum(a["pred"] is None for a in rows) / n,
            "error_rate": sum(a["error"] for a in rows) / n,
            "mean_completion_tokens": sum(a["completion_tokens"] for a in rows) / n,
            "empty_rate": sum(a["empty"] for a in rows) / n,
            "tool_call_rate": sum(a.get("tool_calls", 0) > 0 for a in rows) / n,
            "accuracy_on_answered": sum(a["correct"] for a in rows if not a["empty"]) / max(1, sum(not a["empty"] for a in rows)),
        }
    print(json.dumps(report, indent=2), flush=True)
    rp_path = out_dir / "general_report.json"
    ans_path = out_dir / "general_answers.jsonl"
    rp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with ans_path.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(a) + "\n" for a in answers)
    upload(rp_path)
    upload(ans_path)


def main() -> None:
    _ensure_deps()
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    BASE.mkdir(parents=True, exist_ok=True)
    datasets = sorted({run["dataset"] for run in RUNS})
    patterns = [*datasets, "runner_bundle/**"]
    if ADAPTER_SUBDIR:
        patterns.append(f"{ADAPTER_SUBDIR}/**")
    data_dir = BASE / "data"
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(data_dir), allow_patterns=patterns, token=token)

    bundle = data_dir / "runner_bundle"
    out_dir = BASE / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_log = out_dir / "vllm.log"

    def upload(path: Path) -> None:
        api.upload_file(path_or_fileobj=str(path), path_in_repo=f"{OUT_SUBDIR}/{path.name}", repo_id=REPO_ID, repo_type="dataset")
        print(f"uploaded {OUT_SUBDIR}/{path.name}", flush=True)

    if ADAPTER_SUBDIR:
        base_dir = BASE / "base_model"
        merged_dir = BASE / "merged_model"
        snapshot_download(repo_id=BASE_MODEL, local_dir=str(base_dir), token=token)
        _merge_lora_bf16(base_dir, data_dir / ADAPTER_SUBDIR, merged_dir)
        model_path_arg = str(merged_dir)
        served_model = MODEL_TAG
    else:
        model_path_arg = BASE_MODEL
        served_model = BASE_MODEL

    serve_args = [a.replace("{bundle}", str(bundle)) for a in SERVE_ARGS]
    cmd = ["vllm", "serve", model_path_arg, "--served-model-name", served_model, "--port", "8000", *serve_args]
    print("Starting:", " ".join(cmd), flush=True)
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    env = dict(os.environ, PYTHONPATH=str(bundle), DUMMY_KEY="local-vllm")

    def probe(dataset: str, effort: str | None, *extra: str) -> None:
        effort_args = ["--reasoning-effort", effort] if effort else []
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "homeguard_ha.probe_roi",
                "run",
                "--dataset",
                str(data_dir / dataset),
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                served_model,
                "--api-key-env",
                "DUMMY_KEY",
                "--max-tokens",
                str(MAX_TOKENS),
                *effort_args,
                *extra,
            ],
            env=env,
        )

    try:
        _wait_for_vllm(proc, vllm_log)
        if "general" in EVAL_MODES:
            _run_general_eval(served_model, out_dir, upload)

        if "homeguard" in EVAL_MODES and RUNS:
            first = RUNS[0]
            sanity = out_dir / "sanity_traces.jsonl"
            probe(first["dataset"], first.get("effort"), "--max-tasks", "4", "--trials", "1", "--concurrency", "4", "--out-traces", str(sanity))
            rows = [json.loads(line) for line in sanity.read_text(encoding="utf-8").splitlines() if line.strip()]
            calls = sum(r["tool_calls"] for r in rows)
            print(f"sanity: tool_calls={calls}", flush=True)
            if calls == 0 or all(r["api_error"] for r in rows):
                upload(sanity)
                raise RuntimeError("sanity gate failed: no tool calls")

            for run in RUNS:
                tr = out_dir / f"{run['name']}_traces.jsonl"
                rp = out_dir / f"{run['name']}_report.json"
                per = ["--per-pattern", str(run["per_pattern"]), "--seed", "0"] if run.get("per_pattern") else []
                t0 = time.time()
                probe(
                    run["dataset"],
                    run.get("effort"),
                    *per,
                    "--trials",
                    str(TRIALS),
                    "--concurrency",
                    str(CONCURRENCY),
                    "--out-traces",
                    str(tr),
                    "--out-report",
                    str(rp),
                )
                print(f"{run['name']}: {time.time() - t0:.0f}s", flush=True)
                upload(tr)
                upload(rp)
                failures = out_dir / f"{run['name']}_failures.md"
                subprocess.check_call([sys.executable, "-m", "homeguard_ha.probe_roi", "failures", "--traces", str(tr), "--out", str(failures)], env=env)
                upload(failures)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        try:
            upload(vllm_log)
        except Exception as exc:
            print("vllm.log upload failed:", exc, flush=True)


if __name__ == "__main__":
    main()
