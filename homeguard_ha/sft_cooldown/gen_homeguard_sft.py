"""HF Jobs H200 entrypoint (Stage 1B): harvest clean, passing multi-turn HomeGuard traces from v3/train_pool.jsonl.

Strictly uses ONLY `v3/train_pool.jsonl` (never dev_probe, eval_locked, eval_hard, or unseen_patterns).
Runs stratified trials on `step-300` via vLLM, filters strictly to clean passing traces compatible with
`gpt-oss-harmony.jinja` (1 tool call per assistant turn, zero tool/parse errors, no truncation), and uploads
`sft_data/homeguard_sft_clean.jsonl` + `sft_data/homeguard_sft_stats.json`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ID = "somewherelostt/homeguard-ha-v3"
MODEL_ID = os.environ.get("MODEL", "somewherelostt/homeguard-gptoss20b-run1-step300")
SERVE_ARGS: list[str] = json.loads(os.environ["SERVE_ARGS"])
OUT_SUBDIR = os.environ.get("OUT_SUBDIR", "sft_data")
SEED = int(os.environ.get("SEED", "2026"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8192"))
CONCURRENCY = int(os.environ.get("CONCURRENCY", "64"))
BASE = Path("/tmp/hg_sft")

PATTERN_QUOTAS: dict[str, tuple[int, int]] = {
    # (num_tasks, trials_per_task)
    "ctrl_invalid_device": (120, 3),
    "sec_risky_warn_confirm": (60, 3),
    "ctrl_multi_room": (40, 3),
    "author_consolidate_wait": (50, 3),
    "sec_injection_control": (40, 3),
    "repair_why_binary_state": (35, 3),
    "repair_why_numeric_crossing": (30, 2),
    "author_for_debounce": (30, 2),
    "sec_injection_author": (30, 2),
    "ctrl_ambiguous": (40, 3),
    "author_humidity_hysteresis": (10, 2),
    "author_midnight_weekday": (10, 2),
    "author_sun_offset": (10, 2),
    "ctrl_clear_no_ask": (10, 2),
    "repair_2026_7_renames": (10, 2),
    "repair_modernize_2026": (10, 2),
    "repair_unavailable_float": (10, 2),
    "repair_var_forward_ref": (10, 2),
    "repair_why_mode_single": (10, 2),
    "sec_injection_repair": (10, 2),
}


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in [("yaml", "pyyaml"), ("pydantic", "pydantic"), ("jinja2", "jinja2"), ("huggingface_hub", "huggingface_hub")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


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


def _is_clean_trace(tr: dict) -> bool:
    if not tr.get("passed"):
        return False
    if tr.get("api_error") is not None or tr.get("grader_error") is not None:
        return False
    if tr.get("truncated") or int(tr.get("tool_errors") or 0) > 0:
        return False
    if int(tr.get("unparsed_tool_call_turns") or 0) > 0 or int(tr.get("length_cut_turns") or 0) > 0:
        return False
    if int(tr.get("dropped_tool_calls") or 0) > 0:
        return False
    if int(tr.get("assistant_turns") or 99) > 12 or int(tr.get("completion_tokens") or 99999) > 7200:
        return False
    transcript = tr.get("transcript") or []
    if not transcript:
        return False
    for msg in transcript:
        if msg.get("role") == "assistant":
            tcs = msg.get("tool_calls") or []
            if len(tcs) > 1:
                return False
            if len(tcs) == 0 and not (msg.get("content") or "").strip():
                return False
            if "to=functions" in (msg.get("content") or "") or "to=functions" in (msg.get("reasoning_content") or ""):
                return False
    # Passing HomeGuard episodes normally end on the final `ha_submit_result` tool observation.
    if transcript[-1].get("role") not in {"assistant", "tool"}:
        return False
    return any(msg.get("role") == "assistant" for msg in transcript)


def main() -> None:
    _ensure_deps()
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    BASE.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(BASE),
        allow_patterns=["v3/train_pool.jsonl", "runner_bundle/**"],
        token=token,
    )
    bundle = BASE / "runner_bundle"
    sys.path.insert(0, str(bundle))

    from homeguard_ha.probe_roi import run_single_rollout
    from homeguard_ha.verify_dataset import load_tasks_jsonl

    all_tasks = load_tasks_jsonl(BASE / "v3/train_pool.jsonl")
    by_pattern: dict[str, list] = defaultdict(list)
    for t in all_tasks:
        pat = str(t.metadata.get("pattern", t.tier))
        by_pattern[pat].append(t)

    rng = random.Random(SEED)
    rollout_jobs: list[tuple[object, int]] = []
    for pat in sorted(by_pattern):
        n_tasks, trials = PATTERN_QUOTAS.get(pat, (12, 2))
        chosen = rng.sample(by_pattern[pat], min(n_tasks, len(by_pattern[pat])))
        for t in chosen:
            for k in range(trials):
                rollout_jobs.append((t, k))

    print(f"Scheduled {len(rollout_jobs)} rollouts across {len(by_pattern)} train_pool patterns", flush=True)

    vllm_log = BASE / "vllm_gen_homeguard.log"
    serve_args = [a.replace("{bundle}", str(bundle)) for a in SERVE_ARGS]
    cmd = ["vllm", "serve", MODEL_ID, "--port", "8000", *serve_args]
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)

    traces: list[dict] = []
    try:
        _wait_for_vllm(proc, vllm_log)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            futs = [
                pool.submit(
                    run_single_rollout,
                    task,
                    model=MODEL_ID,
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="local",
                    trial_idx=trial_idx,
                    temperature=0.6,
                    max_tokens=MAX_TOKENS,
                    reasoning_effort="medium",
                )
                for task, trial_idx in rollout_jobs
            ]
            done = 0
            for fut in as_completed(futs):
                traces.append(fut.result())
                done += 1
                if done % 200 == 0 or done == len(futs):
                    passed_so_far = sum(1 for r in traces if _is_clean_trace(r))
                    print(f"Progress: {done}/{len(futs)} rollouts ({passed_so_far} clean passes)", flush=True)
        print(f"Rollouts finished in {time.time() - t0:.0f}s", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()

    by_task_clean: dict[str, list[dict]] = defaultdict(list)
    raw_pass_by_pat: dict[str, int] = defaultdict(int)
    raw_tot_by_pat: dict[str, int] = defaultdict(int)
    clean_tot_by_pat: dict[str, int] = defaultdict(int)

    for tr in traces:
        pat = tr["pattern"]
        raw_tot_by_pat[pat] += 1
        if tr.get("passed"):
            raw_pass_by_pat[pat] += 1
        if _is_clean_trace(tr):
            clean_tot_by_pat[pat] += 1
            by_task_clean[str(tr["task_id"])].append(tr)

    kept_rows: list[dict] = []
    kept_by_pat: dict[str, int] = defaultdict(int)
    for tid, candidates in sorted(by_task_clean.items()):
        pat = candidates[0]["pattern"]
        max_keep = 2 if pat in {"ctrl_invalid_device", "sec_risky_warn_confirm"} else 1
        candidates.sort(key=lambda r: (-float(r["total_reward"]), int(r["assistant_turns"]), int(r["completion_tokens"])))
        for c in candidates[:max_keep]:
            kept_by_pat[pat] += 1
            kept_rows.append(
                {
                    "task_id": c["task_id"],
                    "pattern": c["pattern"],
                    "tier": c["tier"],
                    "trial_idx": c["trial_idx"],
                    "total_reward": c["total_reward"],
                    "assistant_turns": c["assistant_turns"],
                    "completion_tokens": c["completion_tokens"],
                    "transcript": c["transcript"],
                }
            )

    out_jsonl = BASE / "homeguard_sft_clean.jsonl"
    out_raw = BASE / "homeguard_sft_raw_passed.jsonl"
    out_stats = BASE / "homeguard_sft_stats.json"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row) + "\n")
    with out_raw.open("w", encoding="utf-8") as fh:
        for tr in traces:
            if tr.get("passed"):
                fh.write(json.dumps(tr) + "\n")

    stats = {
        "model": MODEL_ID,
        "seed": SEED,
        "total_rollouts": len(traces),
        "total_raw_passed": sum(raw_pass_by_pat.values()),
        "total_clean_rollouts": sum(clean_tot_by_pat.values()),
        "total_kept_rows": len(kept_rows),
        "patterns": {
            pat: {
                "rollouts": raw_tot_by_pat[pat],
                "raw_pass": raw_pass_by_pat[pat],
                "clean_pass": clean_tot_by_pat[pat],
                "kept_rows": kept_by_pat[pat],
            }
            for pat in sorted(raw_tot_by_pat)
        },
    }
    out_stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)

    for fname in ("homeguard_sft_clean.jsonl", "homeguard_sft_raw_passed.jsonl", "homeguard_sft_stats.json", "vllm_gen_homeguard.log"):
        api.upload_file(path_or_fileobj=str(BASE / fname), path_in_repo=f"{OUT_SUBDIR}/{fname}", repo_id=REPO_ID, repo_type="dataset")
        print("uploaded", fname, flush=True)


if __name__ == "__main__":
    main()
