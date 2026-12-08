"""Convert HomeGuard-HA JSONL datasets into Halo Environmental GRPO flat JSONL format.

Each HomeGuard-HA row ({"prompt": str | list, "task": dict}) is emitted as:
  {"prompt": [{"role": "user", "content": ...}], "task_json": "<serialized TaskSpec>"}

Serializing `task` into `task_json` avoids PyArrow sparse-struct schema expansion across rows with
different entity IDs while matching `HomeGuardHAEnvironment._parse_task()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def normalize_prompt(raw_prompt: Any) -> list[dict[str, str]]:
    """Normalize a string or chat-message prompt into a single/multi-turn message list."""
    if isinstance(raw_prompt, str):
        text = raw_prompt.strip()
        if not text:
            raise ValueError("Empty prompt string encountered during dataset conversion.")
        return [{"role": "user", "content": text}]
    if isinstance(raw_prompt, list) and raw_prompt:
        normalized: list[dict[str, str]] = []
        for msg in raw_prompt:
            if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                raise ValueError(f"Malformed message entry in prompt list: {msg!r}")
            normalized.append({"role": str(msg["role"]), "content": str(msg["content"])})
        return normalized
    raise ValueError(f"Unsupported or empty prompt payload: {type(raw_prompt).__name__}")


def convert_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert one HomeGuard-HA raw dataset row to Halo's flat GRPO JSONL schema."""
    if "prompt" not in row:
        raise KeyError("Dataset row is missing required 'prompt' key.")
    task_payload = row.get("task", row.get("task_json"))
    if task_payload is None:
        raise KeyError("Dataset row is missing required 'task' or 'task_json' key.")

    if isinstance(task_payload, str):
        # Validate JSON round-trip and re-dump compactly.
        parsed_task = json.loads(task_payload)
    elif isinstance(task_payload, dict):
        parsed_task = task_payload
    else:
        raise TypeError(f"Unsupported task payload type: {type(task_payload).__name__}")

    if "task_id" not in parsed_task or "workflow" not in parsed_task:
        raise ValueError("Task payload missing 'task_id' or 'workflow'.")

    return {
        "prompt": normalize_prompt(row["prompt"]),
        "task_json": json.dumps(parsed_task, ensure_ascii=False, separators=(",", ":")),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_jsonl(
    src_path: Path,
    dst_path: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Convert a HomeGuard-HA JSONL file into Halo flat JSONL and verify round-trip integrity."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {src_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    workflows: dict[str, int] = {}

    with src_path.open("r", encoding="utf-8") as fin, dst_path.open("w", encoding="utf-8", newline="\n") as fout:
        for raw_line in fin:
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            flat = convert_row(row)
            task_obj = json.loads(flat["task_json"])
            wf = str(task_obj["workflow"])
            workflows[wf] = workflows.get(wf, 0) + 1
            fout.write(json.dumps(flat, ensure_ascii=False) + "\n")
            rows_written += 1
            if max_rows is not None and rows_written >= max_rows:
                break

    if rows_written == 0:
        raise ValueError(f"Zero rows converted from {src_path} (line count check failed).")

    return {
        "source": str(src_path),
        "output": str(dst_path),
        "rows": rows_written,
        "workflows": workflows,
        "sha256": _sha256_file(dst_path),
    }


def prepare_all(
    *,
    train_in: Path,
    eval_in: Path | None,
    out_dir: Path,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
) -> dict[str, Any]:
    """Prepare train (and optional eval) Halo JSONLs and write `dataset_meta.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train_halo.jsonl"
    meta: dict[str, Any] = {
        "train": convert_jsonl(train_in, train_out, max_rows=max_train_rows),
    }
    if eval_in is not None and eval_in.is_file():
        eval_out = out_dir / "dev_probe_halo.jsonl"
        meta["eval"] = convert_jsonl(eval_in, eval_out, max_rows=max_eval_rows)

    meta_path = out_dir / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HomeGuard-HA JSONL datasets for Halo Environmental GRPO.")
    parser.add_argument(
        "--train-in",
        type=Path,
        default=Path("data/homeguard_v3/train_gptoss_2000.jsonl"),
        help="Input training JSONL path.",
    )
    parser.add_argument(
        "--eval-in",
        type=Path,
        default=Path("data/homeguard_v3/dev_probe.jsonl"),
        help="Optional input dev/eval JSONL path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/halo/data"),
        help="Output directory for Halo JSONLs and dataset_meta.json.",
    )
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional cap on training rows.")
    parser.add_argument("--max-eval-rows", type=int, default=None, help="Optional cap on eval rows.")
    parser.add_argument("--no-eval", action="store_true", help="Skip eval file conversion.")
    args = parser.parse_args()

    meta = prepare_all(
        train_in=args.train_in,
        eval_in=None if args.no_eval else args.eval_in,
        out_dir=args.out_dir,
        max_train_rows=args.max_train_rows,
        max_eval_rows=args.max_eval_rows,
    )
    sys.stdout.write(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
