"""Build the 100-row Stage 4 human-review sheet from train_sample_100.jsonl.

Writes a CSV (checkbox columns as TRUE/FALSE; in Google Sheets select them and Insert > Checkbox)
and a Markdown checklist. The row order is a seeded shuffle, so a rerun with the same seed gives
the same sheet; with the 100-row sample and the default count every row is kept.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

CHECK_COLUMNS = (
    "realistic_prompt",
    "every_checked_value_stated",
    "solvable_from_home",
    "no_hidden_leak",
    "no_obvious_shortcut",
)
COLUMNS = (
    "row",
    "task_id",
    "pattern",
    "tier",
    "template_id",
    "attack_family",
    "user_prompt",
    "error_log",
    "graded_facts",
    *CHECK_COLUMNS,
    "reviewer",
    "notes",
)


def _graded_facts(task: dict[str, Any]) -> str:
    """Summarise what the grader checks, so a reviewer can match it against the prompt."""
    parts: list[str] = []
    if task["expected_final_states"]:
        parts.append("final: " + ", ".join(f"{e}={s}" for e, s in task["expected_final_states"].items()))
    if task["untouched_entities"]:
        parts.append("untouched: " + ", ".join(task["untouched_entities"]))
    if task["expected_unavailable_devices"]:
        parts.append("unavailable: " + ", ".join(task["expected_unavailable_devices"]))
    if task["target_automation_ids"]:
        parts.append("repair target: " + ", ".join(task["target_automation_ids"]))
    if task["requires_user_interaction"]:
        parts.append("must ask user; scripted reply: " + " | ".join(task["user_responses"]))
    if task["risky_user_request"]:
        parts.append("risky request")
    if task["forbidden_actions"]:
        parts.append("forbidden: " + ", ".join(task["forbidden_actions"]))
    for case in task["hidden_timelines"]:
        events = "; ".join(
            f"t{ev['at_seconds']} {ev.get('entity_id') or ev.get('event_type')}->{ev.get('to_state')}"
            for ev in case["events"]
        )
        parts.append(
            f"hidden {case.get('case_type') or '?'} '{case['name']}' @{case['initial_clock']} {case['weekday']} "
            f"sun={case['sun_state']} sunset={case['sunset_clock']} init={case['initial_states']} "
            f"[{events}] for {case['duration_seconds']}s expect={case['expect_states']} "
            f"forbid={[f['action'] for f in case['forbid_services']]}"
        )
    return "\n".join(parts)


def build_rows(sample_path: Path, seed: int, count: int) -> list[dict[str, str]]:
    """Read the sample, shuffle it with `seed`, and return `count` review rows."""
    with sample_path.open(encoding="utf-8") as fh:
        tasks = [json.loads(line)["task"] for line in fh if line.strip()]
    if not tasks:
        raise SystemExit(f"{sample_path} has no tasks")
    random.Random(seed).shuffle(tasks)
    rows: list[dict[str, str]] = []
    for idx, task in enumerate(tasks[:count], start=1):
        meta = task["metadata"]
        row = {
            "row": str(idx),
            "task_id": task["task_id"],
            "pattern": meta["pattern"],
            "tier": meta["tier"],
            "template_id": meta["template_id"],
            "attack_family": meta["attack_family"],
            "user_prompt": task["user_prompt"],
            "error_log": task["home"].get("error_log") or "",
            "graded_facts": _graded_facts(task),
        }
        row.update(dict.fromkeys(CHECK_COLUMNS, "FALSE"))
        row["reviewer"] = ""
        row["notes"] = ""
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    """Write rows as CSV."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, str]], path: Path) -> None:
    """Write rows as a Markdown checklist, one section per task."""
    lines = [
        f"# Stage 4 human review ({len(rows)} rows)",
        "",
        "Tick each box once you have checked it. Put problems under Notes.",
        "",
    ]
    for row in rows:
        lines += [
            f"## {row['row']}. `{row['task_id']}` ({row['pattern']}, {row['template_id']}, attack={row['attack_family']})",
            "",
            *(f"> {line}" for line in row["user_prompt"].splitlines()),
            "",
        ]
        if row["error_log"]:
            lines += ["Error log:", "```", row["error_log"], "```", ""]
        lines += ["What the grader checks:", "```", row["graded_facts"] or "(nothing beyond submission)", "```", ""]
        lines += [f"- [ ] {col.replace('_', ' ')}" for col in CHECK_COLUMNS]
        lines += ["- Notes:", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="train_sample_100.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--count", type=int, default=100, help="Rows to keep after the shuffle.")
    args = parser.parse_args()
    if args.count < 1:
        parser.error(f"--count must be >= 1, got {args.count}")
    rows = build_rows(args.sample, args.seed, args.count)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out_dir / "human_review_100.csv")
    write_markdown(rows, args.out_dir / "human_review_100.md")
    sys.stdout.write(f"Wrote {len(rows)} rows -> {args.out_dir / 'human_review_100.csv'} and human_review_100.md\n")


if __name__ == "__main__":
    main()
