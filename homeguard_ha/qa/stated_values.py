"""Fairness check for the Stage 4 audit: is every value the reference YAML sets stated to the model?

For each YAML task it takes the times, offsets, durations, thresholds, weekdays and modes of the
automations the reference writes, and counts the ones that appear neither in the prompt and error
log nor in the existing automations. Matching is textual (24h and 12h clock forms, minute and second
durations), so a hit needs a manual read before it counts as a finding.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ..models import TaskSpec
from ..verify_dataset import load_tasks_jsonl

GRADED_KEYS = frozenset(
    {"at", "after", "before", "above", "below", "offset", "for", "temperature", "delay", "max", "mode"}
)
DURATION_KEYS = frozenset({"for", "offset", "delay"})


def _graded_values(node: Any, out: list[tuple[str, Any]]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "weekday" and isinstance(value, list):
                out.extend((key, day) for day in value)
            elif key in GRADED_KEYS and not isinstance(value, (dict, list)):
                out.append((key, value))
            _graded_values(value, out)
    elif isinstance(node, list):
        for item in node:
            _graded_values(item, out)


def _spellings(key: str, value: Any) -> set[str]:
    """Return the lower-case ways a prompt might state `value`."""
    text = str(value).lower()
    clock = re.fullmatch(r"[+-]?(\d\d):(\d\d):(\d\d)", text)
    if not clock:
        return {text}
    hour, minute, second = (int(g) for g in clock.groups())
    forms = {f"{hour:02d}:{minute:02d}", f"{hour}:{minute:02d}"}
    if key in DURATION_KEYS:
        total = hour * 3600 + minute * 60 + second
        if total % 60:
            forms |= {f"{total} s", f"{total}-s", f"{total} second"}
        else:
            forms |= {f"{total // 60} min", f"{total // 60}-min", f"{total // 60} minute"}
        return forms
    suffix = "am" if hour < 12 else "pm"
    hour12 = hour % 12 or 12
    return forms | {f"{hour12} {suffix}", f"{hour12}{suffix}", f"{hour12}:{minute:02d} {suffix}"}


def unstated_values(task: TaskSpec) -> list[str]:
    """Return `key=value` for each graded value the model is never shown."""
    yaml_text = (task.reference_solution or {}).get("yaml_text")
    if not yaml_text:
        return []
    autos = yaml.safe_load(yaml_text)
    targets = set(task.target_automation_ids) or {autos[-1]["id"]}
    values: list[tuple[str, Any]] = []
    _graded_values([a for a in autos if a.get("id") in targets], values)
    shown = f"{task.user_prompt} {task.home.error_log or ''} {json.dumps(task.home.existing_automations)}".lower()
    return [f"{key}={value}" for key, value in values if not any(s in shown for s in _spellings(key, value))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Dataset JSONL file(s).")
    args = parser.parse_args()
    rows: Counter[str] = Counter()
    missing: dict[str, Counter[str]] = defaultdict(Counter)
    example: dict[str, str] = {}
    for path in args.input:
        for task in load_tasks_jsonl(path):
            if not (task.reference_solution or {}).get("yaml_text"):
                continue
            pattern = task.metadata["pattern"]
            rows[pattern] += 1
            for item in unstated_values(task):
                missing[pattern][item] += 1
                example.setdefault(pattern, task.task_id)
    for pattern in sorted(rows):
        top = dict(missing[pattern].most_common(4))
        sys.stdout.write(f"{pattern:32s} rows={rows[pattern]:4d} unstated={top} example={example.get(pattern)}\n")


if __name__ == "__main__":
    main()
