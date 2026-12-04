"""Tests for the Stage 4 audit tooling: probe replay, probe guards and the review sheet."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from homeguard_ha.gen_ha_dataset import PATTERN_WEIGHTS, UNSEEN_PATTERNS, generate_task, write_jsonl
from homeguard_ha.qa.build_review_sheet import COLUMNS, build_rows, write_csv, write_markdown
from homeguard_ha.qa.stage4_probes import PROBES, _float_default_fix, _oracle, _resubmit_existing, grade


@pytest.mark.parametrize("pattern", [p for p, _, _ in PATTERN_WEIGHTS])
def test_oracle_replay_scores_full_objective(pattern: str) -> None:
    task = generate_task(pattern, "train", 1000)
    objective, _ = grade(task, _oracle(task))
    assert objective == 1.0


def test_resubmitting_the_broken_float_automation_loses_credit() -> None:
    task = generate_task("repair_unavailable_float", "train", 1000)
    objective, _ = grade(task, _resubmit_existing(task, _oracle(task)))
    assert objective < 1.0


def test_float_fix_refuses_a_template_it_cannot_rewrite() -> None:
    task = generate_task("repair_unavailable_float", "train", 1000)
    target = task.home.existing_automations[-1]["conditions"][0]
    target["value_template"] = target["value_template"].replace("| float <", "|float <")
    with pytest.raises(ValueError, match="no '| float <'"):
        _float_default_fix(task, _oracle(task))


def test_every_probe_targets_a_generated_pattern() -> None:
    known = {p for p, _, _ in PATTERN_WEIGHTS} | set(UNSEEN_PATTERNS)
    for probe in PROBES:
        assert set(probe.patterns) - {"*"} <= known, probe.name


def _sample(tmp_path: Path, count: int) -> Path:
    path = tmp_path / "sample.jsonl"
    patterns = [p for p, _, _ in PATTERN_WEIGHTS]
    write_jsonl(path, [generate_task(patterns[i % len(patterns)], "train", 1000 + i) for i in range(count)])
    return path


def test_review_sheet_is_seed_deterministic_and_complete(tmp_path: Path) -> None:
    sample = _sample(tmp_path, 12)
    first, second = build_rows(sample, 5, 10), build_rows(sample, 5, 10)
    assert first == second
    assert [r["task_id"] for r in first] != [r["task_id"] for r in build_rows(sample, 6, 10)]
    write_csv(first, tmp_path / "sheet.csv")
    with (tmp_path / "sheet.csv").open(encoding="utf-8", newline="") as fh:
        read = list(csv.DictReader(fh))
    assert tuple(read[0]) == COLUMNS
    assert len(read) == 10
    assert all(r["realistic_prompt"] == "FALSE" for r in read)


def test_review_sheet_quotes_every_prompt_line(tmp_path: Path) -> None:
    rows = build_rows(_sample(tmp_path, 1), 5, 1)
    rows[0]["user_prompt"] = "first line\nsecond line"
    write_markdown(rows, tmp_path / "sheet.md")
    text = (tmp_path / "sheet.md").read_text(encoding="utf-8")
    assert "> first line\n> second line" in text
    assert "(1 rows)" in text


def test_review_sheet_rejects_an_empty_sample(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no tasks"):
        build_rows(empty, 5, 100)
