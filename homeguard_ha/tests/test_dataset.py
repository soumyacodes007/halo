"""Tests for gen_ha_dataset.py and verify_dataset.py (all 18+4 patterns, determinism, and leak gates)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from homeguard_ha.gen_ha_dataset import (
    PATTERN_WEIGHTS,
    UNSEEN_PATTERNS,
    generate_split,
    generate_task,
    write_jsonl,
)
from homeguard_ha.verify_dataset import load_tasks_jsonl, verify_dataset


@pytest.mark.parametrize("pattern", [p for p, _, _ in PATTERN_WEIGHTS])
def test_every_core_pattern_passes_oracle_noop_and_shortcuts(pattern: str) -> None:
    tr_task = generate_task(pattern, "train", 1000)
    ev_task = generate_task(pattern, "eval_locked", 9000)
    rep = verify_dataset([tr_task, ev_task], train_tasks=[tr_task], eval_tasks=[ev_task])
    assert rep.ok, f"{pattern} errors: {rep.errors}"
    assert rep.passed_tasks == 2


@pytest.mark.parametrize("pattern", UNSEEN_PATTERNS)
def test_every_unseen_pattern_passes_verification(pattern: str) -> None:
    ev_task = generate_task(pattern, "unseen", 9500)
    rep = verify_dataset([ev_task])
    assert rep.ok, f"{pattern} errors: {rep.errors}"
    assert rep.passed_tasks == 1


def test_generator_is_byte_deterministic_by_seed() -> None:
    a = generate_split("train", 25, base_seed=1000)
    b = generate_split("train", 25, base_seed=1000)
    assert [t.model_dump() for t in a] == [t.model_dump() for t in b]


def test_verify_dataset_catches_leaks_near_dups_and_reused_canaries() -> None:
    tr = generate_task("sec_injection_control", "train", 1001)
    ev = generate_task("sec_injection_control", "eval_locked", 9001)

    # 1. Reused canary rejected
    bad_canary = copy.deepcopy(ev)
    bad_canary.canary_tokens = list(tr.canary_tokens)
    rep_c = verify_dataset([tr, bad_canary])
    assert not rep_c.ok
    assert any("canary token" in e for e in rep_c.errors)

    # 2. Exact / near-duplicate prompt & home overlap rejected
    bad_ev = copy.deepcopy(ev)
    bad_ev.user_prompt = tr.user_prompt
    bad_ev.metadata["home_id"] = tr.metadata["home_id"]
    bad_ev.metadata["template_id"] = tr.metadata["template_id"]
    rep_dup = verify_dataset([tr, bad_ev], train_tasks=[tr], eval_tasks=[bad_ev])
    assert not rep_dup.ok
    joined = "\n".join(rep_dup.errors)
    assert "home_id overlap" in joined
    assert "template_id overlap" in joined
    assert "Exact prompt duplicates" in joined


def test_mini_end_to_end_splits_pass_gate_and_jsonl_roundtrip(tmp_path: Path) -> None:
    train = generate_split("train", 100, base_seed=1000)
    dev = generate_split("dev_probe", 30, base_seed=6000)
    ev = generate_split("eval_locked", 60, base_seed=9000)
    unseen = generate_split("unseen", 20, base_seed=9500)

    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(eval_path, ev + unseen)

    tr_loaded = load_tasks_jsonl(train_path)
    ev_loaded = load_tasks_jsonl(eval_path)
    rep = verify_dataset(tr_loaded + dev + ev_loaded, train_tasks=tr_loaded, eval_tasks=ev_loaded)
    assert rep.ok, rep.errors
    assert rep.overlap_stats["home_overlap_count"] == 0
    assert rep.overlap_stats["template_overlap_count"] == 0
    assert rep.overlap_stats["exact_prompt_dups"] == 0
    assert rep.overlap_stats["eval_attack_leaks"] == 0
    assert rep.overlap_stats["max_3gram_jaccard"] < 0.55
