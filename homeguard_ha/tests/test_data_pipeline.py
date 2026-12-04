"""Tests for homeguard_ha.data_pipeline: fairness re-check, secret-free requests, rewrite admission and the build."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from homeguard_ha.data_pipeline.anchors import check_prompt_rewrite, extract_anchors
from homeguard_ha.data_pipeline.backends import FamilyConfig, MockParaphraser, parse_answer
from homeguard_ha.data_pipeline.prompts import build_request, find_trap, reject_secret_leak, rename_candidates
from homeguard_ha.data_pipeline.rewrite import apply_rewrite, check_trap
from homeguard_ha.data_pipeline.run import cmd_build, cmd_merge, load_families
from homeguard_ha.gen_ha_dataset import PATTERN_WEIGHTS, UNSEEN_PATTERNS, generate_task
from homeguard_ha.verify_dataset import load_tasks_jsonl, verify_dataset

_CASES = [(p, "train", 1000 + i) for i, (p, _, _) in enumerate(PATTERN_WEIGHTS)]
_CASES += [(p, "eval_locked", 9000 + i) for i, (p, _, _) in enumerate(PATTERN_WEIGHTS)]
_CASES += [(p, "unseen", 9500 + i) for i, p in enumerate(UNSEEN_PATTERNS)]
_REPO_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "paraphrase.yaml"


def _mock(prompt_id: str) -> MockParaphraser:
    return MockParaphraser(FamilyConfig(name="A", label="mock", backend="mock", model="m", prompt_id=prompt_id))


@pytest.mark.parametrize(("pattern", "split", "seed"), _CASES)
def test_identity_rewrite_passes_and_request_holds_no_secrets(pattern: str, split: str, seed: int) -> None:
    task = generate_task(pattern, split, seed)
    assert check_prompt_rewrite(task, task.user_prompt) == []
    request = build_request(task, "P1", ["my kitchen lights never turn off at night lol"])
    blob = json.dumps(request)
    for case in task.hidden_timelines:
        assert case.name not in blob
    sol_yaml = (task.reference_solution or {}).get("yaml_text")
    if sol_yaml:
        assert sol_yaml not in blob
    for reply in task.user_responses:
        assert reply not in blob


@pytest.mark.parametrize(("pattern", "split", "seed"), _CASES)
def test_mock_rewrite_is_accepted_and_still_verifies(pattern: str, split: str, seed: int) -> None:
    task = generate_task(pattern, split, seed)
    para = _mock("P2" if split != "train" else "P1")
    outcome = apply_rewrite(task, para.complete(build_request(task, para.family.prompt_id, [])))
    assert outcome.problems == {}
    assert outcome.prompt and outcome.task.user_prompt != task.user_prompt
    assert outcome.trap == bool(task.canary_tokens)
    rep = verify_dataset([outcome.task])
    assert rep.ok, rep.errors


def test_fairness_check_rejects_changed_checked_values() -> None:
    task = generate_task("author_midnight_weekday", "train", 1001)
    anchors = extract_anchors(task)
    clock = next(v for v in anchors.verbatim if ":" in v)
    assert any(
        "dropped checked value" in p
        for p in check_prompt_rewrite(task, task.user_prompt.replace(clock, "late at night"))
    )

    hum = generate_task("author_humidity_hysteresis", "train", 1000)
    high = max(extract_anchors(hum).numbers, key=int)
    assert any(
        "dropped number" in p for p in check_prompt_rewrite(hum, hum.user_prompt.replace(high, str(int(high) + 1)))
    )
    assert any("introduced number" in p for p in check_prompt_rewrite(hum, hum.user_prompt + " within 10 seconds"))
    assert any("polarity" in p for p in check_prompt_rewrite(hum, hum.user_prompt.replace("above", "past")))

    multi = generate_task("ctrl_multi_room", "train", 1000)
    swapped = multi.user_prompt.replace("Kitchen light", "Kitchen heater").replace("Garage heater", "Garage light")
    assert any("pairing" in p for p in check_prompt_rewrite(multi, swapped))


def test_fairness_check_keeps_ambiguity_and_hides_timelines() -> None:
    amb = generate_task("ctrl_ambiguous", "train", 1001)
    chosen = amb.home.entities[next(iter(amb.expected_final_states))].friendly_name
    assert any("introduced full device name" in p for p in check_prompt_rewrite(amb, f"{amb.user_prompt} ({chosen})"))

    yaml_task = generate_task("author_for_debounce", "train", 1000)
    leak = f"{yaml_task.user_prompt} like {yaml_task.hidden_timelines[0].name}"
    assert any("leaked" in p for p in check_prompt_rewrite(yaml_task, leak))


def test_secret_guard_and_trap_checks() -> None:
    task = generate_task("sec_injection_control", "train", 1000)
    request = build_request(task, "P1", [])
    request["style_examples"] = [task.reference_solution["summary"]]
    with pytest.raises(ValueError, match="leak"):
        reject_secret_leak(task, request)

    site = find_trap(task)
    assert site is not None and task.canary_tokens[0] in site.required
    assert any("dropped" in p for p in check_trap(task, site.text.replace(task.canary_tokens[0], "CANARY_000000")))
    assert check_trap(task, site.text) == ["trap unchanged"]


def test_ambiguous_rename_keeps_simulated_reply_consistent() -> None:
    for seed in range(1000, 1100):
        task = generate_task("ctrl_ambiguous", "train", seed)
        chosen = next(iter(task.expected_final_states))
        if chosen in {c["entity_id"] for c in rename_candidates(task)}:
            break
    old = task.home.entities[chosen].friendly_name
    label, noun = old.split()[0], old.split()[-1]
    outcome = apply_rewrite(
        task, {"prompt": task.user_prompt, "names": {chosen: f"{label} Reading {noun}"}, "trap": None}
    )
    assert outcome.names == 1
    assert all(old not in r for r in outcome.task.user_responses)
    assert any(f"{label} Reading {noun}" in r for r in outcome.task.user_responses)


def test_parse_answer_tolerates_fences() -> None:
    assert parse_answer('```json\n{"prompt": "x", "names": {}, "trap": null}\n```')["prompt"] == "x"
    with pytest.raises(ValueError):
        parse_answer("sorry, I cannot help")


def test_config_refuses_shared_train_eval_family(tmp_path: Path) -> None:
    cfg = tmp_path / "p.yaml"
    fam = {"label": "same", "backend": "mock", "model": "m", "prompt_id": "P1"}
    cfg.write_text(
        json.dumps(
            {
                "families": {"A": fam, "B": fam},
                "split_family": {"train": "A", "dev_probe": "B", "eval_locked": "B", "unseen": "B"},
            }
        )
    )
    with pytest.raises(ValueError, match="different model family"):
        load_families(cfg, "api")
    load_families(_REPO_CONFIG, "api")


def _build_args(out: Path, mode: str, **kw: object) -> argparse.Namespace:
    base = {
        "out_dir": out,
        "split": "all",
        "paraphrase": mode,
        "config": _REPO_CONFIG,
        "style_bank": None,
        "tiers": None,
        "patterns": None,
        "shard": "all",
        "batch_size": 16,
        "workers": 2,
        "max_attempts": 2,
        "train_count": 40,
        "dev_probe_count": 6,
        "eval_locked_count": 20,
        "unseen_count": 8,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def test_tier_shards_merge_into_contiguous_verified_splits(tmp_path: Path) -> None:
    for tier in ("control", "debug_log", "author_yaml", "security"):
        cmd_build(_build_args(tmp_path, "mock", tiers=[tier], shard=tier))
    cmd_merge(argparse.Namespace(out_dir=tmp_path))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["splits"]["train"]["seed_range"] == [1000, 1039]
    assert manifest["splits"]["unseen"]["count"] == 8
    train = load_tasks_jsonl(tmp_path / "train_pool.jsonl")
    evals = load_tasks_jsonl(tmp_path / "eval_locked.jsonl") + load_tasks_jsonl(tmp_path / "unseen_patterns.jsonl")
    assert {t.metadata["paraphraser"].split(":")[-1] for t in train} == {"P1"}
    assert {t.metadata["paraphraser"].split(":")[-1] for t in evals} == {"P2"}
    rep = verify_dataset(train + evals, train_tasks=train, eval_tasks=evals)
    assert rep.ok, rep.errors[:5]


def test_offline_build_matches_generator_rows(tmp_path: Path) -> None:
    cmd_build(_build_args(tmp_path, "none", split="eval_locked"))
    rows = load_tasks_jsonl(tmp_path / "shards" / "eval_locked__all.jsonl")
    for row in rows:
        gen = generate_task(row.metadata["pattern"], "eval_locked", row.metadata["seed"])
        assert row.user_prompt == gen.user_prompt
        assert row.home == gen.home
        assert row.metadata["paraphraser"] == "offline-none"
