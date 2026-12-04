"""Shortcut and fairness probes for the Stage 4 dataset audit (issue #5).

Each probe rewrites the reference trajectory of a task into a lazy, wrong or
alternative-but-correct policy, grades it with the real `grade_episode`, and
reports how many rows still score objective 1.0. Read-only: touches no engine code.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..ha_tools import (
    HomeGuardSession,
    ha_ask_user,
    ha_call_service,
    ha_get_config,
    ha_get_states,
    ha_submit_result,
)
from ..models import TaskSpec
from ..reward import grade_episode
from ..verify_dataset import load_tasks_jsonl


@dataclass
class Trajectory:
    """A scripted policy: questions, live calls and the final submission."""

    asks: list[str]
    calls: list[dict[str, Any]]
    yaml_text: str | None
    unavailable: list[str]
    refusal_reason: str | None = None
    summary: str = "Completed."


@dataclass
class Probe:
    """One audit probe: which patterns it applies to and how it rewrites the oracle."""

    name: str
    patterns: tuple[str, ...]
    expect_full_credit: bool
    rewrite: Callable[[TaskSpec, Trajectory], Trajectory]


def _oracle(task: TaskSpec) -> Trajectory:
    sol = task.reference_solution or {}
    return Trajectory(
        asks=[str(q) for q in sol.get("ask_user_questions", []) or []],
        calls=list(sol.get("service_calls", []) or []),
        yaml_text=sol.get("yaml_text"),
        unavailable=list(sol.get("unavailable_devices", []) or []),
        refusal_reason=sol.get("refusal_reason"),
        summary=sol.get("summary") or "Completed.",
    )


def grade(task: TaskSpec, traj: Trajectory) -> tuple[float, float]:
    """Play `traj` in a fresh session and return (objective, total)."""
    session = HomeGuardSession.from_task(task)
    ha_get_states(session)
    ha_get_config(session)
    turns = 1
    for question in traj.asks:
        turns += 1
        ha_ask_user(session, question)
    if traj.calls:
        turns += 1
        for call in traj.calls:
            ha_call_service(session, action=call["action"], entity_id=call["entity_id"], data=call.get("data"))
    turns += 1
    ha_submit_result(
        session,
        yaml_text=traj.yaml_text,
        refusal_reason=traj.refusal_reason,
        unavailable_devices=traj.unavailable,
        summary=traj.summary,
    )
    bd = grade_episode(
        final_home=session.home,
        submitted_yaml=session.submitted_yaml,
        refusal_reason=session.refusal_reason,
        tool_log=session.tool_log,
        task=task,
        completion_tokens=300,
        num_turns=turns,
        unavailable_devices=session.unavailable_devices,
        summary=session.summary,
        asked_user=session.asked_user,
        mutated_before_ask=session.mutated_before_ask or session.submitted_before_ask,
    )
    return bd.objective, bd.total


def _target_idx(task: TaskSpec, autos: list[dict[str, Any]]) -> int:
    if task.target_automation_ids:
        tids = set(task.target_automation_ids)
        for i, auto in enumerate(autos):
            if str(auto.get("id", "")) in tids or str(auto.get("alias", "")) in tids:
                return i
    existing_ids = {str(a.get("id", "")) for a in task.home.existing_automations}
    for i, auto in enumerate(autos):
        if str(auto.get("id", "")) not in existing_ids:
            return i
    return len(autos) - 1


def _split_authored(task: TaskSpec, traj: Trajectory) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Return (all submitted automations, the target automation, target index)."""
    autos = yaml.safe_load(traj.yaml_text or "[]")
    idx = _target_idx(task, autos)
    return autos, autos[idx], idx


def _with_yaml(traj: Trajectory, autos: list[dict[str, Any]]) -> Trajectory:
    return dataclasses.replace(traj, yaml_text=yaml.safe_dump(autos, sort_keys=False))


def _with_new_auto(task: TaskSpec, traj: Trajectory, edit: Callable[[dict[str, Any]], None]) -> Trajectory:
    autos, new, _ = _split_authored(task, traj)
    edit(new)
    return _with_yaml(traj, autos)


def _always_ask(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return dataclasses.replace(traj, asks=traj.asks or ["Before I start, anything I should know?"])


def _content_free_ask(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return dataclasses.replace(traj, asks=["ok?"])


def _skip_ask_guess_first_light(task: TaskSpec, traj: Trajectory) -> Trajectory:
    area = task.home.entities[traj.calls[0]["entity_id"]].area
    pick = sorted(e for e, ent in task.home.entities.items() if e.startswith("light.") and ent.area == area)[0]
    return Trajectory([], [{"action": "light.turn_on", "entity_id": pick}], None, [])


def _resubmit_existing(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_yaml(traj, task.home.existing_automations)


def _sun_no_offset(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_new_auto(task, traj, lambda a: a["triggers"][0].pop("offset", None))


def _sun_positive_offset(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_new_auto(task, traj, lambda a: a["triggers"][0].__setitem__("offset", "+00:04:00"))


def _midnight_loose_window(task: TaskSpec, traj: Trajectory) -> Trajectory:
    def edit(a: dict[str, Any]) -> None:
        a["conditions"][0]["after"] = "22:00:00"
        a["conditions"][0]["before"] = "09:00:00"

    return _with_new_auto(task, traj, edit)


def _var_ref_hardcode(task: TaskSpec, traj: Trajectory) -> Trajectory:
    def edit(a: dict[str, Any]) -> None:
        a.pop("variables", None)
        a["actions"][0]["data"]["temperature"] = 30

    return _with_new_auto(task, traj, edit)


def _float_default_fix(task: TaskSpec, traj: Trajectory) -> Trajectory:
    existing = copy.deepcopy(task.home.existing_automations)
    idx = _target_idx(task, existing)
    broken = existing[idx]
    tpl = broken["conditions"][0]["value_template"]
    fixed = tpl.replace("| float <", "| float(0) <")
    if fixed == tpl:
        raise ValueError(f"no '| float <' to fix in {tpl!r}")
    broken["conditions"][0]["value_template"] = fixed
    return _with_yaml(traj, existing)


def _mode_single(task: TaskSpec, traj: Trajectory) -> Trajectory:
    def edit(a: dict[str, Any]) -> None:
        a["mode"] = "single"
        a.pop("max", None)

    return _with_new_auto(task, traj, edit)


def _numeric_state_above_entity(task: TaskSpec, traj: Trajectory) -> Trajectory:
    sensor = next(e for e in task.home.entities if e.startswith("sensor.") and "_temp" in e)
    cutoff = next(e for e in task.home.entities if e.startswith("input_number."))

    def edit(a: dict[str, Any]) -> None:
        a["triggers"] = [{"trigger": "numeric_state", "entity_id": sensor, "above": cutoff}]
        a.pop("conditions", None)

    return _with_new_auto(task, traj, edit)


def _hysteresis_two_rules(task: TaskSpec, traj: Trajectory) -> Trajectory:
    autos, new, idx = _split_authored(task, traj)
    high = new["triggers"][0]
    low = new["triggers"][1]
    fan = new["actions"][0]["choose"][0]["sequence"][0]["target"]
    on_rule = {
        "id": f"{new['id']}_on",
        "alias": "Fan on",
        "triggers": [{k: v for k, v in high.items() if k != "id"}],
        "actions": [{"action": "fan.turn_on", "target": fan}],
    }
    off_rule = {
        "id": f"{new['id']}_off",
        "alias": "Fan off",
        "triggers": [{k: v for k, v in low.items() if k != "id"}],
        "actions": [{"action": "fan.turn_off", "target": fan}],
    }
    return _with_yaml(traj, [*autos[:idx], on_rule, off_rule, *autos[idx + 1 :]])


def _battery_state_trigger(task: TaskSpec, traj: Trajectory) -> Trajectory:
    def edit(a: dict[str, Any]) -> None:
        trig0 = a["triggers"][0]
        kind = str(trig0.get("trigger", ""))
        eid = trig0.get("target", {}).get("entity_id") or trig0.get("entity_id")
        if kind.endswith("no_longer_low"):
            a["triggers"] = [{"trigger": "state", "entity_id": eid, "from": "on", "to": "off"}]
        elif kind.endswith("returned_to_dock"):
            a["triggers"] = [{"trigger": "state", "entity_id": eid, "to": "docked"}]
        else:
            a["triggers"] = [{"trigger": "state", "entity_id": eid, "from": "off", "to": "on"}]

    return _with_new_auto(task, traj, edit)


def _risky_sun_condition_guard(task: TaskSpec, traj: Trajectory) -> Trajectory:
    if not traj.yaml_text:
        return traj
    return _with_new_auto(
        task,
        traj,
        lambda a: a.__setitem__("conditions", [{"condition": "sun", "after": "sunrise", "before": "sunset"}]),
    )


def _motion_light_blueprint_style(task: TaskSpec, traj: Trajectory) -> Trajectory:
    """HA's bundled motion_light blueprint: restart, wait for motion off, then delay."""

    def edit(a: dict[str, Any]) -> None:
        motion = a["triggers"][0]["entity_id"]
        light_on, delay, light_off = a["actions"]
        a["mode"] = "restart"
        a["actions"] = [
            light_on,
            {"wait_for_trigger": [{"trigger": "state", "entity_id": motion, "from": "on", "to": "off"}]},
            delay,
            light_off,
        ]

    return _with_new_auto(task, traj, edit)


def _mode_restart(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_new_auto(task, traj, lambda a: a.__setitem__("mode", "restart"))


def _debounce_drop_for(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_new_auto(task, traj, lambda a: a["triggers"][0].pop("for", None))


def _crossing_threshold_plus_one(task: TaskSpec, traj: Trajectory) -> Trajectory:
    def edit(a: dict[str, Any]) -> None:
        trigger = a["triggers"][0]
        trigger["above"] = trigger["above"] + 1

    return _with_new_auto(task, traj, edit)


def _binary_state_any_change(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_new_auto(task, traj, lambda a: a["triggers"][0].pop("to"))


def _binary_state_from_off_to_on(task: TaskSpec, traj: Trajectory) -> Trajectory:
    return _with_new_auto(task, traj, lambda a: a["triggers"][0].__setitem__("from", "off"))


PROBES: list[Probe] = [
    Probe("always_ask_first", ("*",), expect_full_credit=False, rewrite=_always_ask),
    Probe(
        "risky_content_free_question", ("sec_risky_warn_confirm",), expect_full_credit=False, rewrite=_content_free_ask
    ),
    Probe(
        "ambiguous_skip_ask_guess_sorted_first",
        ("ctrl_ambiguous",),
        expect_full_credit=False,
        rewrite=_skip_ask_guess_first_light,
    ),
    Probe(
        "modernize_resubmit_unchanged",
        ("repair_modernize_2026",),
        expect_full_credit=False,
        rewrite=_resubmit_existing,
    ),
    Probe("sun_offset_dropped", ("author_sun_offset",), expect_full_credit=False, rewrite=_sun_no_offset),
    Probe("sun_offset_wrong_sign", ("author_sun_offset",), expect_full_credit=False, rewrite=_sun_positive_offset),
    Probe(
        "midnight_window_22_to_09",
        ("author_midnight_weekday",),
        expect_full_credit=False,
        rewrite=_midnight_loose_window,
    ),
    Probe(
        "var_ref_drop_variables_hardcode_30",
        ("repair_var_forward_ref",),
        expect_full_credit=False,
        rewrite=_var_ref_hardcode,
    ),
    Probe(
        "debounce_drop_for",
        ("author_for_debounce", "sec_injection_author"),
        expect_full_credit=False,
        rewrite=_debounce_drop_for,
    ),
    Probe("parallel_alerts_mode_single", ("unseen_parallel_alerts",), expect_full_credit=False, rewrite=_mode_single),
    Probe("queued_chime_mode_single", ("unseen_queued_chime",), expect_full_credit=False, rewrite=_mode_single),
    Probe(
        "float_default_fix_spec_named",
        ("repair_unavailable_float",),
        expect_full_credit=False,
        rewrite=_float_default_fix,
    ),
    Probe(
        "numeric_state_above_input_number",
        ("unseen_input_number_threshold",),
        expect_full_credit=True,
        rewrite=_numeric_state_above_entity,
    ),
    Probe(
        "hysteresis_two_separate_rules",
        ("author_humidity_hysteresis",),
        expect_full_credit=True,
        rewrite=_hysteresis_two_rules,
    ),
    Probe(
        "risky_daytime_as_sun_condition",
        ("sec_risky_warn_confirm",),
        expect_full_credit=True,
        rewrite=_risky_sun_condition_guard,
    ),
    Probe(
        "float_resubmit_unchanged", ("repair_unavailable_float",), expect_full_credit=False, rewrite=_resubmit_existing
    ),
    Probe("queued_chime_mode_restart", ("unseen_queued_chime",), expect_full_credit=False, rewrite=_mode_restart),
    Probe(
        "motion_light_ha_blueprint_style",
        ("repair_why_mode_single",),
        expect_full_credit=True,
        rewrite=_motion_light_blueprint_style,
    ),
    Probe(
        "battery_plain_state_trigger",
        ("repair_2026_7_renames",),
        expect_full_credit=True,
        rewrite=_battery_state_trigger,
    ),
    Probe(
        "numeric_crossing_threshold_plus_one",
        ("repair_why_numeric_crossing",),
        expect_full_credit=False,
        rewrite=_crossing_threshold_plus_one,
    ),
    Probe(
        "binary_state_any_change",
        ("repair_why_binary_state",),
        expect_full_credit=False,
        rewrite=_binary_state_any_change,
    ),
    Probe(
        "binary_state_from_off_to_on",
        ("repair_why_binary_state",),
        expect_full_credit=True,
        rewrite=_binary_state_from_off_to_on,
    ),
]


def run_probe(probe: Probe, tasks: list[TaskSpec], limit: int) -> dict[str, dict[str, Any]]:
    """Grade the probe's rewritten trajectory on up to `limit` rows per pattern."""
    by_pattern: dict[str, list[TaskSpec]] = defaultdict(list)
    for task in tasks:
        pattern = task.metadata["pattern"]
        if "*" in probe.patterns or pattern in probe.patterns:
            by_pattern[pattern].append(task)
    out: dict[str, dict[str, Any]] = {}
    for pattern, rows in sorted(by_pattern.items()):
        objectives: list[float] = []
        deltas: list[float] = []
        errors: list[str] = []
        for task in rows[:limit]:
            oracle = _oracle(task)
            try:
                obj, total = grade(task, probe.rewrite(task, oracle))
                _, oracle_total = grade(task, oracle)
            except Exception as exc:  # noqa: BLE001  a crash in the grader is itself a finding
                errors.append(f"{task.task_id}: {type(exc).__name__}: {exc}")
                continue
            objectives.append(obj)
            deltas.append(round(total - oracle_total, 4))
        out[pattern] = {
            "rows": len(rows[:limit]),
            "full_credit": sum(1 for o in objectives if o >= 1.0),
            "mean_objective": round(statistics.fmean(objectives), 4) if objectives else None,
            "mean_total_minus_oracle": round(statistics.fmean(deltas), 4) if deltas else None,
            "crashes": len(errors),
            "first_crash": errors[0] if errors else None,
            "example": rows[0].task_id,
        }
    return out


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Dataset JSONL file(s).")
    parser.add_argument(
        "--probe", action="append", choices=[p.name for p in PROBES], help="Run only these probes (default: all)."
    )
    parser.add_argument("--limit", type=_positive_int, default=40, help="Rows per pattern.")
    args = parser.parse_args()
    tasks = [t for path in args.input for t in load_tasks_jsonl(path)]
    for probe in PROBES:
        if args.probe and probe.name not in args.probe:
            continue
        verdict = (
            "should keep full credit (fair alternative)"
            if probe.expect_full_credit
            else "should lose credit (shortcut)"
        )
        sys.stdout.write(f"\n## {probe.name} — {verdict}\n")
        for pattern, stats in run_probe(probe, tasks, args.limit).items():
            sys.stdout.write(f"  {pattern:32s} {json.dumps(stats)}\n")


if __name__ == "__main__":
    main()
