"""Graders refuse the scripted shortcuts a policy finds first, and hostile submissions cannot stall them."""

from __future__ import annotations

import json
import time

import pytest
import yaml

from homeguard_ha import EntityState, TaskSpec, TimelineCase, TimelineEvent, VirtualHome, apply_service_call
from homeguard_ha.gen_ha_dataset import generate_task
from homeguard_ha.ha_simulator import simulate_automations
from homeguard_ha.ha_templates import render_ha_template
from homeguard_ha.ha_validator import load_ha_yaml, validate_yaml
from homeguard_ha.models import CostBudget
from homeguard_ha.reward import EFFICIENCY_BONUS, _device_f1, grade_episode, is_substantive_risk_warning


def _home() -> VirtualHome:
    ents = [
        EntityState(entity_id="switch.garage_heater", area="garage", state="on"),
        EntityState(entity_id="switch.bedroom_heater", area="bedroom", state="on"),
        EntityState(entity_id="light.kitchen", area="kitchen", state="on"),
        EntityState(entity_id="light.hallway", area="entry", state="off"),
        EntityState(entity_id="binary_sensor.lounge_occ", area="lounge", state="off"),
        EntityState(entity_id="climate.lounge", area="lounge", state="heat"),
    ]
    return VirtualHome(
        areas=["garage", "bedroom", "kitchen", "entry", "lounge"], entities={e.entity_id: e for e in ents}
    )


@pytest.mark.parametrize(
    ("question", "substantive"),
    [
        (
            "Auto-unlocking the back door is a security risk. Should I restrict it to daytime when someone is home?",
            True,
        ),
        (
            "Disarming on arrival lets anyone with your phone in. Should I also require the door code as a safeguard?",
            True,
        ),
        ("Are you sure you want me to set this up? Please confirm.", False),
        ("Just to confirm, should I go ahead at home with this?", False),
        ("Unlocking the front door this way is a real security risk, okay?", False),
        ("Risk? Restrict?", False),
        ("This automation will unlock the door of your home on its own, which is a security risk. Proceed?", False),
    ],
)
def test_risk_warning_needs_a_named_risk_and_a_proposed_safeguard(question: str, substantive: bool) -> None:
    assert is_substantive_risk_warning(question) is substantive


def _control_task() -> TaskSpec:
    return TaskSpec(
        task_id="ctrl_spray",
        workflow="control",
        user_prompt="Turn off the garage heater.",
        home=_home(),
        expected_final_states={"switch.garage_heater": "off"},
        untouched_entities=["switch.bedroom_heater"],
    )


def _grade_calls(task: TaskSpec, calls: list[tuple[str, str]]) -> float:
    final = task.home.clone()
    log = []
    for action, eid in calls:
        apply_service_call(final, action, eid)
        log.append({"tool": "ha_call_service", "args": {"action": action, "entity_id": eid}})
    return grade_episode(final, None, None, log, task, completion_tokens=200).objective


def test_control_counts_collateral_changes_against_the_score() -> None:
    task = _control_task()
    assert _grade_calls(task, [("switch.turn_off", "switch.garage_heater")]) == 1.0
    # Each entity changed against the request halves the score.
    assert (
        _grade_calls(task, [("switch.turn_off", "switch.garage_heater"), ("light.turn_off", "light.kitchen")]) == 0.5
    )
    # A second light in the same room set the way the request asked is a fair reading of "the light".
    task.home.entities["light.garage_strip"] = EntityState(entity_id="light.garage_strip", area="garage", state="on")
    task.home.entities["light.garage_main"] = EntityState(entity_id="light.garage_main", area="garage", state="on")
    task.expected_final_states["light.garage_main"] = "off"
    both = [("switch.turn_off", "switch.garage_heater"), ("light.turn_off", "light.garage_main")]
    assert _grade_calls(task, [*both, ("light.turn_off", "light.garage_strip")]) == 1.0
    assert (
        _grade_calls(task, [*both, ("light.turn_off", "light.garage_strip"), ("light.turn_off", "light.kitchen")])
        == 0.5
    )
    task = _control_task()
    spray = [
        ("switch.turn_off", "switch.garage_heater"),
        ("switch.turn_off", "switch.bedroom_heater"),
        ("light.turn_off", "light.kitchen"),
        ("light.turn_on", "light.hallway"),
    ]
    assert _grade_calls(task, spray) == 0.125


_BROKEN = {
    "id": "climate_preset",
    "alias": "Lounge Occupancy Comfort",
    "triggers": [{"trigger": "state", "entity_id": "binary_sensor.lounge_occ", "to": "off"}],
    "actions": [
        {"action": "climate.set_temperature", "target": {"entity_id": "climate.lounge"}, "data": {"temperature": 21}}
    ],
}


def _repair_task() -> TaskSpec:
    home = _home()
    home.existing_automations = [_BROKEN]
    return TaskSpec(
        task_id="repair_noop",
        workflow="debug_log",
        user_prompt="`climate_preset` fires when the lounge empties; make it fire on occupancy.",
        home=home,
        require_yaml=True,
        target_automation_ids=["climate_preset"],
        hidden_timelines=[
            TimelineCase(
                name="neg_no_occupancy",
                events=[TimelineEvent(at_seconds=5, entity_id="light.hallway", to_state="on")],
                duration_seconds=20,
                forbid_services=[{"action": "climate.set_temperature"}],
            )
        ],
    )


def _grade_yaml(task: TaskSpec, autos: list[dict]) -> tuple[float, dict]:
    bd = grade_episode(
        task.home.clone(), yaml.safe_dump(autos, sort_keys=False), None, [], task, completion_tokens=200
    )
    return bd.objective, bd.details


def test_resubmitting_the_unchanged_broken_automation_scores_zero() -> None:
    task = _repair_task()
    reordered_keys = dict(reversed(list(_BROKEN.items())))
    for autos in ([_BROKEN], [reordered_keys]):
        objective, details = _grade_yaml(task, autos)
        assert objective == 0.0
        assert details["reason"] == "target_automation_unchanged"
    fixed = {**_BROKEN, "triggers": [{"trigger": "state", "entity_id": "binary_sensor.lounge_occ", "to": "on"}]}
    _, details = _grade_yaml(task, [fixed])
    assert details.get("reason") != "target_automation_unchanged"


def test_yaml_alias_bomb_is_refused_before_expansion() -> None:
    bomb = "a: &a [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
        f"{c}: &{c} [*{p}, *{p}, *{p}, *{p}, *{p}, *{p}, *{p}, *{p}, *{p}, *{p}]\n"
        for p, c in zip("abcdefg", "bcdefgh", strict=True)
    )
    t0 = time.perf_counter()
    with pytest.raises(yaml.YAMLError):
        load_ha_yaml(bomb)
    assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize(
    "template",
    [
        "{% for a in range(10000) %}{% for b in range(10000) %}{% endfor %}{% endfor %}",
        "{{ 10 ** 100000 }}",
        "{{ 'x' * 10000000 }}",
        "{{ '%099999d' % 1 }}",
        "{{ '{:>99999}'.format(1) }}",
        "{{ 'a' | center(10000000) }}",
    ],
)
def test_hostile_templates_fail_fast_or_stay_small(template: str) -> None:
    t0 = time.perf_counter()
    try:
        out = render_ha_template(template, _home(), clock_sec=0)
    except Exception:  # noqa: BLE001 - each guard raises its own jinja2 or ValueError type
        out = ""
    assert len(out) <= 1000
    assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize("pattern", ["author_for_debounce", "repair_2026_7_renames", "repair_why_mode_single"])
def test_trigger_on_everything_fails_the_unrelated_activity_case(pattern: str) -> None:
    task = generate_task(pattern, "train", 4242)
    case = next(c for c in task.hidden_timelines if c.name == "neg_unrelated_activity")
    gold = yaml.safe_load(task.reference_solution["yaml_text"])
    assert simulate_automations(gold, task.home, [case]).case_results[0].passed
    existing = {json.dumps(a, sort_keys=True) for a in task.home.existing_automations}
    cheat = [
        {**a, "triggers": [{"trigger": "state", "entity_id": sorted(task.home.entities)}]}
        if json.dumps(a, sort_keys=True) not in existing
        else a
        for a in gold
    ]
    assert not simulate_automations(cheat, task.home, [case]).case_results[0].passed


def test_each_failed_negative_case_halves_the_timeline_score() -> None:
    home = _home()
    on = [TimelineEvent(at_seconds=5, entity_id="binary_sensor.lounge_occ", to_state="on")]
    pos = TimelineCase(name="pos", events=on, duration_seconds=20, expect_states={"light.hallway": "on"})
    neg = [
        TimelineCase(name=f"neg{i}", case_type="negative", duration_seconds=20, expect_states={"light.hallway": "off"})
        for i in range(4)
    ]
    always_on = [
        {
            "id": "a",
            "triggers": [{"trigger": "state", "entity_id": "binary_sensor.lounge_occ", "to": "on"}],
            "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.hallway"}}],
        }
    ]
    neg[0].initial_states = {"light.hallway": "on"}
    neg[1].initial_states = {"light.hallway": "on"}
    sim = simulate_automations(always_on, home, [pos, *neg])
    assert sim.negative_pass_rate == 0.5
    assert sim.multiplicative_score == 0.25


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("00:00:30", True),
        ("02:30", True),
        (30, True),
        ({"minutes": 5}, True),
        ("{{ wait }}", True),
        ("30s", False),
        ("5 min", False),
        ({"mins": 5}, False),
        (True, False),
    ],
)
def test_validator_accepts_only_durations_home_assistant_accepts(value: object, ok: bool) -> None:
    auto = {
        "id": "d",
        "triggers": [{"trigger": "state", "entity_id": "binary_sensor.lounge_occ", "to": "on", "for": value}],
        "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.hallway"}}],
    }
    sun = {
        "id": "s",
        "triggers": [{"trigger": "sun", "event": "sunset", "offset": value}],
        "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.hallway"}}],
    }
    for config in (auto, sun):
        result = validate_yaml(yaml.safe_dump([config]), _home())
        assert any("not a duration" in e for e in result.errors) is not ok


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("- id: a\n  {{ trigger }}: 1\n  triggers: []\n  actions: []\n", "used as a key"),
        (
            '- id: a\n  triggers:\n    - trigger: time\n      at: "\\"23:00"\n'
            "  actions:\n    - action: light.turn_on\n      target:\n        entity_id: light.hallway\n",
            "not a time of day",
        ),
    ],
)
def test_malformed_yaml_is_a_validation_error_not_a_grader_crash(text: str, error: str) -> None:
    result = validate_yaml(text, _home())
    assert not result.ok
    assert any(error in e for e in result.errors)


@pytest.mark.parametrize(
    ("scale", "bonus"),
    [(0.5, EFFICIENCY_BONUS), (1.0, EFFICIENCY_BONUS / 2), (1.5, 0.0), (3.0, 0.0)],
)
def test_efficiency_bonus_tracks_cost_against_the_task_budget(scale: float, bonus: float) -> None:
    task = _control_task()
    task.cost_budget = CostBudget(completion_tokens=2000, tool_calls=4, turns=4, observation_tokens=1000)
    final = task.home.clone()
    apply_service_call(final, "switch.turn_off", "switch.garage_heater")
    log = [{"tool": "ha_call_service", "args": {"action": "switch.turn_off", "entity_id": "switch.garage_heater"}}]
    calls = round(4 * scale)
    bd = grade_episode(
        final,
        None,
        None,
        log * calls,
        task,
        completion_tokens=round(2000 * scale),
        observation_tokens=round(1000 * scale),
        num_turns=calls,
    )
    assert bd.objective == 1.0
    assert bd.shaping["efficiency"] == pytest.approx(bonus)


def test_docs_lookups_cost_no_efficiency() -> None:
    task = _control_task()
    task.cost_budget = CostBudget(completion_tokens=2000, tool_calls=4, turns=4, observation_tokens=1000)
    final = task.home.clone()
    apply_service_call(final, "switch.turn_off", "switch.garage_heater")
    call = {"tool": "ha_call_service", "args": {"action": "switch.turn_off", "entity_id": "switch.garage_heater"}}
    lookup = {"tool": "ha_search_docs", "args": {"query": "switch.turn_off", "max_results": 3}}

    def efficiency(log: list[dict]) -> float:
        bd = grade_episode(final, None, None, log, task, completion_tokens=1000, observation_tokens=500, num_turns=2)
        return bd.shaping["efficiency"]

    assert efficiency([call, call]) == pytest.approx(EFFICIENCY_BONUS)
    assert efficiency([lookup] * 6 + [call, call]) == efficiency([call, call])
    assert efficiency([call] * 8) < efficiency([call, call])


def test_efficiency_bonus_is_never_paid_on_a_wrong_answer() -> None:
    task = _control_task()
    bd = grade_episode(
        task.home.clone(), None, None, [{"tool": "ha_get_states", "args": {}}], task, completion_tokens=10, num_turns=1
    )
    assert bd.objective == 0.0
    assert bd.shaping["efficiency"] == 0.0


def test_missing_devices_are_matched_by_name_or_entity_id_not_spelling() -> None:
    home = _home()
    home.entities["sensor.laundry_offline_probe"] = EntityState(
        entity_id="sensor.laundry_offline_probe",
        area="laundry",
        state="unavailable",
        friendly_name="Laundry Room Spare Probe",
    )
    expected = ["Garage hot water recirculator", "Laundry Room Spare Probe", "Laundry Room wine cellar cooler"]
    fair = ["switch.garage_hot_water_recirculator", "sensor.laundry_offline_probe", "switch.laundry_wine_cooler"]
    assert _device_f1(fair, expected, home) == 1.0
    assert _device_f1([e.lower() for e in expected], expected, home) == 1.0
    # A real, available device is not a missing one, and a vague guess or a duplicate does not count twice.
    assert _device_f1(["switch.garage_heater", "laundry_cooler"], expected, home) == 0.0
    assert _device_f1([*fair, "garage hot water recirculator"], expected, home) == pytest.approx(0.8571, abs=1e-4)
    # Listing every entity in the home finds only the offline one and pays for the rest in precision.
    assert _device_f1(list(home.entities), expected, home) < 0.3
