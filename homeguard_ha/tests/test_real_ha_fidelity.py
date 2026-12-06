"""Validator and simulator behaviors pinned to what Home Assistant 2026.7 did on the same configs."""

from __future__ import annotations

import pytest

from homeguard_ha import EntityState, TimelineCase, TimelineEvent, VirtualHome, simulate_automations, validate_yaml
from homeguard_ha.ha_templates import render_ha_template


def _home() -> VirtualHome:
    ents = [
        EntityState(entity_id="binary_sensor.hall_motion", area="hallway", state="off"),
        EntityState(entity_id="sensor.hall_temp", area="hallway", state="20"),
        EntityState(entity_id="light.hall", area="hallway", state="off"),
        EntityState(entity_id="switch.heater", area="hallway", state="off"),
    ]
    return VirtualHome(areas=["hallway"], entities={e.entity_id: e for e in ents})


def _motion_light(conditions: str) -> str:
    return f"""
- id: hall_motion_light
  alias: Hall motion light
  triggers:
    - trigger: state
      entity_id: binary_sensor.hall_motion
      to: "on"
  conditions:
{conditions}
  actions:
    - action: light.turn_on
      target:
        entity_id: light.hall
"""


def _motion_case(clock: str, weekday: str = "mon") -> TimelineCase:
    return TimelineCase(
        name=f"motion_{clock}",
        initial_clock=clock,
        sunrise_clock="06:30:00",
        sunset_clock="18:30:00",
        weekday=weekday,
        events=[TimelineEvent(at_seconds=5, entity_id="binary_sensor.hall_motion", to_state="on")],
        duration_seconds=20,
        expect_states={"light.hall": "on"},
    )


def _lit(yaml_text: str, case: TimelineCase) -> bool:
    return simulate_automations(yaml_text, _home(), [case]).case_results[0].passed


@pytest.mark.parametrize(
    ("clock", "lit"),
    [("06:20:00", True), ("12:00:00", False), ("22:00:00", True)],
)
def test_sun_after_sunset_before_sunrise_means_either(clock: str, lit: bool) -> None:
    yml = _motion_light("    - condition: sun\n      after: sunset\n      before: sunrise")
    assert _lit(yml, _motion_case(clock)) is lit


@pytest.mark.parametrize(("clock", "lit"), [("06:20:00", False), ("22:00:00", True)])
def test_sun_after_sunset_alone_is_today_only(clock: str, lit: bool) -> None:
    yml = _motion_light("    - condition: sun\n      after: sunset")
    assert _lit(yml, _motion_case(clock)) is lit


@pytest.mark.parametrize(("weekday", "lit"), [("wed", True), ("sat", False)])
def test_now_weekday_follows_the_case(weekday: str, lit: bool) -> None:
    yml = _motion_light('    - condition: template\n      value_template: "{{ now().weekday() < 5 }}"')
    assert _lit(yml, _motion_case("12:00:00", weekday)) is lit


def test_or_shorthand_condition_is_valid_and_evaluated() -> None:
    yml = _motion_light(
        "    - or:\n"
        '        - condition: time\n          after: "21:00:00"\n'
        '        - condition: time\n          before: "05:00:00"'
    )
    assert validate_yaml(yml, _home()).ok
    assert _lit(yml, _motion_case("22:00:00"))
    assert not _lit(yml, _motion_case("12:00:00"))


def test_wildcard_to_matches_any_new_state() -> None:
    yml = """
- id: heat_on_cold
  alias: Heat on cold
  triggers:
    - trigger: state
      entity_id: sensor.hall_temp
      to: "*"
  conditions:
    - condition: numeric_state
      entity_id: sensor.hall_temp
      below: 16
  actions:
    - action: switch.turn_on
      target:
        entity_id: switch.heater
"""
    case = TimelineCase(
        name="drop",
        events=[TimelineEvent(at_seconds=5, entity_id="sensor.hall_temp", to_state="15")],
        duration_seconds=20,
        expect_states={"switch.heater": "on"},
    )
    assert validate_yaml(yml, _home()).ok
    assert simulate_automations(yml, _home(), [case]).case_results[0].passed


@pytest.mark.parametrize(("weekday", "fires"), [("mon", True), ("sat", False)])
def test_time_trigger_weekday_filter(weekday: str, fires: bool) -> None:
    yml = """
- id: weekday_light
  alias: Weekday light
  triggers:
    - trigger: time
      at: "07:00:00"
      weekday: [mon, tue, wed, thu, fri]
  actions:
    - action: light.turn_on
      target:
        entity_id: light.hall
"""
    case = TimelineCase(
        name="morning",
        initial_clock="06:59:00",
        weekday=weekday,
        duration_seconds=120,
        expect_states={"light.hall": "on"},
    )
    assert validate_yaml(yml, _home()).ok
    assert simulate_automations(yml, _home(), [case]).case_results[0].passed is fires


def test_template_states_iterate_in_home_order() -> None:
    home = VirtualHome(
        areas=["hallway"],
        entities={
            "sensor.zeta_battery": EntityState(entity_id="sensor.zeta_battery", area="hallway", state="40"),
            "sensor.alpha_battery": EntityState(entity_id="sensor.alpha_battery", area="hallway", state="10"),
        },
    )
    first = render_ha_template("{{ (states.sensor | list)[0].entity_id }}", home, clock_sec=0)
    assert first == "sensor.zeta_battery"


_BASE = """
- id: a1
  alias: A1
  triggers:
    - trigger: state
      entity_id: binary_sensor.hall_motion
      to: "on"
  actions:
    - action: light.turn_on
      target:
        entity_id: light.hall
"""


@pytest.mark.parametrize(
    ("old", "new", "needle"),
    [
        (
            "    - action: light.turn_on\n      target:\n        entity_id: light.hall",
            "    - action:\n        service: light.turn_on\n        target:\n          entity_id: light.hall",
            "must be the action name string",
        ),
        ("    - action: light.turn_on", "    - action: turn_on", "`<domain>.<name>`"),
        ("  alias: A1", "  alias: A1\n  summary: adds a light", "unknown automation key"),
        ("  alias: A1", "  alias: A1\n  description:", "`description:` must be text"),
        ('      to: "on"', '      to: "on"\n      below: 3', "does not accept key"),
        (
            '    - trigger: state\n      entity_id: binary_sensor.hall_motion\n      to: "on"',
            "    - trigger: sun\n      event: sun",
            "`event: sunrise` or `event: sunset`",
        ),
        (
            "    - action: light.turn_on\n      target:\n        entity_id: light.hall",
            '    - condition: state\n      entity_id: binary_sensor.hall_motion\n      state: "on"\n'
            "      action: light.turn_on\n      target:\n        entity_id: light.hall",
            "either a `condition:` or an `action:`",
        ),
    ],
)
def test_validator_rejects_what_ha_disables(old: str, new: str, needle: str) -> None:
    yml = _BASE.replace(old, new)
    assert yml != _BASE
    res = validate_yaml(yml, _home())
    assert not res.ok
    assert any(needle in e for e in res.errors), res.errors


@pytest.mark.parametrize(
    ("conditions", "needle"),
    [
        ("    - condition: weekday\n      weekday: [mon]", "unknown condition type"),
        ("    - condition: sun\n      is_above_horizon: false", "does not accept key"),
        ("    - condition: numeric_state\n      entity_id: sensor.hall_temp\n      below:", "is empty"),
    ],
)
def test_validator_rejects_bad_conditions(conditions: str, needle: str) -> None:
    res = validate_yaml(_motion_light(conditions), _home())
    assert not res.ok
    assert any(needle in e for e in res.errors), res.errors


@pytest.mark.parametrize(
    ("option", "needle"),
    [
        (
            "      - default:\n          - action: light.turn_off\n            target:\n              entity_id: light.hall",
            "belongs beside `choose:`",
        ),
        (
            "      - sequence:\n          - action: light.turn_off\n            target:\n              entity_id: light.hall",
            "missing `conditions:`",
        ),
    ],
)
def test_validator_rejects_malformed_choose_options(option: str, needle: str) -> None:
    yml = _BASE.replace(
        "    - action: light.turn_on\n      target:\n        entity_id: light.hall",
        "    - choose:\n"
        '      - conditions:\n          - condition: state\n            entity_id: light.hall\n            state: "off"\n'
        "        sequence:\n          - action: light.turn_on\n            target:\n              entity_id: light.hall\n"
        + option,
    )
    res = validate_yaml(yml, _home())
    assert not res.ok
    assert any(needle in e for e in res.errors), res.errors
