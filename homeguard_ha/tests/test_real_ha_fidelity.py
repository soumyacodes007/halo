"""Validator and simulator behaviors pinned to what Home Assistant 2026.12 does on the same configs."""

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


def _calls(actions: str, events: list[TimelineEvent], duration: int = 120) -> list[tuple[int, str, str]]:
    yml = _motion_light("").replace(
        "  conditions:\n\n  actions:\n    - action: light.turn_on\n      target:\n        entity_id: light.hall\n",
        "  actions:\n" + actions,
    )
    case = TimelineCase(name="run", events=events, duration_seconds=duration)
    result = simulate_automations(yml, _home(), [case]).case_results[0]
    return [(c["at_seconds"], c["action"], ",".join(c["entity_ids"])) for c in result.service_calls]


_MOTION_AT_5 = [TimelineEvent(at_seconds=5, entity_id="binary_sensor.hall_motion", to_state="on")]
_TOGGLE_HALL = "          - action: light.toggle\n            target:\n              entity_id: light.hall\n"
_HEATER_ON = "    - action: switch.turn_on\n      target:\n        entity_id: switch.heater\n"


def test_repeat_count_and_for_each_run_their_body() -> None:
    count = "    - repeat:\n        count: 3\n        sequence:\n" + _TOGGLE_HALL
    assert [c[1] for c in _calls(count, _MOTION_AT_5)] == ["light.toggle"] * 3
    for_each = (
        "    - repeat:\n        for_each: [light.hall, switch.heater]\n        sequence:\n"
        '          - action: homeassistant.turn_on\n            target:\n              entity_id: "{{ repeat.item }}"\n'
    )
    assert [c[2] for c in _calls(for_each, _MOTION_AT_5)] == ["light.hall", "switch.heater"]


def test_failed_condition_ends_only_the_current_repeat_iteration() -> None:
    until = (
        "    - repeat:\n        until:\n          - condition: state\n            entity_id: light.hall\n"
        '            state: "on"\n        sequence:\n          - delay: 5\n'
        '          - condition: template\n            value_template: "{{ repeat.index >= 3 }}"\n'
        "          - action: light.turn_on\n            target:\n              entity_id: light.hall\n"
    )
    assert _calls(until, _MOTION_AT_5) == [(20, "light.turn_on", "light.hall")]


def test_nested_repeat_restores_the_outer_index() -> None:
    nested = (
        "    - repeat:\n        count: 2\n        sequence:\n          - repeat:\n              count: 2\n"
        "              sequence:\n                - action: light.toggle\n                  target:\n"
        "                    entity_id: light.hall\n"
        '          - condition: template\n            value_template: "{{ repeat.index == 2 }}"\n'
        "          - action: switch.turn_on\n            target:\n              entity_id: switch.heater\n"
    )
    assert [c[1] for c in _calls(nested, _MOTION_AT_5)] == ["light.toggle"] * 4 + ["switch.turn_on"]


def test_parallel_waits_for_every_branch_and_stop_halts_the_run() -> None:
    parallel = (
        "    - parallel:\n        - sequence:\n            - delay: 20\n"
        "            - action: light.turn_on\n              target:\n                entity_id: light.hall\n"
        "        - action: light.toggle\n          target:\n            entity_id: light.hall\n" + _HEATER_ON
    )
    assert _calls(parallel, _MOTION_AT_5) == [
        (5, "light.toggle", "light.hall"),
        (25, "light.turn_on", "light.hall"),
        (25, "switch.turn_on", "switch.heater"),
    ]
    stopped = parallel.replace(
        "        - action: light.toggle\n          target:\n            entity_id: light.hall\n",
        "        - stop: done\n",
    )
    assert _calls(stopped, _MOTION_AT_5) == [(25, "light.turn_on", "light.hall")]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ("", [(30, "switch.turn_on", "switch.heater")]),
        ("      timeout: 10\n      continue_on_timeout: false\n", []),
        ("      timeout: 10\n", [(15, "switch.turn_on", "switch.heater")]),
    ],
)
def test_wait_template_waits_for_the_template(options: str, expected: list[tuple[int, str, str]]) -> None:
    wait = "    - wait_template: \"{{ states('sensor.hall_temp') | int < 16 }}\"\n" + options + _HEATER_ON
    events = [*_MOTION_AT_5, TimelineEvent(at_seconds=30, entity_id="sensor.hall_temp", to_state="15")]
    assert _calls(wait, events) == expected


def test_disabled_steps_triggers_and_conditions_are_skipped() -> None:
    actions = (
        "    - action: light.toggle\n      enabled: false\n      target:\n        entity_id: light.hall\n"
        "    - event: hall_heating_started\n" + _HEATER_ON
    )
    assert _calls(actions, _MOTION_AT_5) == [(5, "switch.turn_on", "switch.heater")]
    blocked = _motion_light('    - condition: template\n      enabled: false\n      value_template: "{{ false }}"')
    assert _lit(blocked, _motion_case("12:00:00"))
    off_trigger = blocked.replace('      to: "on"\n', '      to: "on"\n      enabled: false\n')
    assert not _lit(off_trigger, _motion_case("12:00:00"))


def _door_home() -> VirtualHome:
    ents = [
        EntityState(entity_id="binary_sensor.front_door", area="hallway", state="off"),
        EntityState(entity_id="binary_sensor.back_door", area="hallway", state="off"),
        EntityState(entity_id="binary_sensor.hall_motion", area="hallway", state="off"),
        EntityState(
            entity_id="sensor.hall_temp", area="hallway", state="20", attributes={"unit_of_measurement": "°C"}
        ),
        EntityState(entity_id="light.hall", area="hallway", state="off"),
    ]
    return VirtualHome(areas=["hallway"], entities={e.entity_id: e for e in ents})


def _purpose_calls(trigger: str, events: list[TimelineEvent], conditions: str = "") -> list[int]:
    yml = f"""
- id: purpose
  alias: Purpose
  triggers:
{trigger}
{conditions}  actions:
    - action: light.toggle
      target:
        entity_id: light.hall
"""
    assert validate_yaml(yml, _door_home()).ok
    case = TimelineCase(name="run", events=events, duration_seconds=120)
    return [c["at_seconds"] for c in simulate_automations(yml, _door_home(), [case]).case_results[0].service_calls]


def _ev(at: int, eid: str, state: str) -> TimelineEvent:
    return TimelineEvent(at_seconds=at, entity_id=f"binary_sensor.{eid}" if "." not in eid else eid, to_state=state)


_FRONT_OPENED = "    - trigger: door.opened\n      target:\n        entity_id: binary_sensor.front_door\n"


def test_purpose_trigger_ignores_a_change_out_of_unavailable() -> None:
    events = [
        _ev(5, "front_door", "unavailable"),
        _ev(10, "front_door", "on"),
        _ev(20, "front_door", "off"),
        _ev(30, "front_door", "on"),
    ]
    assert _purpose_calls(_FRONT_OPENED, events) == [30]


@pytest.mark.parametrize(("behavior", "expected"), [("each", [5, 10]), ("first", [5]), ("all", [10])])
def test_purpose_trigger_behavior_over_an_area(behavior: str, expected: list[int]) -> None:
    trigger = (
        "    - trigger: door.opened\n      target:\n        area_id: hallway\n"
        f"      options:\n        behavior: {behavior}\n"
    )
    assert _purpose_calls(trigger, [_ev(5, "front_door", "on"), _ev(10, "back_door", "on")]) == expected


def test_purpose_trigger_for_restarts_when_the_state_breaks() -> None:
    trigger = _FRONT_OPENED + '      options:\n        for: "00:00:10"\n'
    events = [_ev(5, "front_door", "on"), _ev(10, "front_door", "off"), _ev(20, "front_door", "on")]
    assert _purpose_calls(trigger, events) == [30]


@pytest.mark.parametrize(("hold", "expected"), [("00:00:20", [30]), ("00:00:30", [])])
def test_purpose_condition_for_needs_the_state_held_that_long(hold: str, expected: list[int]) -> None:
    trigger = "    - trigger: state\n      entity_id: binary_sensor.hall_motion\n      to: 'on'\n"
    conditions = (
        "  conditions:\n    - condition: door.is_open\n      target:\n        entity_id: binary_sensor.front_door\n"
        f'      options:\n        for: "{hold}"\n'
    )
    events = [_ev(5, "front_door", "on"), _ev(30, "hall_motion", "on")]
    assert _purpose_calls(trigger, events, conditions) == expected


def test_purpose_numeric_trigger_fires_on_crossing_only() -> None:
    trigger = (
        "    - trigger: temperature.crossed_threshold\n      target:\n        entity_id: sensor.hall_temp\n"
        "      options:\n        threshold:\n          type: above\n"
        "          value:\n            number: 25\n            unit_of_measurement: °C\n"
    )
    events = [_ev(5, "sensor.hall_temp", "26"), _ev(10, "sensor.hall_temp", "27"), _ev(15, "sensor.hall_temp", "24")]
    events.append(_ev(20, "sensor.hall_temp", "30"))
    assert _purpose_calls(trigger, events) == [5, 20]


def _auto(trigger: str, actions: str, extra: str = "") -> str:
    return f"""
- id: auto
  alias: Auto
{extra}  triggers:
{trigger}
  actions:
{actions}
"""


_MOTION_ON = "    - trigger: state\n      entity_id: binary_sensor.hall_motion\n      to: 'on'\n"
_TOGGLE = "    - action: light.toggle\n      target:\n        entity_id: light.hall\n"


@pytest.mark.parametrize(
    ("trigger", "needle"),
    [
        ("    - trigger: sun.is_above_horizon\n", "no such trigger"),
        ("    - trigger: sun.sunset\n      offset: '-00:30:00'\n", "under `options:`"),
        ("    - trigger: sun.sunset\n      options:\n        minutes: 30\n", "takes only"),
        ("    - trigger: door.opened\n", "needs a `target:`"),
        (
            "    - trigger: door.opened\n      target:\n        entity_id: binary_sensor.front_door\n"
            "      options:\n        behavior: every\n",
            "behavior",
        ),
        ("    - trigger: time\n      at: '07:00:00'\n      weekday: monday\n", "weekday"),
    ],
)
def test_validator_rejects_what_ha_2026_12_rejects(trigger: str, needle: str) -> None:
    res = validate_yaml(_auto(trigger, _TOGGLE), _door_home())
    assert not res.ok and any(needle in e for e in res.errors), res.errors


@pytest.mark.parametrize(
    ("condition", "needle"),
    [
        ("    - condition: sun.is_daytime\n", "no such condition"),
        (
            "    - condition: state\n      entity_id: light.hall\n      attribute: brightness\n"
            "      state: '255'\n      for: '00:01:00'\n",
            "`for:` with `attribute:`",
        ),
    ],
)
def test_validator_rejects_bad_2026_12_conditions(condition: str, needle: str) -> None:
    res = validate_yaml(_auto(_MOTION_ON, _TOGGLE, "  conditions:\n" + condition), _door_home())
    assert not res.ok and any(needle in e for e in res.errors), res.errors


def test_validator_accepts_sun_offset_and_target_exclude() -> None:
    trigger = "    - trigger: sun.sunset\n      options:\n        offset: '-00:30:00'\n"
    actions = (
        "    - action: light.turn_off\n      target:\n        area_id: hallway\n"
        "        exclude:\n          entity_id: light.hall\n"
    )
    assert validate_yaml(_auto(trigger, actions), _door_home()).ok
    exclude_only = "    - action: light.turn_off\n      target:\n        exclude:\n          entity_id: light.hall\n"
    res = validate_yaml(_auto(trigger, exclude_only), _door_home())
    assert any("requires a target" in e for e in res.errors), res.errors


def _run(yml: str, events: list[TimelineEvent], case: dict | None = None, home: VirtualHome | None = None):
    tl = TimelineCase(name="run", events=events, duration_seconds=7200, **(case or {}))
    return simulate_automations(yml, home or _door_home(), [tl]).case_results[0]


@pytest.mark.parametrize(("offset_type", "fires_at"), [("", 1800), ("        offset_type: before\n", 5400)])
def test_sun_sunset_offset_follows_2026_12(offset_type: str, fires_at: int) -> None:
    trigger = f"    - trigger: sun.sunset\n      options:\n        offset: '-00:30:00'\n{offset_type}"
    result = _run(_auto(trigger, _TOGGLE), [], {"initial_clock": "17:30:00", "sunset_clock": "18:30:00"})
    assert [c["at_seconds"] for c in result.service_calls] == [fires_at]


def test_solar_noon_is_midway_between_sunrise_and_sunset() -> None:
    result = _run(_auto("    - trigger: sun.solar_noon\n", _TOGGLE), [], {"initial_clock": "12:00:00"})
    assert [c["at_seconds"] for c in result.service_calls] == [30 * 60]  # 06:30 + 18:30 -> 12:30


@pytest.mark.parametrize(("clock", "fires"), [("18:29:00", True), ("18:30:00", False)])
def test_sun_is_up_condition(clock: str, fires: bool) -> None:
    yml = _auto(_MOTION_ON, _TOGGLE, "  conditions:\n    - condition: sun.is_up\n")
    result = _run(yml, [_ev(1, "hall_motion", "on")], {"initial_clock": clock})
    assert bool(result.service_calls) is fires


def test_area_target_expands_to_the_domain_and_honours_exclude() -> None:
    home = _door_home()
    home.entities["light.porch"] = EntityState(entity_id="light.porch", area="hallway", state="off")
    home.entities["light.den"] = EntityState(entity_id="light.den", area="den", state="off")
    actions = (
        "    - action: light.turn_on\n      target:\n        area_id: hallway\n"
        "        exclude:\n          entity_id: light.porch\n"
    )
    result = _run(_auto(_MOTION_ON, actions), [_ev(1, "hall_motion", "on")], home=home)
    assert [c["entity_ids"] for c in result.service_calls] == [["light.hall"]]


def test_restart_mode_keeps_the_run_when_a_later_trigger_fails_its_conditions() -> None:
    yml = _auto(
        _MOTION_ON + "    - trigger: state\n      entity_id: binary_sensor.front_door\n      to: 'on'\n",
        "    - delay: '00:00:30'\n" + _TOGGLE,
        "  mode: restart\n  conditions:\n    - condition: state\n      entity_id: binary_sensor.back_door\n"
        "      state: 'off'\n",
    )
    events = [_ev(1, "hall_motion", "on"), _ev(5, "back_door", "on"), _ev(10, "front_door", "on")]
    assert [c["at_seconds"] for c in _run(yml, events).service_calls] == [31]


@pytest.mark.parametrize(("max_runs", "expected"), [(2, [21, 41]), (3, [21, 41, 61])])
def test_queued_max_counts_the_running_run(max_runs: int, expected: list[int]) -> None:
    yml = _auto(_MOTION_ON, "    - delay: '00:00:20'\n" + _TOGGLE, f"  mode: queued\n  max: {max_runs}\n")
    events = [_ev(t, "hall_motion", s) for t, s in ((1, "on"), (2, "off"), (3, "on"), (4, "off"), (5, "on"))]
    assert [c["at_seconds"] for c in _run(yml, events).service_calls] == expected


def test_moisture_and_climate_temperature_unit() -> None:
    home = _door_home()
    home.entities["binary_sensor.sink_leak"] = EntityState(entity_id="binary_sensor.sink_leak", area="hallway")
    home.entities["climate.den"] = EntityState(
        entity_id="climate.den", state="heat", attributes={"current_temperature": 68, "temperature_unit": "°F"}
    )
    leak = "    - trigger: moisture.detected\n      target:\n        entity_id: binary_sensor.sink_leak\n"
    assert [
        c["at_seconds"] for c in _run(_auto(leak, _TOGGLE), [_ev(3, "sink_leak", "on")], home=home).service_calls
    ] == [3]
    warm = (
        "    - condition: temperature.is_value\n      target:\n        entity_id: climate.den\n"
        "      options:\n        threshold:\n          type: above\n"
        "          value:\n            number: 19\n            unit_of_measurement: °C\n"
    )
    result = _run(_auto(_MOTION_ON, _TOGGLE, "  conditions:\n" + warm), [_ev(1, "hall_motion", "on")], home=home)
    assert bool(result.service_calls)  # 68 °F is 20 °C


def test_unknown_service_stops_the_run_like_service_not_found() -> None:
    actions = "    - action: light.switch_on\n      target:\n        entity_id: light.hall\n" + _TOGGLE
    yml = _auto(_MOTION_ON, actions)
    res = validate_yaml(yml, _door_home())
    assert res.ok and any("light.switch_on` is not a Home Assistant service" in w for w in res.warnings)
    assert _run(yml, [_ev(1, "hall_motion", "on")]).service_calls == []


@pytest.mark.parametrize(
    ("at", "needle"),
    [
        ("input_datetime.wake", "unknown entity_id 'input_datetime.wake'"),
        ("light.hall", "holds no time"),
        ("{entity_id: sensor.hall_temp, delay: 5}", "takes `entity_id` and an optional `offset`"),
        ("{entity_id: sensor.hall_temp, offset: soon}", "is not a time period"),
    ],
)
def test_validator_checks_entity_times_like_ha_2026_12(at: str, needle: str) -> None:
    result = validate_yaml(_auto(f"    - trigger: time\n      at: {at}\n", _TOGGLE), _door_home())
    assert any(needle in e for e in result.errors), result.errors


@pytest.mark.parametrize("at", ["sensor.hall_temp", "{entity_id: sensor.hall_temp, offset: '-00:05:00'}"])
def test_time_trigger_on_an_entity_holding_no_time_never_fires(at: str) -> None:
    yml = _auto(f"    - trigger: time\n      at: [{at}, '12:30:00']\n", _TOGGLE)
    assert validate_yaml(yml, _door_home()).ok
    assert [c["at_seconds"] for c in _run(yml, [], {"initial_clock": "12:00:00"}).service_calls] == [1800]


def test_time_condition_on_an_entity_holding_no_time_fails() -> None:
    yml = _auto(_MOTION_ON, _TOGGLE, "  conditions:\n    - condition: time\n      after: sensor.hall_temp\n")
    assert validate_yaml(yml, _door_home()).ok
    assert _run(yml, [_ev(1, "hall_motion", "on")]).service_calls == []


def test_time_entities_holding_a_time_are_refused_not_guessed() -> None:
    home = _door_home()
    home.entities["input_datetime.wake"] = EntityState(entity_id="input_datetime.wake", state="07:00:00")
    with pytest.raises(NotImplementedError, match="holds a time"):
        _run(_auto("    - trigger: time\n      at: input_datetime.wake\n", _TOGGLE), [], home=home)


@pytest.mark.parametrize(
    ("after", "before", "clock", "fires"),
    [
        ("08:00:00", "08:00:00", "12:00:00", True),
        ("22:00:00", "06:00:00", "23:00:00", True),
        ("22:00:00", "06:00:00", "12:00:00", False),
        ("08:00:00", "18:00:00", "12:00:00", True),
        ("08:00:00", "18:00:00", "19:00:00", False),
    ],
)
def test_time_condition_window_matches_ha(after: str, before: str, clock: str, fires: bool) -> None:
    cond = f"  conditions:\n    - condition: time\n      after: '{after}'\n      before: '{before}'\n"
    result = _run(_auto(_MOTION_ON, _TOGGLE, cond), [_ev(1, "hall_motion", "on")], {"initial_clock": clock})
    assert bool(result.service_calls) is fires


def _wait_then(wait: str, test: str) -> str:
    return _auto(
        _MOTION_ON,
        f'{wait}    - condition: template\n      value_template: "{test}"\n{_TOGGLE}',
    )


_WAIT_DOOR = (
    "    - wait_for_trigger:\n        - trigger: state\n          entity_id: binary_sensor.front_door\n"
    "          to: 'on'\n      timeout: '00:10:00'\n"
)


@pytest.mark.parametrize(
    ("events", "test", "fires"),
    [
        ([_ev(5, "hall_motion", "on"), _ev(105, "front_door", "on")], "{{ wait.completed }}", True),
        ([_ev(5, "hall_motion", "on"), _ev(105, "front_door", "on")], "{{ 490 < wait.remaining <= 500 }}", True),
        ([_ev(5, "hall_motion", "on"), _ev(105, "front_door", "on")], "{{ wait.trigger is not none }}", True),
        ([_ev(5, "hall_motion", "on")], "{{ wait.remaining == 0 and not wait.completed }}", True),
        ([_ev(5, "hall_motion", "on")], "{{ wait.trigger is none }}", True),
    ],
)
def test_wait_for_trigger_leaves_ha_wait_variables(events: list, test: str, fires: bool) -> None:
    assert bool(_run(_wait_then(_WAIT_DOOR, test), events).service_calls) is fires


def test_wait_template_reports_time_left_when_it_comes_true() -> None:
    wait = "    - wait_template: \"{{ is_state('binary_sensor.front_door', 'on') }}\"\n      timeout: '00:10:00'\n"
    events = [_ev(5, "hall_motion", "on"), _ev(105, "front_door", "on")]
    assert _run(_wait_then(wait, "{{ wait.completed and 490 < wait.remaining <= 500 }}"), events).service_calls


@pytest.mark.parametrize(("continue_on_timeout", "fires"), [("true", True), ("false", False)])
def test_wait_for_trigger_with_zero_timeout_times_out_at_once(continue_on_timeout: str, fires: bool) -> None:
    wait = _WAIT_DOOR.replace("'00:10:00'", "0") + f"      continue_on_timeout: {continue_on_timeout}\n"
    result = _run(_wait_then(wait, "{{ wait.remaining == 0 }}"), [_ev(5, "hall_motion", "on")])
    assert [c["at_seconds"] for c in result.service_calls] == ([5] if fires else [])
