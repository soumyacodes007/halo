"""HA Jinja dialect, `ha_render_template` and template-sensor grading checked against Home Assistant's semantics."""

from __future__ import annotations

import json

import pytest
from jinja2.exceptions import SecurityError

from homeguard_ha.ha_templates import find_state_template, render_ha_template, template_output_matches
from homeguard_ha.ha_tools import HomeGuardSession, ha_render_template
from homeguard_ha.models import EntityState, TaskSpec, TemplateCase, VirtualHome
from homeguard_ha.reward import grade_episode


def _home() -> VirtualHome:
    ents = [
        EntityState(entity_id="light.sofa", area="Living Room", state="on"),
        EntityState(entity_id="light.desk", area="office", state="off"),
        EntityState(entity_id="light.porch", area="", state="on", friendly_name="Front Porch"),
        EntityState(
            entity_id="sensor.lr_temp", area="Living Room", state="21.5", attributes={"device_class": "temperature"}
        ),
        EntityState(
            entity_id="sensor.office_temp",
            area="office",
            state="unavailable",
            attributes={"device_class": "temperature"},
        ),
        EntityState(
            entity_id="binary_sensor.lr_window", area="Living Room", state="on", attributes={"device_class": "window"}
        ),
        EntityState(
            entity_id="binary_sensor.office_window", area="office", state="off", attributes={"device_class": "window"}
        ),
        EntityState(entity_id="group.downstairs", state="on", attributes={"entity_id": ["light.sofa", "light.desk"]}),
    ]
    return VirtualHome(areas=["Living Room", "office"], entities={e.entity_id: e for e in ents})


def _render(tmpl: str) -> str:
    return render_ha_template(tmpl, _home(), clock_sec=12 * 3600)


@pytest.mark.parametrize(
    ("tmpl", "expected"),
    [
        ("{{ states.light | selectattr('state', 'eq', 'on') | list | count }}", "2"),
        ("{{ states.sensor.lr_temp.state }}", "21.5"),
        ("{{ states.sensor.missing is none }}", "True"),
        ("{{ states('sensor.missing') }}", "unknown"),
        ("{{ states.light.porch.name }} / {{ states.light.sofa.name }}", "Front Porch / sofa"),
        ("{{ expand('group.downstairs') | map(attribute='entity_id') | join(',') }}", "light.desk,light.sofa"),
        ("{{ area_entities('living_room') == area_entities('Living Room') }}", "True"),
        ("{{ area_entities('Living Room') | select('match', 'light') | list }}", "['light.sofa']"),
        ("{{ area_name('sensor.lr_temp') }} {{ area_id('sensor.lr_temp') }}", "Living Room living_room"),
        (
            "{{ states.sensor | selectattr('entity_id', 'has_value') | map(attribute='entity_id') | list }}",
            "['sensor.lr_temp']",
        ),
        ("{{ states.sensor | map(attribute='state') | select('is_number') | map('float') | average }}", "21.5"),
        ("{{ states('sensor.office_temp') | float(0) }}", "0"),
        ("{{ 21.46 | round(1) }} {{ 2.5 | round }}", "21.5 2"),
        ("{{ iif(is_state('light.sofa', 'on'), 'yes', 'no') }}", "yes"),
        (
            "{{ states.binary_sensor | selectattr('attributes.device_class', 'eq', 'window') | selectattr('state', 'eq', 'on') | list | count }}",
            "1",
        ),
    ],
)
def test_ha_template_dialect_matches_home_assistant(tmpl: str, expected: str) -> None:
    assert _render(tmpl) == expected


def test_float_without_default_raises_on_unavailable_like_home_assistant() -> None:
    with pytest.raises(ValueError, match="float got invalid input 'unavailable'"):
        _render("{{ states('sensor.office_temp') | float }}")


def test_automation_simulator_keeps_float_lenient() -> None:
    out = render_ha_template("{{ states('sensor.office_temp') | float }}", _home(), clock_sec=0, strict_numbers=False)
    assert out == "0.0"


def test_template_sandbox_blocks_python_internals() -> None:
    with pytest.raises(SecurityError):
        _render("{{ ''.__class__.__mro__[1].__subclasses__() }}")


def test_render_tool_reports_template_errors() -> None:
    task = TaskSpec(task_id="t", workflow="author_yaml", user_prompt="x", home=_home())
    session = HomeGuardSession.from_task(task)
    assert json.loads(ha_render_template(session, "{{ states.light | list | count }}")) == {"ok": True, "result": "3"}
    err = json.loads(ha_render_template(session, "{{ states('sensor.office_temp') | float }}"))
    assert err["ok"] is False and "no default" in err["error"]


def test_find_state_template_reads_template_config_and_flags_legacy() -> None:
    modern = 'template:\n  - sensor:\n      - name: Open windows\n        state: "{{ 1 + 1 }}"\n'
    legacy = 'sensor:\n  - platform: template\n    sensors:\n      w:\n        value_template: "{{ 2 }}"\n'
    assert find_state_template(modern) == ("{{ 1 + 1 }}", [])
    tmpl, issues = find_state_template(legacy)
    assert tmpl == "{{ 2 }}" and issues
    unquoted = "template:\n  - sensor:\n      - name: W\n        state: {{ 1 + 1 }}\n"
    tmpl, _ = find_state_template(unquoted)
    assert not template_output_matches(render_ha_template(tmpl, _home(), clock_sec=0), "2")


@pytest.mark.parametrize(
    ("output", "expected", "ok"),
    [
        ("True", "on", True),
        ("off", "on", False),
        ("0", "off", True),
        ("21.33", "21.3", True),
        ("21.4", "21.3", False),
        ("3", "3", True),
        ("unavailable", "3", False),
        ("Kitchen", "kitchen", True),
    ],
)
def test_template_output_matches(output: str, expected: str, ok: bool) -> None:
    assert template_output_matches(output, expected) is ok


def test_grade_template_task_scores_each_hidden_case() -> None:
    cases = [
        TemplateCase(name="one_reading", expected="21.5"),
        TemplateCase(name="both", states={"sensor.office_temp": "19.5"}, expected="20.5"),
    ]
    task = TaskSpec(task_id="t", workflow="author_yaml", user_prompt="x", home=_home(), template_cases=cases)

    def grade(tmpl: str) -> float:
        yaml_text = f"template:\n  - sensor:\n      - name: Avg\n        state: >\n          {tmpl}\n"
        return grade_episode(task.home, yaml_text, None, [], task).objective

    good = "{{ states.sensor | selectattr('attributes.device_class', 'eq', 'temperature') | map(attribute='state') | select('is_number') | map('float') | average | round(1) }}"
    naive = "{{ ((states('sensor.lr_temp') | float(0) + states('sensor.office_temp') | float(0)) / 2) | round(1) }}"
    assert grade(good) == 1.0
    assert grade(naive) == 0.5
    assert grade_episode(task.home, "", None, [], task).objective == 0.0
