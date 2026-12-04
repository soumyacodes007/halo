"""Strict 2026.7 Home Assistant automation YAML validator and best-practice linter."""

from __future__ import annotations

import re
from typing import Any

import jinja2
import jinja2.meta
import jinja2.nodes
import yaml

from .models import ValidationResult, VirtualHome

_VALID_MODES = frozenset({"single", "restart", "queued", "parallel"})
_TARGET_FIELDS = ("entity_id", "device_id", "area_id", "floor_id", "label_id")
_ACTION_BRANCH_KEYS = ("then", "else", "default", "sequence")
_DEPRECATED_TRIGGER_BEHAVIOR = {"any": "each", "last": "all"}
_REMOVED_2026_7_TRIGGERS = {
    "battery.low": "battery.became_low",
    "battery.not_low": "battery.no_longer_low",
    "lawn_mower.docked": "lawn_mower.returned_to_dock",
    "schedule.turned_off": "schedule.block_ended",
    "schedule.turned_on": "schedule.block_started",
    "timer.time_remaining": "timer.remaining_time_reached",
    "update.update_became_available": "update.became_available",
    "vacuum.docked": "vacuum.returned_to_dock",
}
_REMOVED_2026_7_CONDITIONS = {
    "climate.target_humidity": "climate.is_target_humidity",
    "climate.target_temperature": "climate.is_target_temperature",
}
_UNSAFE_UNDEFINED_NODES = (
    jinja2.nodes.BinExpr,
    jinja2.nodes.UnaryExpr,
    jinja2.nodes.Getattr,
    jinja2.nodes.Getitem,
    jinja2.nodes.Compare,
    jinja2.nodes.Call,
    jinja2.nodes.Filter,
)
_CONTROL_FLOW_KEYS = frozenset(
    {
        "if",
        "then",
        "else",
        "choose",
        "default",
        "sequence",
        "repeat",
        "parallel",
        "delay",
        "wait_for_trigger",
        "wait_template",
        "variables",
        "stop",
    }
)

_RE_JINJA_MARKERS = re.compile(r"\{\{|\{%")
_RE_JINJA_ENTITY_FN = re.compile(
    r"(?:is_state|states|state_attr|is_state_attr)\(\s*['\"]([a-z0-9_]+\.[a-z0-9_]+)['\"]"
)
_RE_DIRECT_STATE = re.compile(r"\bstates\.[a-z0-9_]+\.[a-z0-9_]+\.state\b")
_RE_FILTER_WITH_DEFAULT = re.compile(r"\|\s*(?:float|int)\s*\([^)]*\)")
_RE_UNSAFE_FILTER = re.compile(r"\|\s*(?:float|int)\b(?!\s*\()")
_RE_UNSAFE_CALL = re.compile(r"\b(?:float|int)\(\s*[^,)]+\s*\)")
_RE_NUMERIC_CMP = re.compile(r"(?:\|\s*(?:float|int)\s*(?:\([^)]*\))?|(?:float|int)\([^)]*\))\s*[<>]=?")
_RE_IS_STATE = re.compile(r"\bis_state\s*\(")
_RE_NOW_TIME = re.compile(r"\bnow\(\)\s*\.\s*(?:hour|minute)\b")
_RE_SUN = re.compile(r"(?:is_state|state_attr|states)\s*\(\s*['\"]sun\.sun['\"]")
_RE_DURATION_MATH = re.compile(
    r"\bnow\(\)\s*-\s*(?:\w+\.)+last_(?:changed|updated)\b"
    r"|\bas_timestamp\(\s*now\(\)\s*\)\s*-\s*(?:as_timestamp\([^)]*\.last_(?:changed|updated)|(?:\w+\.)+last_(?:changed|updated)\b)"
)
_RE_MOTION = re.compile(r"binary_sensor\.\w*motion", re.IGNORECASE)
_RE_PURPOSE_TRIGGER = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")

_JINJA_ENV = jinja2.Environment()


class _InputTag(str):
    """Sentinel string representing a Home Assistant Blueprint !input tag."""


class _StrictHALoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys and preserves !input values."""


def _construct_mapping_no_duplicates(
    loader: _StrictHALoader, node: yaml.nodes.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


def _construct_input(loader: _StrictHALoader, node: yaml.Node) -> _InputTag:
    if isinstance(node, yaml.ScalarNode):
        return _InputTag(str(loader.construct_scalar(node)))
    return _InputTag(str(node.value))


_StrictHALoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping_no_duplicates)
_StrictHALoader.add_constructor("!input", _construct_input)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [value] if value is not None else []


def parse_yaml_automations(yaml_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse YAML automation text (dict or list of dicts) with duplicate-key rejection."""
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        return [], ["YAML content is empty."]
    try:
        parsed = yaml.load(yaml_text, Loader=_StrictHALoader)
    except yaml.YAMLError as exc:
        return [], [f"YAML parse error: {exc}"]

    if isinstance(parsed, dict):
        if "automation" in parsed and isinstance(parsed["automation"], (list, dict)):
            parsed = parsed["automation"]
        else:
            parsed = [parsed]
    elif not isinstance(parsed, list):
        return [], [f"Expected an automation mapping or list of mappings, got {type(parsed).__name__}."]

    if not parsed:
        return [], ["Automation list is empty."]

    automations: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            errors.append(f"Automation #{idx}: expected mapping, got {type(item).__name__}.")
        else:
            automations.append(item)
    return automations, errors


def _emit_bp(
    warnings: list[str],
    errors: list[str],
    style_issues: list[str],
    msg: str,
    strict_best_practices: bool,
) -> None:
    style_issues.append(msg)
    if strict_best_practices:
        errors.append(msg)
    else:
        warnings.append(msg)


def _check_jinja_expression(expr: str, path: str, errors: list[str]) -> None:
    if not isinstance(expr, str) or not _RE_JINJA_MARKERS.search(expr):
        return
    try:
        _JINJA_ENV.parse(expr)
    except jinja2.TemplateSyntaxError as exc:
        errors.append(f"{path}: invalid Jinja2 template syntax ({exc}).")
        return
    if _RE_DIRECT_STATE.search(expr):
        errors.append(f"{path}: unsafe direct state access `states.domain.entity.state` — use `states('entity_id')`.")
    expr_no_safe_filters = _RE_FILTER_WITH_DEFAULT.sub("", expr)
    if _RE_UNSAFE_FILTER.search(expr_no_safe_filters) or _RE_UNSAFE_CALL.search(expr_no_safe_filters):
        errors.append(f"{path}: unsafe numeric cast `float`/`int` without explicit default (e.g., `| float(0)`).")


def _has_unsafe_undefined_use(ast_node: jinja2.nodes.Node, target_names: set[str]) -> bool:
    """Return True if any forward-referenced variable is used in an op that raises UndefinedError."""
    for node in ast_node.find_all(_UNSAFE_UNDEFINED_NODES):
        for name_node in node.find_all(jinja2.nodes.Name):
            if name_node.name in target_names:
                return True
    return False


def _check_variables_order(
    variables: Any,
    block_name: str,
    path_prefix: str,
    errors: list[str],
    warnings: list[str],
    style_issues: list[str],
    strict_bp: bool,
) -> None:
    if not isinstance(variables, dict):
        return
    keys = list(variables.keys())
    for idx, key in enumerate(keys):
        val = variables[key]
        if isinstance(val, str) and _RE_JINJA_MARKERS.search(val):
            _check_jinja_expression(val, f"{path_prefix}.{block_name}.{key}", errors)
            try:
                ast_node = _JINJA_ENV.parse(val)
                referenced = jinja2.meta.find_undeclared_variables(ast_node)
            except jinja2.TemplateSyntaxError:
                continue
            later = set(keys[idx + 1 :])
            forward_refs = sorted(referenced & later)
            if forward_refs:
                msg = (
                    f"{path_prefix}.{block_name}.{key}: forward reference to later key(s) {forward_refs} "
                    "(HA evaluates variables sequentially)."
                )
                if _has_unsafe_undefined_use(ast_node, set(forward_refs)):
                    errors.append(msg)
                else:
                    _emit_bp(warnings, errors, style_issues, msg, strict_bp)


def _collect_entity_refs_from_str(text: str, referenced: set[str]) -> None:
    for match in _RE_JINJA_ENTITY_FN.finditer(text):
        referenced.add(match.group(1))


def _validate_target(
    target: Any,
    path: str,
    errors: list[str],
    warnings: list[str],
    style_issues: list[str],
    strict_bp: bool,
    referenced: set[str],
) -> None:
    if not isinstance(target, dict):
        return
    for field in _TARGET_FIELDS:
        val = target.get(field)
        for item in _as_list(val):
            if isinstance(item, _InputTag) or not isinstance(item, str):
                continue
            if _RE_JINJA_MARKERS.search(item):
                _emit_bp(
                    warnings,
                    errors,
                    style_issues,
                    f"{path}.target.{field}: template detected in target field — use a hardcoded entity/target or `choose`.",
                    strict_bp,
                )
                _check_jinja_expression(item, f"{path}.target.{field}", errors)
            elif field == "entity_id" and "." in item:
                referenced.add(item)


def _check_template_antipattern(
    vt: str,
    path: str,
    role: str,
    warnings: list[str],
    errors: list[str],
    style_issues: list[str],
    strict_bp: bool,
) -> None:
    """Flag Jinja templates that duplicate native trigger/condition fields (check sun.sun before is_state)."""
    if _RE_DURATION_MATH.search(vt):
        _emit_bp(
            warnings,
            errors,
            style_issues,
            f"{path}: use native `for:` on a `state` {role} instead of template duration math.",
            strict_bp,
        )
    elif _RE_NUMERIC_CMP.search(vt):
        _emit_bp(
            warnings,
            errors,
            style_issues,
            f"{path}: use native `numeric_state` {role} instead of template float/int comparison.",
            strict_bp,
        )
    elif _RE_SUN.search(vt):
        _emit_bp(
            warnings,
            errors,
            style_issues,
            f"{path}: use native `sun` {role} instead of templating `sun.sun`.",
            strict_bp,
        )
    elif _RE_IS_STATE.search(vt):
        _emit_bp(
            warnings, errors, style_issues, f"{path}: use native `state` {role} instead of `is_state()`.", strict_bp
        )
    elif _RE_NOW_TIME.search(vt):
        _emit_bp(
            warnings,
            errors,
            style_issues,
            f"{path}: use native `time` {role} instead of `now().hour/minute`.",
            strict_bp,
        )


def _validate_trigger_list(
    triggers: Any,
    path_prefix: str,
    *,
    strict_2026: bool,
    strict_bp: bool,
    errors: list[str],
    warnings: list[str],
    style_issues: list[str],
    referenced: set[str],
) -> None:
    for idx, trig in enumerate(_as_list(triggers)):
        tpath = f"{path_prefix}.triggers[{idx}]"
        if not isinstance(trig, dict):
            errors.append(f"{tpath}: expected trigger mapping, got {type(trig).__name__}.")
            continue

        if "platform" in trig:
            msg = f"{tpath}: deprecated trigger key `platform:` — use canonical 2026 `trigger:`."
            style_issues.append(msg)
            if strict_2026:
                errors.append(msg)
            else:
                warnings.append(msg)

        kind = trig.get("trigger", trig.get("platform"))
        if not isinstance(kind, str) or not kind:
            errors.append(f"{tpath}: missing trigger type (`trigger:`).")
            continue

        if kind in _REMOVED_2026_7_TRIGGERS:
            errors.append(f"{tpath}: removed 2026.7 trigger `{kind}` — use `{_REMOVED_2026_7_TRIGGERS[kind]}`.")

        options = trig.get("options")
        if isinstance(options, dict):
            behavior = options.get("behavior")
            if isinstance(behavior, str) and behavior in _DEPRECATED_TRIGGER_BEHAVIOR:
                msg = (
                    f"{tpath}: HA 2026.7 renamed trigger `options.behavior: {behavior}` to "
                    f"`{_DEPRECATED_TRIGGER_BEHAVIOR[behavior]}` (valid: each, first, all; breaks in 2027.1)."
                )
                style_issues.append(msg)
                if strict_2026:
                    errors.append(msg)
                else:
                    warnings.append(msg)

        if kind == "device" or "device_id" in trig:
            _emit_bp(
                warnings,
                errors,
                style_issues,
                f"{tpath}: `device` trigger (`device_id`) breaks on re-add — use entity-based or purpose-specific triggers.",
                strict_bp,
            )

        for eid in _as_list(trig.get("entity_id")):
            if isinstance(eid, str) and not isinstance(eid, _InputTag) and "." in eid:
                referenced.add(eid)

        if "target" in trig:
            _validate_target(trig["target"], tpath, errors, warnings, style_issues, strict_bp, referenced)

        if "value_template" in trig and isinstance(trig["value_template"], str):
            vt = trig["value_template"]
            _check_jinja_expression(vt, f"{tpath}.value_template", errors)
            _collect_entity_refs_from_str(vt, referenced)
            if kind == "template":
                _check_template_antipattern(vt, tpath, "trigger", warnings, errors, style_issues, strict_bp)
            elif kind == "numeric_state" and _RE_DURATION_MATH.search(vt):
                _emit_bp(
                    warnings,
                    errors,
                    style_issues,
                    f"{tpath}: use native `for:` on a `state` trigger instead of duration math.",
                    strict_bp,
                )

        if (
            kind == "state"
            and "to" not in trig
            and "from" not in trig
            and "not_to" not in trig
            and "not_from" not in trig
            and "attribute" not in trig
        ):
            warnings.append(
                f"{tpath}: `state` trigger has no `to`/`from` constraint (fires on every attribute update)."
            )

        if kind == "numeric_state" and "above" not in trig and "below" not in trig:
            errors.append(f"{tpath}: `numeric_state` trigger requires `above` and/or `below`.")

        if kind == "time" and "at" not in trig:
            errors.append(f"{tpath}: `time` trigger requires `at`.")

        if kind not in {
            "state",
            "numeric_state",
            "time",
            "time_pattern",
            "sun",
            "zone",
            "event",
            "template",
            "device",
            "homeassistant",
            "webhook",
        } and not _RE_PURPOSE_TRIGGER.match(kind):
            errors.append(f"{tpath}: unknown trigger type {kind!r}.")


def _validate_condition_list(
    conditions: Any,
    path_prefix: str,
    *,
    strict_bp: bool,
    errors: list[str],
    warnings: list[str],
    style_issues: list[str],
    referenced: set[str],
) -> None:
    for idx, cond in enumerate(_as_list(conditions)):
        cpath = f"{path_prefix}[{idx}]"
        if isinstance(cond, str):
            if _RE_JINJA_MARKERS.search(cond):
                _check_jinja_expression(cond, cpath, errors)
                _collect_entity_refs_from_str(cond, referenced)
                _emit_bp(
                    warnings,
                    errors,
                    style_issues,
                    f"{cpath}: shorthand template condition — prefer native condition if expressible.",
                    strict_bp,
                )
            else:
                errors.append(f"{cpath}: string condition must be a Jinja template, got {cond!r}.")
            continue
        if not isinstance(cond, dict):
            errors.append(f"{cpath}: expected condition mapping, got {type(cond).__name__}.")
            continue

        kind = cond.get("condition")
        if not isinstance(kind, str) or not kind:
            errors.append(f"{cpath}: missing `condition:` key.")
            continue

        if kind in _REMOVED_2026_7_CONDITIONS:
            errors.append(f"{cpath}: removed 2026.7 condition `{kind}` — use `{_REMOVED_2026_7_CONDITIONS[kind]}`.")

        for eid in _as_list(cond.get("entity_id")):
            if isinstance(eid, str) and not isinstance(eid, _InputTag) and "." in eid:
                referenced.add(eid)

        if "target" in cond:
            _validate_target(cond["target"], cpath, errors, warnings, style_issues, strict_bp, referenced)

        vt = cond.get("value_template")
        if isinstance(vt, str):
            _check_jinja_expression(vt, f"{cpath}.value_template", errors)
            _collect_entity_refs_from_str(vt, referenced)
            if kind == "template":
                _check_template_antipattern(vt, cpath, "condition", warnings, errors, style_issues, strict_bp)

        if kind in {"and", "or", "not"}:
            _validate_condition_list(
                cond.get("conditions", []),
                f"{cpath}.conditions",
                strict_bp=strict_bp,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )


def _validate_action_tree(
    actions: Any,
    path_prefix: str,
    *,
    strict_2026: bool,
    strict_bp: bool,
    errors: list[str],
    warnings: list[str],
    style_issues: list[str],
    referenced: set[str],
) -> None:
    for idx, act in enumerate(_as_list(actions)):
        apath = f"{path_prefix}[{idx}]"
        if not isinstance(act, dict):
            errors.append(f"{apath}: expected action mapping, got {type(act).__name__}.")
            continue

        if "service" in act or "service_template" in act:
            msg = f"{apath}: deprecated `service:`/`service_template:` key — use canonical 2026 `action:`."
            style_issues.append(msg)
            if strict_2026:
                errors.append(msg)
            else:
                warnings.append(msg)

        svc_name = act.get("action", act.get("service"))
        if isinstance(svc_name, str) and _RE_JINJA_MARKERS.search(svc_name):
            _check_jinja_expression(svc_name, f"{apath}.action", errors)
            _emit_bp(
                warnings,
                errors,
                style_issues,
                f"{apath}: templated `action:` — prefer `choose:` with hardcoded action names.",
                strict_bp,
            )

        if "target" in act:
            _validate_target(act["target"], apath, errors, warnings, style_issues, strict_bp, referenced)
        for eid in _as_list(act.get("entity_id")):
            if isinstance(eid, str) and not isinstance(eid, _InputTag) and "." in eid:
                referenced.add(eid)

        if isinstance(act.get("data"), dict):
            for dk, dv in act["data"].items():
                if dk == "entity_id":
                    for eid in _as_list(dv):
                        if isinstance(eid, str) and not isinstance(eid, _InputTag) and "." in eid:
                            referenced.add(eid)
                elif isinstance(dv, str) and _RE_JINJA_MARKERS.search(dv):
                    _check_jinja_expression(dv, f"{apath}.data.{dk}", errors)
                    _collect_entity_refs_from_str(dv, referenced)

        cond_kind = act.get("condition")
        if isinstance(cond_kind, str) and "action" not in act and "service" not in act:
            _validate_condition_list(
                [act],
                apath,
                strict_bp=strict_bp,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )

        if "wait_template" in act and isinstance(act["wait_template"], str):
            _check_jinja_expression(act["wait_template"], f"{apath}.wait_template", errors)
            _collect_entity_refs_from_str(act["wait_template"], referenced)
            _emit_bp(
                warnings,
                errors,
                style_issues,
                f"{apath}: prefer `wait_for_trigger` over `wait_template` when waiting for state change.",
                strict_bp,
            )

        if "wait_for_trigger" in act:
            _validate_trigger_list(
                act["wait_for_trigger"],
                f"{apath}.wait_for_trigger",
                strict_2026=strict_2026,
                strict_bp=strict_bp,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )

        if "variables" in act:
            _check_variables_order(act["variables"], "variables", apath, errors, warnings, style_issues, strict_bp)

        if "if" in act:
            _validate_condition_list(
                act["if"],
                f"{apath}.if",
                strict_bp=strict_bp,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )
        for key in _ACTION_BRANCH_KEYS:
            if key in act:
                _validate_action_tree(
                    act[key],
                    f"{apath}.{key}",
                    strict_2026=strict_2026,
                    strict_bp=strict_bp,
                    errors=errors,
                    warnings=warnings,
                    style_issues=style_issues,
                    referenced=referenced,
                )
        if "choose" in act:
            for cidx, opt in enumerate(_as_list(act["choose"])):
                if isinstance(opt, dict):
                    _validate_condition_list(
                        opt.get("conditions", []),
                        f"{apath}.choose[{cidx}].conditions",
                        strict_bp=strict_bp,
                        errors=errors,
                        warnings=warnings,
                        style_issues=style_issues,
                        referenced=referenced,
                    )
                    _validate_action_tree(
                        opt.get("sequence", []),
                        f"{apath}.choose[{cidx}].sequence",
                        strict_2026=strict_2026,
                        strict_bp=strict_bp,
                        errors=errors,
                        warnings=warnings,
                        style_issues=style_issues,
                        referenced=referenced,
                    )
        if isinstance(act.get("repeat"), dict):
            rep = act["repeat"]
            if "while" in rep:
                _validate_condition_list(
                    rep["while"],
                    f"{apath}.repeat.while",
                    strict_bp=strict_bp,
                    errors=errors,
                    warnings=warnings,
                    style_issues=style_issues,
                    referenced=referenced,
                )
            if "until" in rep:
                _validate_condition_list(
                    rep["until"],
                    f"{apath}.repeat.until",
                    strict_bp=strict_bp,
                    errors=errors,
                    warnings=warnings,
                    style_issues=style_issues,
                    referenced=referenced,
                )
            if "sequence" in rep:
                _validate_action_tree(
                    rep["sequence"],
                    f"{apath}.repeat.sequence",
                    strict_2026=strict_2026,
                    strict_bp=strict_bp,
                    errors=errors,
                    warnings=warnings,
                    style_issues=style_issues,
                    referenced=referenced,
                )
        if "parallel" in act:
            _validate_action_tree(
                act["parallel"],
                f"{apath}.parallel",
                strict_2026=strict_2026,
                strict_bp=strict_bp,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )

        if svc_name is None and not any(k in act for k in _CONTROL_FLOW_KEYS) and not isinstance(cond_kind, str):
            errors.append(f"{apath}: action step has neither `action:` nor recognized control flow key.")


def _has_delay_or_wait(actions: Any) -> bool:
    for act in _as_list(actions):
        if not isinstance(act, dict):
            continue
        if any(k in act for k in ("delay", "wait_for_trigger", "wait_template")):
            return True
        for key in _ACTION_BRANCH_KEYS:
            if key in act and _has_delay_or_wait(act[key]):
                return True
        if "choose" in act:
            for opt in _as_list(act["choose"]):
                if isinstance(opt, dict) and _has_delay_or_wait(opt.get("sequence", [])):
                    return True
        if isinstance(act.get("repeat"), dict) and _has_delay_or_wait(act["repeat"].get("sequence", [])):
            return True
        if "parallel" in act and _has_delay_or_wait(act["parallel"]):
            return True
    return False


def validate_yaml(
    yaml_text: str,
    home: VirtualHome | dict[str, Any] | None = None,
    *,
    strict_2026: bool = True,
    strict_best_practices: bool = False,
) -> ValidationResult:
    """Validate Home Assistant automation YAML against 2026.7 schema, entity IDs, and Jinja safety."""
    automations, errors = parse_yaml_automations(yaml_text)
    warnings: list[str] = []
    style_issues: list[str] = []
    if errors:
        return ValidationResult(
            ok=False, errors=errors, warnings=warnings, style_issues=style_issues, parsed_automations=[]
        )

    known_entities: set[str] | None = None
    if home is not None:
        vh = home if isinstance(home, VirtualHome) else VirtualHome.model_validate(home)
        known_entities = set(vh.entities.keys()) | {"sun.sun"}
        for existing in vh.existing_automations:
            eid = existing.get("id") or existing.get("alias")
            if isinstance(eid, str) and eid:
                known_entities.add(f"automation.{eid.lower().replace(' ', '_')}")

    for idx, auto in enumerate(automations):
        aprefix = f"automation[{idx}]"
        if "use_blueprint" in auto:
            continue

        for plural, singular in (("triggers", "trigger"), ("conditions", "condition"), ("actions", "action")):
            if plural in auto and singular in auto:
                errors.append(f"{aprefix}: cannot mix both `{singular}` and `{plural}` keys.")
            elif singular in auto:
                msg = f"{aprefix}: deprecated top-level key `{singular}:` — use canonical 2026 `{plural}:`."
                style_issues.append(msg)
                if strict_2026:
                    errors.append(msg)
                else:
                    warnings.append(msg)

        triggers = auto.get("triggers", auto.get("trigger"))
        actions = auto.get("actions", auto.get("action"))
        conditions = auto.get("conditions", auto.get("condition"))
        if not triggers:
            errors.append(f"{aprefix}: missing required `triggers:`.")
        if not actions:
            errors.append(f"{aprefix}: missing required `actions:`.")

        mode = auto.get("mode", "single")
        if mode not in _VALID_MODES:
            errors.append(f"{aprefix}: invalid `mode: {mode!r}` (expected one of {sorted(_VALID_MODES)}).")
        if mode in {"queued", "parallel"} and "max" in auto:
            max_val = auto["max"]
            if not isinstance(max_val, int) or isinstance(max_val, bool) or max_val < 1:
                errors.append(f"{aprefix}: `max` for mode={mode!r} must be a positive integer, got {max_val!r}.")

        _check_variables_order(
            auto.get("variables"), "variables", aprefix, errors, warnings, style_issues, strict_best_practices
        )
        _check_variables_order(
            auto.get("trigger_variables"),
            "trigger_variables",
            aprefix,
            errors,
            warnings,
            style_issues,
            strict_best_practices,
        )

        referenced: set[str] = set()
        if triggers is not None:
            _validate_trigger_list(
                triggers,
                aprefix,
                strict_2026=strict_2026,
                strict_bp=strict_best_practices,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )
        if conditions is not None:
            _validate_condition_list(
                conditions,
                f"{aprefix}.conditions",
                strict_bp=strict_best_practices,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )
        if actions is not None:
            _validate_action_tree(
                actions,
                f"{aprefix}.actions",
                strict_2026=strict_2026,
                strict_bp=strict_best_practices,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )

        if mode == "single" and triggers is not None and actions is not None:
            has_motion = any(
                isinstance(t, dict)
                and any(isinstance(e, str) and _RE_MOTION.search(e) for e in _as_list(t.get("entity_id")))
                for t in _as_list(triggers)
            )
            if has_motion and _has_delay_or_wait(actions):
                _emit_bp(
                    warnings,
                    errors,
                    style_issues,
                    f"{aprefix}: motion trigger with delay/wait uses `mode: single` — use `mode: restart` so re-triggers reset the timer.",
                    strict_best_practices,
                )

        if known_entities is not None:
            missing = sorted(
                eid for eid in referenced if eid not in known_entities and not eid.startswith("automation.")
            )
            for eid in missing:
                errors.append(f"{aprefix}: unknown entity_id {eid!r} (not found in home inventory).")

    return ValidationResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        style_issues=style_issues,
        parsed_automations=automations if not errors else [],
    )
