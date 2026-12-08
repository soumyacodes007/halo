"""Strict 2026.12 Home Assistant automation YAML validator and best-practice linter."""

from __future__ import annotations

import re
from collections.abc import Hashable
from typing import Any

import jinja2
import jinja2.meta
import jinja2.nodes
import yaml

from .ha_purpose import (
    CONDITION_BEHAVIORS,
    HA_CONDITION_NAMES,
    HA_TRIGGER_NAMES,
    PURPOSE_CONDITIONS,
    PURPOSE_TRIGGERS,
    TRIGGER_BEHAVIORS,
)
from .ha_services import HA_SERVICES
from .models import ValidationResult, VirtualHome

_VALID_MODES = frozenset({"single", "restart", "queued", "parallel"})
_TARGET_FIELDS = ("entity_id", "device_id", "area_id", "floor_id", "label_id")
_WEEKDAYS = frozenset({"mon", "tue", "wed", "thu", "fri", "sat", "sun"})
_SUN_EVENT_OPTIONS = {
    **dict.fromkeys(("sun.sunrise", "sun.sunset", "sun.solar_noon", "sun.solar_midnight"), {"offset", "offset_type"}),
    **dict.fromkeys(("sun.dawn", "sun.dusk"), {"offset", "offset_type", "type"}),
}
# A state condition's `for:` cannot compare against an input helper's state.
_RE_INPUT_ENTITY = re.compile(r"^input_(?:select|text|number|boolean|datetime)\.(?!_)[\da-z_]+(?<!_)$")
_ACTION_BRANCH_KEYS = ("then", "else", "default", "sequence")
_DEPRECATED_TRIGGER_BEHAVIOR = {"any": "each", "last": "all"}
_AUTOMATION_KEYS = frozenset(
    {
        "id",
        "alias",
        "description",
        "triggers",
        "trigger",
        "conditions",
        "condition",
        "actions",
        "action",
        "mode",
        "max",
        "max_exceeded",
        "variables",
        "trigger_variables",
        "initial_state",
        "trace",
        "use_blueprint",
    }
)
_CONDITION_LOGIC = ("and", "or", "not")
_CONDITION_BASE_KEYS = frozenset({"condition", "alias", "enabled", "continue_on_error"})
_CONDITION_KEYS = {
    "and": frozenset({"conditions"}),
    "or": frozenset({"conditions"}),
    "not": frozenset({"conditions"}),
    "state": frozenset({"entity_id", "state", "attribute", "for", "match"}),
    "numeric_state": frozenset({"entity_id", "attribute", "above", "below", "value_template"}),
    "time": frozenset({"after", "before", "weekday"}),
    "sun": frozenset({"after", "before", "after_offset", "before_offset"}),
    "template": frozenset({"value_template"}),
    "trigger": frozenset({"id"}),
    "zone": frozenset({"entity_id", "zone"}),
}
_TRIGGER_BASE_KEYS = frozenset({"trigger", "platform", "id", "alias", "enabled", "variables"})
_TRIGGER_KEYS = {
    "state": frozenset({"entity_id", "from", "to", "not_from", "not_to", "attribute", "for"}),
    "numeric_state": frozenset({"entity_id", "attribute", "above", "below", "value_template", "for"}),
    "time": frozenset({"at", "weekday"}),
    "time_pattern": frozenset({"hours", "minutes", "seconds"}),
    "sun": frozenset({"event", "offset"}),
    "template": frozenset({"value_template", "for"}),
    "event": frozenset({"event_type", "event_data", "context"}),
    "homeassistant": frozenset({"event"}),
    "zone": frozenset({"entity_id", "zone", "event"}),
    "webhook": frozenset({"webhook_id", "allowed_methods", "local_only"}),
}
_CHOOSE_OPTION_KEYS = frozenset({"alias", "conditions", "sequence"})
_SERVICE_NAME = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+")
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
        "event",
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
        if not isinstance(key, Hashable):
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found a {type(key).__name__} used as a key (quote a key that starts with `{{` or `[`)",
                key_node.start_mark,
            )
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


def entity_ids(value: Any) -> list[Any]:
    """HA's `comp_entity_ids`: a list, or one comma-separated string, of ids; templates and `!input` stay whole."""
    out: list[Any] = []
    for item in _as_list(value):
        if isinstance(item, str) and not isinstance(item, _InputTag) and not _RE_JINJA_MARKERS.search(item):
            out.extend(part.strip().lower() for part in item.split(",") if part.strip())
        else:
            out.append(item)
    return out


_MAX_EXPANDED_YAML_NODES = 20_000
_CLOCK = re.compile(r"([01]?\d|2[0-3]):[0-5]\d(:[0-5]\d)?")
_DURATION_KEYS = ("for", "delay", "timeout", "offset", "before_offset", "after_offset")
_DURATION_UNITS = {"days", "hours", "minutes", "seconds", "milliseconds"}


def _expanded_size(obj: Any, memo: dict[int, int]) -> int:
    key = id(obj)
    if key not in memo:
        memo[key] = _MAX_EXPANDED_YAML_NODES + 1  # a cycle counts as too large
        if isinstance(obj, dict):
            children = [*obj.keys(), *obj.values()]
        elif isinstance(obj, list):
            children = obj
        else:
            children = []
        total = 1
        for child in children:
            total += _expanded_size(child, memo)
            if total > _MAX_EXPANDED_YAML_NODES:
                break
        memo[key] = total
    return memo[key]


def load_ha_yaml(text: str) -> Any:
    """Load HA YAML with duplicate-key rejection; raises `yaml.YAMLError` when aliases expand it past the node cap."""
    data = yaml.load(text, Loader=_StrictHALoader)
    try:
        size = _expanded_size(data, {})
    except RecursionError:
        size = _MAX_EXPANDED_YAML_NODES + 1
    if size > _MAX_EXPANDED_YAML_NODES:
        raise yaml.YAMLError(
            f"YAML expands to more than {_MAX_EXPANDED_YAML_NODES} nodes; anchors and aliases may not multiply the document."
        )
    return data


def parse_yaml_automations(yaml_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse YAML automation text (dict or list of dicts) with duplicate-key rejection."""
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        return [], ["YAML content is empty."]
    try:
        parsed = load_ha_yaml(yaml_text)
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
    unknown = sorted(str(k) for k in set(target) - {*_TARGET_FIELDS, "exclude"})
    if unknown:
        errors.append(
            f"{path}.target: unknown key(s) {unknown}; a target takes {', '.join(_TARGET_FIELDS)} and exclude."
        )
    exclude = target.get("exclude")
    if exclude is not None:
        if not isinstance(exclude, dict) or set(exclude) - set(_TARGET_FIELDS):
            errors.append(f"{path}.target.exclude: takes only {', '.join(_TARGET_FIELDS)}.")
        elif not any(target.get(field) for field in _TARGET_FIELDS):
            errors.append(f"{path}.target.exclude: an exclude block requires a target to exclude from.")
        else:
            referenced.update(e for e in entity_ids(exclude.get("entity_id")) if isinstance(e, str) and "." in e)
    for field in _TARGET_FIELDS:
        val = target.get(field)
        for item in entity_ids(val):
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


def _check_clock_values(
    node: dict[str, Any],
    keys: tuple[str, ...],
    path: str,
    errors: list[str],
    referenced: set[str],
    entity_domains: tuple[str, ...],
    *,
    entity_offset: bool = False,
) -> None:
    """Refuse a clock value YAML did not read as text: unquoted `23:15:00` loads as the base-60 integer 83700.

    An entity id in place of a time must be one of `entity_domains` and joins `referenced`; with `entity_offset`, a
    `{entity_id, offset}` mapping is one too, as the time trigger's `at` allows.
    """
    for key in keys:
        for val in _as_list(node.get(key)):
            if entity_offset and isinstance(val, dict):
                if set(val) - {"entity_id", "offset"} or not isinstance(val.get("entity_id"), str):
                    errors.append(
                        f"{path}.{key}: an entity time takes `entity_id` and an optional `offset`, got {sorted(val)}."
                    )
                    continue
                if "offset" in val and not is_ha_time_period(val["offset"]):
                    errors.append(f'{path}.{key}: offset {val["offset"]!r} is not a time period such as "-00:10:00".')
                val = val["entity_id"]
            if isinstance(val, str) and "." in val:
                if val.partition(".")[0] not in entity_domains:
                    errors.append(
                        f'{path}.{key}: {val!r} holds no time; give "HH:MM:SS" or a {" or ".join(entity_domains)} entity.'
                    )
                referenced.add(val)
            elif not isinstance(val, str):
                errors.append(
                    f'{path}.{key}: time {val!r} is not a string; quote it as "HH:MM:SS" '
                    "(YAML reads an unquoted 23:15:00 as the number 83700, which Home Assistant rejects)."
                )
            elif not _CLOCK.fullmatch(val.strip()):
                errors.append(f'{path}.{key}: {val!r} is not a time of day; write "HH:MM" or "HH:MM:SS".')


def _check_state_values(node: dict[str, Any], keys: tuple[str, ...], path: str, errors: list[str]) -> None:
    """Refuse a state YAML read as a boolean: unquoted `on`/`off`/`yes`/`no` load as True/False and never match."""
    for key in keys:
        for val in _as_list(node.get(key)):
            if isinstance(val, bool):
                word = "on" if val else "off"
                errors.append(
                    f'{path}.{key}: state {val!r} is a boolean, not a state; quote it as "{word}" '
                    f'(YAML reads an unquoted {word} as {val}, which never equals the state "{word}").'
                )


def is_ha_time_period(val: Any) -> bool:
    """True for what HA's `cv.time_period` accepts: seconds, "[+-]HH:MM[:SS]", or a days..milliseconds mapping."""
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return True
    if isinstance(val, dict):
        return bool(val) and set(val) <= _DURATION_UNITS and all(is_ha_time_period(v) for v in val.values())
    if not isinstance(val, str):
        return False
    text = val.strip().lstrip("+-")
    parts = text.split(":")
    if len(parts) in (2, 3):
        return parts[0].isdigit() and parts[1].isdigit() and (len(parts) == 2 or _is_float(parts[2]))
    return _is_float(text)


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _check_durations(node: Any, path: str, errors: list[str]) -> None:
    """Refuse duration and offset values HA rejects, such as "30s" or "5 min"; templates are left to render."""
    if isinstance(node, list):
        for i, item in enumerate(node):
            _check_durations(item, f"{path}[{i}]", errors)
        return
    if not isinstance(node, dict):
        return
    for key, val in node.items():
        if key in ("data", "variables", "trigger_variables", "event_data"):
            continue
        if key in _DURATION_KEYS and not (isinstance(val, str) and "{" in val) and not is_ha_time_period(val):
            errors.append(
                f'{path}.{key}: {val!r} is not a duration Home Assistant accepts; write "HH:MM:SS" '
                '(e.g. "00:00:30"), a number of seconds, or a mapping such as `minutes: 5`.'
            )
        elif isinstance(val, (dict, list)):
            _check_durations(val, f"{path}.{key}", errors)


def _validate_purpose_item(
    item: dict[str, Any], kind: str, path: str, role: str, base_keys: frozenset[str], errors: list[str]
) -> None:
    """Check a purpose-specific trigger or condition (`door.opened`, `sun.is_up`, ...) against HA 2026.12."""
    names, modelled = (
        (HA_TRIGGER_NAMES, PURPOSE_TRIGGERS) if role == "trigger" else (HA_CONDITION_NAMES, PURPOSE_CONDITIONS)
    )
    if kind not in names:
        errors.append(
            f"{path}: unknown {role} `{kind}` — Home Assistant 2026.12 has no such {role}; "
            "look up the right name with `ha_search_docs`."
        )
        return
    extra = sorted(str(k) for k in set(item) - base_keys - {"target", "options"})
    if extra:
        errors.append(f"{path}: `{role}: {kind}` takes its settings under `options:`; unexpected key(s) {extra}.")
    if kind in modelled and not isinstance(item.get("target"), dict):
        errors.append(f"{path}: `{role}: {kind}` needs a `target:` (entity_id or area_id).")
    options = item.get("options")
    if options is None:
        return
    if not isinstance(options, dict):
        errors.append(f"{path}.options: expected a mapping.")
        return
    behavior = options.get("behavior")
    valid = TRIGGER_BEHAVIORS if role == "trigger" else CONDITION_BEHAVIORS
    if behavior is not None and behavior not in valid:
        errors.append(f"{path}.options.behavior: {behavior!r} is not one of {sorted(valid)}.")
    if kind in _SUN_EVENT_OPTIONS and set(options) - _SUN_EVENT_OPTIONS[kind]:
        errors.append(
            f"{path}.options: `{kind}` takes only {sorted(_SUN_EVENT_OPTIONS[kind])}, "
            f"got {sorted(set(options) - _SUN_EVENT_OPTIONS[kind])}."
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
        if isinstance(kind, dict):
            errors.append(
                f"{tpath}: `trigger:` must be the trigger type string, not a mapping; write `- trigger: state` "
                "with `entity_id`, `to` and the other options as siblings of `trigger:` in the same list item."
            )
            continue
        if not isinstance(kind, str) or not kind:
            errors.append(f"{tpath}: missing trigger type (`trigger:`).")
            continue

        if kind in _REMOVED_2026_7_TRIGGERS:
            errors.append(f"{tpath}: removed 2026.7 trigger `{kind}` — use `{_REMOVED_2026_7_TRIGGERS[kind]}`.")
        elif "." in kind:
            _validate_purpose_item(trig, kind, tpath, "trigger", _TRIGGER_BASE_KEYS, errors)
        if kind == "time":
            bad_days = [d for d in _as_list(trig.get("weekday")) if d not in _WEEKDAYS]
            if bad_days:
                errors.append(f"{tpath}.weekday: {bad_days} — use mon, tue, wed, thu, fri, sat or sun.")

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

        for eid in entity_ids(trig.get("entity_id")):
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
        for bound in ("above", "below"):
            if kind == "numeric_state" and bound in trig and trig[bound] is None:
                errors.append(f"{tpath}: `{bound}:` is empty; give a number or a sensor entity id, or drop the key.")

        extra = sorted(str(key) for key in set(trig) - _TRIGGER_BASE_KEYS - _TRIGGER_KEYS.get(kind, set(trig)))
        if extra:
            errors.append(f"{tpath}: `trigger: {kind}` does not accept key(s) {extra}.")

        if kind == "sun" and trig.get("event") not in ("sunrise", "sunset"):
            errors.append(
                f"{tpath}: `sun` trigger needs `event: sunrise` or `event: sunset`, got {trig.get('event')!r}."
            )

        if kind == "time" and "at" not in trig:
            errors.append(f"{tpath}: `time` trigger requires `at`.")
        if kind == "time":
            _check_clock_values(
                trig, ("at",), tpath, errors, referenced, ("input_datetime", "sensor"), entity_offset=True
            )
        if kind == "state":
            _check_state_values(trig, ("to", "from", "not_to", "not_from"), tpath, errors)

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
        shorthand = [key for key in _CONDITION_LOGIC if key in cond]
        if kind is None and len(shorthand) == 1 and set(cond) <= {shorthand[0], "alias", "enabled"}:
            _validate_condition_list(
                cond[shorthand[0]],
                f"{cpath}.{shorthand[0]}",
                strict_bp=strict_bp,
                errors=errors,
                warnings=warnings,
                style_issues=style_issues,
                referenced=referenced,
            )
            continue
        if not isinstance(kind, str) or not kind:
            errors.append(f"{cpath}: missing `condition:` key.")
            continue
        if kind not in _CONDITION_KEYS and kind != "device" and not _RE_PURPOSE_TRIGGER.match(kind):
            hint = " Weekdays go in `weekday:` of a `condition: time`." if kind == "weekday" else ""
            errors.append(f"{cpath}: unknown condition type {kind!r}.{hint}")
            continue
        extra = sorted(set(cond) - _CONDITION_BASE_KEYS - _CONDITION_KEYS.get(kind, set(cond)))
        if extra:
            errors.append(f"{cpath}: `condition: {kind}` does not accept key(s) {extra}.")

        if kind in _REMOVED_2026_7_CONDITIONS:
            errors.append(f"{cpath}: removed 2026.7 condition `{kind}` — use `{_REMOVED_2026_7_CONDITIONS[kind]}`.")
        elif "." in kind:
            _validate_purpose_item(cond, kind, cpath, "condition", _CONDITION_BASE_KEYS, errors)
        if kind == "state" and "for" in cond:
            if "attribute" in cond:
                errors.append(f"{cpath}: a state condition cannot combine `for:` with `attribute:`.")
            if any(isinstance(v, str) and _RE_INPUT_ENTITY.match(v) for v in _as_list(cond.get("state"))):
                errors.append(f"{cpath}: a state condition cannot use `for:` when `state:` names an input helper.")
        for bound in ("above", "below"):
            if kind == "numeric_state" and bound in cond and cond[bound] is None:
                errors.append(f"{cpath}: `{bound}:` is empty; give a number or a sensor entity id, or drop the key.")
        if kind == "time":
            _check_clock_values(
                cond, ("after", "before"), cpath, errors, referenced, ("input_datetime", "time", "sensor")
            )
        if kind == "state":
            _check_state_values(cond, ("state",), cpath, errors)

        for eid in entity_ids(cond.get("entity_id")):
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
        if svc_name is not None and not isinstance(svc_name, str):
            errors.append(
                f"{apath}: `action:` must be the action name string such as `light.turn_on`; put `target:` and "
                "`data:` beside it in the same step, not under it."
            )
        elif (
            isinstance(svc_name, str)
            and not _RE_JINJA_MARKERS.search(svc_name)
            and not _SERVICE_NAME.fullmatch(svc_name)
        ):
            errors.append(f"{apath}: action {svc_name!r} is not in `<domain>.<name>` form (e.g. `light.turn_on`).")
        elif isinstance(svc_name, str) and not _RE_JINJA_MARKERS.search(svc_name):
            svc_domain, _, svc_action = svc_name.partition(".")
            if svc_domain in HA_SERVICES and svc_action not in HA_SERVICES[svc_domain]:
                warnings.append(
                    f"{apath}: `{svc_name}` is not a Home Assistant service; the run would stop with ServiceNotFound "
                    f"(`{svc_domain}` offers {', '.join(sorted(HA_SERVICES[svc_domain]))})."
                )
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
        for eid in entity_ids(act.get("entity_id")):
            if isinstance(eid, str) and not isinstance(eid, _InputTag) and "." in eid:
                referenced.add(eid)

        if isinstance(act.get("data"), dict):
            for dk, dv in act["data"].items():
                if dk == "entity_id":
                    for eid in entity_ids(dv):
                        if isinstance(eid, str) and not isinstance(eid, _InputTag) and "." in eid:
                            referenced.add(eid)
                elif isinstance(dv, str) and _RE_JINJA_MARKERS.search(dv):
                    _check_jinja_expression(dv, f"{apath}.data.{dk}", errors)
                    _collect_entity_refs_from_str(dv, referenced)

        cond_kind = act.get("condition")
        if "condition" in act and ("action" in act or "service" in act):
            errors.append(
                f"{apath}: a step is either a `condition:` or an `action:`; HA runs this one as a condition and "
                "drops the action. Split it into two steps, or use `if:`/`then:`."
            )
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
                opath = f"{apath}.choose[{cidx}]"
                if not isinstance(opt, dict):
                    errors.append(f"{opath}: expected a choose option mapping, got {type(opt).__name__}.")
                    continue
                if "default" in opt:
                    errors.append(f"{opath}: `default:` belongs beside `choose:` in the step, not inside an option.")
                extra = sorted(set(opt) - _CHOOSE_OPTION_KEYS - {"default"})
                if extra:
                    errors.append(
                        f"{opath}: a choose option takes only `conditions`, `sequence` and `alias`, got {extra}."
                    )
                for required in ("conditions", "sequence"):
                    if required not in opt:
                        errors.append(f"{opath}: choose option is missing `{required}:`.")
                _validate_condition_list(
                    opt.get("conditions", []),
                    f"{opath}.conditions",
                    strict_bp=strict_bp,
                    errors=errors,
                    warnings=warnings,
                    style_issues=style_issues,
                    referenced=referenced,
                )
                _validate_action_tree(
                    opt.get("sequence", []),
                    f"{opath}.sequence",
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
    """Validate Home Assistant automation YAML against 2026.12 schema, entity IDs, and Jinja safety."""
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

        extra = sorted(str(key) for key in set(auto) - _AUTOMATION_KEYS)
        if extra:
            errors.append(f"{aprefix}: unknown automation key(s) {extra}.")
        for key in ("alias", "description"):
            if key in auto and not isinstance(auto[key], (str, int, float)):
                errors.append(f"{aprefix}: `{key}:` must be text, got {type(auto[key]).__name__}.")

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

        _check_durations(auto, aprefix, errors)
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
                and any(isinstance(e, str) and _RE_MOTION.search(e) for e in entity_ids(t.get("entity_id")))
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
