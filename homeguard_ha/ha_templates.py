"""Home Assistant's Jinja dialect rendered against a VirtualHome in an immutable sandbox.

Owns the template globals, filters and tests (`states.<domain>`, `expand`, `area_entities`, `has_value`, `iif`,
HA's `float`/`int`/`round`), the `template:` config extraction and the output comparison a template sensor is graded on.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

from jinja2 import pass_context
from jinja2.exceptions import SecurityError
from jinja2.filters import do_center, do_format, do_indent
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .ha_validator import load_ha_yaml
from .models import EntityState, VirtualHome, area_key

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_MONDAY = datetime(2026, 1, 5, tzinfo=UTC)
_NO_DEFAULT = object()
_TRUE_WORDS = frozenset({"1", "true", "yes", "on", "enable"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off", "disable"})
_UNSET_STATES = frozenset({"unknown", "unavailable"})
_HOME_FILTERS = ("expand", "area_entities", "area_name", "area_id", "has_value", "is_state", "state_attr")
_HOME_TESTS = ("has_value", "is_state")
_MAX_RANGE_ITEMS = 20_000
_MAX_SEQUENCE_LEN = 100_000
_WIDE_FORMAT = re.compile(r"%[-+ #0]*(?:\d*\.)?(?:\d{4,}|\*)|\{[^{}]*:[^{}]*?(?:\d{4,}|\*)[^{}]*\}")


class TemplateState:
    """A state as HA templates see it: `entity_id`, `state`, `attributes`, `name`, `domain`, `object_id`."""

    def __init__(self, ent: EntityState) -> None:
        self.entity_id = ent.entity_id
        self.state = ent.state
        self.attributes = dict(ent.attributes)
        if ent.friendly_name and "friendly_name" not in self.attributes:
            self.attributes["friendly_name"] = ent.friendly_name
        self.domain, _, self.object_id = ent.entity_id.partition(".")
        self.name = self.attributes.get("friendly_name") or self.object_id.replace("_", " ")

    def __repr__(self) -> str:
        return f"<template TemplateState({self.entity_id}={self.state})>"


class _DomainStates:
    """`states.light`: iterable over one domain's states, `states.light.kitchen` reads one (None when missing).

    Iteration follows the home's entity order, as HA iterates its state machine in insertion order, unsorted.
    """

    def __init__(self, home: VirtualHome, domain: str) -> None:
        self._home = home
        self._domain = domain

    def __getattr__(self, object_id: str) -> TemplateState | None:
        if object_id.startswith("_"):
            raise AttributeError(object_id)
        ent = self._home.entities.get(f"{self._domain}.{object_id}")
        return TemplateState(ent) if ent is not None else None

    def __iter__(self) -> Iterator[TemplateState]:
        return iter(TemplateState(ent) for ent in self._home.entities.values() if ent.domain == self._domain)

    def __len__(self) -> int:
        return sum(1 for ent in self._home.entities.values() if ent.domain == self._domain)


class _AllStates:
    """`states('sensor.x')` returns a state string ('unknown' when missing); `states` iterates every state."""

    def __init__(self, home: VirtualHome) -> None:
        self._home = home

    def __call__(self, entity_id: str, rounded: bool = False, with_unit: bool = False) -> str:
        ent = self._home.entities.get(str(entity_id))
        return ent.state if ent is not None else "unknown"

    def __getattr__(self, domain: str) -> _DomainStates:
        if domain.startswith("_"):
            raise AttributeError(domain)
        return _DomainStates(self._home, domain)

    def __iter__(self) -> Iterator[TemplateState]:
        return iter(TemplateState(ent) for ent in self._home.entities.values())

    def __len__(self) -> int:
        return len(self._home.entities)


def sim_now(clock_sec: int, weekday: str) -> datetime:
    """`now()` on the simulated clock: an aware datetime whose weekday and time of day are the home's."""
    day = WEEKDAYS.index(weekday) if weekday in WEEKDAYS else 0
    return _MONDAY + timedelta(days=day, seconds=clock_sec)


def _as_list(val: Any) -> list[Any]:
    if val is None:
        return []
    return list(val) if isinstance(val, (list, tuple)) else [val]


def _number(name: str, value: Any, default: Any, *, convert: Any) -> Any:
    try:
        return convert(value)
    except (TypeError, ValueError):
        if default is _NO_DEFAULT:
            raise ValueError(
                f"Template error: {name} got invalid input {value!r} and no default was specified"
            ) from None
        return default


def _ha_float(value: Any, default: Any = _NO_DEFAULT) -> Any:
    return _number("float", value, default, convert=float)


def ha_int(value: Any, default: Any = _NO_DEFAULT, base: int = 10) -> Any:
    """HA's `int` filter: raises on a non-numeric value unless a default is given."""

    def convert(v: Any) -> int:
        if isinstance(v, str) and base != 10:
            return int(v, base)
        try:
            return int(v)
        except (TypeError, ValueError):
            return int(float(v))

    return _number("int", value, default, convert=convert)


def _lenient(fn: Any, fallback: Any) -> Any:
    def lenient(value: Any, default: Any = fallback, *args: Any) -> Any:
        return fn(value, default, *args)

    return lenient


def _ha_round(value: Any, precision: int = 0, method: str = "common", default: Any = _NO_DEFAULT) -> Any:
    try:
        num = float(value)
    except (TypeError, ValueError):
        if default is _NO_DEFAULT:
            raise ValueError(
                f"Template error: round got invalid input {value!r} and no default was specified"
            ) from None
        return default
    scale = 10**precision
    if method == "ceil":
        num = math.ceil(num * scale) / scale
    elif method == "floor":
        num = math.floor(num * scale) / scale
    elif method == "half":
        num = round(num * 2) / 2.0
    else:
        num = round(num, precision)
    return int(num) if precision == 0 else num


def is_number(value: Any) -> bool:
    """HA's `is_number`: a finite float parse; booleans and non-numeric strings are not numbers."""
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def result_as_boolean(value: Any) -> bool:
    """HA's reading of a binary_sensor template result: on/true/yes/1/enable, or a non-zero number."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_WORDS:
        return True
    try:
        return float(text) != 0
    except ValueError:
        return False


def _forgiving_bool(value: Any, default: Any = _NO_DEFAULT) -> Any:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_WORDS:
        return True
    if text in _FALSE_WORDS:
        return False
    if default is _NO_DEFAULT:
        raise ValueError(f"Template error: bool got invalid input {value!r} and no default was specified")
    return default


def _iif(value: Any, if_true: Any = True, if_false: Any = False, if_none: Any = _NO_DEFAULT) -> Any:
    if value is None and if_none is not _NO_DEFAULT:
        return if_none
    return if_true if value else if_false


def _average(*args: Any, default: Any = _NO_DEFAULT) -> Any:
    values = (
        list(args[0])
        if len(args) == 1 and isinstance(args[0], Iterable) and not isinstance(args[0], str)
        else list(args)
    )
    try:
        return statistics.fmean(float(v) for v in values)
    except (TypeError, ValueError, statistics.StatisticsError):
        if default is _NO_DEFAULT:
            raise ValueError(
                f"Template error: average got invalid input {values!r} and no default was specified"
            ) from None
        return default


def _min_max(pick: Any) -> Any:
    def reduce(*args: Any) -> Any:
        values = args[0] if len(args) == 1 else args
        return pick(values)

    return reduce


def _match(value: Any, pattern: str, ignorecase: bool = False) -> bool:
    return re.match(pattern, str(value), re.IGNORECASE if ignorecase else 0) is not None


def _search(value: Any, pattern: str, ignorecase: bool = False) -> bool:
    return re.search(pattern, str(value), re.IGNORECASE if ignorecase else 0) is not None


def _contains(seq: Any, value: Any) -> bool:
    return value in seq


def _home_bound(name: str) -> Any:
    """A filter or test that calls the home-bound global `name` of the render it runs in."""

    @pass_context
    def call(context: Any, *args: Any, **kwargs: Any) -> Any:
        return context[name](*args, **kwargs)

    return call


def _refuse_wide_format(fmt: Any) -> None:
    if isinstance(fmt, str) and _WIDE_FORMAT.search(fmt):
        raise SecurityError("format width or precision above 999 is not allowed")


class _HASandbox(ImmutableSandboxedEnvironment):
    """HA's immutable sandbox, refusing values a template could grow without bound (`*`, `**`, `%`, wide formats)."""

    intercepted_binops = frozenset({"*", "**", "%"})

    def call_binop(self, context: Any, operator: str, left: Any, right: Any) -> Any:
        if operator == "**" and is_number(right) and abs(float(right)) > 1000:
            raise SecurityError("exponent above 1000 is not allowed")
        if operator == "*":
            seq, times = (left, right) if isinstance(left, (str, list, tuple)) else (right, left)
            if isinstance(seq, (str, list, tuple)) and isinstance(times, int) and len(seq) * times > _MAX_SEQUENCE_LEN:
                raise SecurityError(f"sequence repetition above {_MAX_SEQUENCE_LEN} items is not allowed")
        if operator == "%":
            _refuse_wide_format(left)
        return super().call_binop(context, operator, left, right)

    def format_string(self, s: str, args: Any, kwargs: Any, format_func: Any = None) -> str:
        _refuse_wide_format(s)
        return super().format_string(s, args, kwargs, format_func)


def _bounded_width(fn: Any) -> Any:
    def call(value: Any, width: Any = 80, *args: Any, **kwargs: Any) -> Any:
        if isinstance(width, int) and width > 999:
            raise SecurityError("width above 999 is not allowed")
        return fn(value, width, *args, **kwargs)

    return call


def _bounded_format(value: Any, *args: Any, **kwargs: Any) -> str:
    _refuse_wide_format(value)
    return do_format(value, *args, **kwargs)


def _budgeted_range() -> Any:
    """`range` sharing one item budget across a whole render, so nested loops cannot run unbounded."""
    spent = [0]

    def bounded(*args: int) -> range:
        rng = range(*args)
        spent[0] += len(rng)
        if spent[0] > _MAX_RANGE_ITEMS:
            raise SecurityError(f"template loops over more than {_MAX_RANGE_ITEMS} range items")
        return rng

    return bounded


def _build_env(*, strict_numbers: bool) -> ImmutableSandboxedEnvironment:
    env = _HASandbox()
    env.globals.pop("lipsum", None)
    env.filters.update(center=_bounded_width(do_center), indent=_bounded_width(do_indent), format=_bounded_format)
    float_fn = _ha_float if strict_numbers else _lenient(_ha_float, 0.0)
    int_fn = ha_int if strict_numbers else _lenient(ha_int, 0)
    for name, fn in {
        "float": float_fn,
        "int": int_fn,
        "round": _ha_round,
        "bool": _forgiving_bool,
        "is_number": is_number,
        "iif": _iif,
        "average": _average,
        "contains": _contains,
    }.items():
        env.filters[name] = fn
    env.globals.update(
        float=float_fn,
        int=int_fn,
        bool=_forgiving_bool,
        is_number=is_number,
        iif=_iif,
        average=_average,
        min=_min_max(min),
        max=_min_max(max),
    )
    env.tests.update(is_number=is_number, match=_match, search=_search, contains=_contains)
    env.filters.update({name: _home_bound(name) for name in _HOME_FILTERS})
    env.tests.update({name: _home_bound(name) for name in _HOME_TESTS})
    return env


_STRICT_ENV = _build_env(strict_numbers=True)
_LENIENT_ENV = _build_env(strict_numbers=False)


def _home_globals(home: VirtualHome) -> dict[str, Any]:
    states = _AllStates(home)

    def state_attr(entity_id: str, attr: str) -> Any:
        ent = home.entities.get(str(entity_id))
        return TemplateState(ent).attributes.get(attr) if ent is not None else None

    def has_value(entity_id: Any) -> bool:
        eid = entity_id.entity_id if isinstance(entity_id, TemplateState) else str(entity_id)
        ent = home.entities.get(eid)
        return ent is not None and ent.state not in _UNSET_STATES

    def area_entities(area: str) -> list[str]:
        key = area_key(str(area))
        return sorted(eid for eid, ent in home.entities.items() if ent.area and area_key(ent.area) == key)

    def area_name(lookup: str) -> str | None:
        ent = home.entities.get(str(lookup))
        raw = ent.area if ent is not None else str(lookup)
        key = area_key(raw) if raw else ""
        return next((a for a in home.areas if area_key(a) == key), raw or None) if key else None

    def area_id(lookup: str) -> str | None:
        name = area_name(lookup)
        return area_key(name) if name else None

    def expand(*args: Any) -> list[TemplateState]:
        found: dict[str, TemplateState] = {}
        seen: set[str] = set()

        def visit(item: Any) -> None:
            if isinstance(item, TemplateState):
                eid = item.entity_id
            elif isinstance(item, str):
                eid = item
            elif isinstance(item, Iterable):
                for sub in item:
                    visit(sub)
                return
            else:
                return
            if eid in seen or eid not in home.entities:
                return
            seen.add(eid)
            members = home.entities[eid].attributes.get("entity_id")
            if isinstance(members, (list, tuple)):
                for member in members:
                    visit(member)
            else:
                found[eid] = TemplateState(home.entities[eid])

        for arg in args:
            visit(arg)
        return [found[eid] for eid in sorted(found)]

    def is_state(entity_id: str, target: Any) -> bool:
        return states(entity_id) in [str(x) for x in _as_list(target)]

    return {
        "states": states,
        "is_state": is_state,
        "state_attr": state_attr,
        "is_state_attr": lambda entity_id, attr, target: state_attr(entity_id, attr) == target,
        "has_value": has_value,
        "area_entities": area_entities,
        "area_name": area_name,
        "area_id": area_id,
        "expand": expand,
    }


def render_ha_template(
    template: str,
    home: VirtualHome,
    *,
    clock_sec: int,
    variables: dict[str, Any] | None = None,
    strict_numbers: bool = True,
    weekday: str | None = None,
) -> str:
    """Render `template` against `home` with HA's globals, filters and tests; raises on any template error.

    `weekday` overrides `home.weekday` for `now()`, for a simulated run that has crossed midnight.
    `strict_numbers=False` gives `float`/`int` a 0 default, the automation simulator's model of an unavailable reading.
    """
    env = _STRICT_ENV if strict_numbers else _LENIENT_ENV
    context = {
        **_home_globals(home),
        "now": lambda: sim_now(clock_sec, weekday or home.weekday),
        "range": _budgeted_range(),
        **(variables or {}),
    }
    return env.from_string(template).render(context).strip()


def find_state_template(text: str) -> tuple[str | None, list[str]]:
    """Return the first `state` template of a `template:` config (or a bare template) and its style issues.

    A legacy `sensor: platform: template` `value_template` is accepted and flagged as a style issue.
    """
    try:
        doc = load_ha_yaml(text)
    except Exception:
        doc = None
    if isinstance(doc, (dict, list)):
        for key, issues in (
            ("state", []),
            ("value_template", ["legacy template sensor format: use a `template:` block with `state:`"]),
        ):
            stack: list[Any] = [doc]
            while stack:
                node = stack.pop(0)
                if isinstance(node, dict):
                    val = node.get(key)
                    if isinstance(val, str) and ("{{" in val or "{%" in val):
                        return val, issues
                    stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
    if "{{" in text or "{%" in text:
        return text, []
    return None, []


def template_output_matches(output: str, expected: str) -> bool:
    """Compare a rendered template to the expected state the way the sensor would read it.

    `on`/`off` compare as HA's binary_sensor reading; numbers within half a unit of the expected value's last decimal.
    """
    want = expected.strip()
    if want.lower() in ("on", "off"):
        return result_as_boolean(output) == (want.lower() == "on")
    if is_number(want):
        if not is_number(output):
            return False
        decimals = len(want.split(".", 1)[1]) if "." in want else 0
        return abs(float(output) - float(want)) <= 0.5 * 10**-decimals + 1e-9
    return output.strip().casefold() == want.casefold()
