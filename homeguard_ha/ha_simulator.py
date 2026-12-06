"""Fast (<10 ms) discrete-event and clock replay simulator for Home Assistant 2026."""

from __future__ import annotations

import copy
import heapq
import time
from dataclasses import dataclass, field
from typing import Any

from .ha_templates import WEEKDAYS, ha_int, render_ha_template
from .ha_validator import entity_ids, load_ha_yaml
from .models import (
    EntityState,
    SimCaseResult,
    SimResult,
    SimTraceEntry,
    TimelineCase,
    TimelineEvent,
    VirtualHome,
)

_TOGGLE_DOMAINS = frozenset(
    {"light", "switch", "fan", "climate", "input_boolean", "media_player", "cover", "automation"}
)
_HVAC_MODES = ("off", "heat", "cool", "heat_cool", "auto", "dry", "fan_only")
_DOMAIN_ACTIONS: dict[str, set[str]] = {
    "light": {"turn_on", "turn_off", "toggle"},
    "switch": {"turn_on", "turn_off", "toggle"},
    "fan": {"turn_on", "turn_off", "toggle", "set_percentage"},
    "climate": {"turn_on", "turn_off", "set_temperature", "set_hvac_mode"},
    "lock": {"lock", "unlock", "open"},
    "cover": {"open_cover", "close_cover", "stop_cover", "set_cover_position"},
    "alarm_control_panel": {"alarm_arm_home", "alarm_arm_away", "alarm_arm_night", "alarm_disarm", "alarm_trigger"},
    "vacuum": {"start", "pause", "stop", "return_to_base"},
    "media_player": {"turn_on", "turn_off", "media_play", "media_pause", "media_stop", "play_media"},
    "input_boolean": {"turn_on", "turn_off", "toggle"},
    "input_number": {"set_value"},
    "automation": {"turn_on", "turn_off", "trigger"},
    "homeassistant": {"turn_on", "turn_off", "toggle"},
    "notify": {"notify", "persistent_notification", "mobile_app", "send_message"},
    "persistent_notification": {"create", "dismiss"},
}

_PURPOSE_TRIGGER_STATES: dict[str, tuple[str | None, str | None]] = {
    "turned_on": ("off", "on"),
    "turned_off": ("on", "off"),
    "motion_detected": ("off", "on"),
    "occupancy_detected": ("off", "on"),
    "cleared": ("on", "off"),
    "opened": ("closed", "open"),
    "closed": ("open", "closed"),
    "locked": ("unlocked", "locked"),
    "unlocked": ("locked", "unlocked"),
    "became_low": ("off", "on"),
    "no_longer_low": ("on", "off"),
    "started_charging": ("off", "on"),
    "stopped_charging": ("on", "off"),
    "returned_to_dock": (None, "docked"),
    "block_started": ("off", "on"),
    "block_ended": ("on", "off"),
}

_PURPOSE_TRIGGER_SPECS: dict[tuple[str, str], tuple[frozenset[str], str | None]] = {
    ("battery", "became_low"): (frozenset({"binary_sensor"}), "battery"),
    ("battery", "no_longer_low"): (frozenset({"binary_sensor"}), "battery"),
    ("battery", "started_charging"): (frozenset({"binary_sensor"}), "battery_charging"),
    ("battery", "stopped_charging"): (frozenset({"binary_sensor"}), "battery_charging"),
    ("vacuum", "returned_to_dock"): (frozenset({"vacuum"}), None),
    ("lock", "locked"): (frozenset({"lock"}), None),
    ("lock", "unlocked"): (frozenset({"lock"}), None),
    ("cover", "opened"): (frozenset({"cover"}), None),
    ("cover", "closed"): (frozenset({"cover"}), None),
}


def _as_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    return [val] if val is not None else []


def parse_clock_seconds(clock_str: str) -> int:
    """Parse 'HH:MM[:SS]' into seconds past midnight [0, 86400)."""
    parts = [int(p) for p in str(clock_str).strip().split(":")]
    if len(parts) == 2:
        h, m = parts
        s = 0
    elif len(parts) == 3:
        h, m, s = parts
    else:
        raise ValueError(f"Invalid clock string: {clock_str!r}")
    return (h * 3600 + m * 60 + s) % 86400


def parse_duration_seconds(val: Any) -> int:
    """Parse HA duration specs (int seconds, 'HH:MM:SS', or dict) into integer seconds."""
    if val is None:
        return 0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return max(0, int(round(val)))
    if isinstance(val, str):
        text = val.strip()
        if ":" in text:
            # HA reads two fields as HH:MM, not MM:SS.
            chunks = [float(c) for c in text.split(":")]
            if len(chunks) in (2, 3):
                hours, minutes, seconds = (*chunks, 0.0)[:3]
                return max(0, int(round(hours * 3600 + minutes * 60 + seconds)))
        return max(0, int(round(float(text))))
    if isinstance(val, dict):
        days = float(val.get("days", 0))
        hours = float(val.get("hours", 0))
        minutes = float(val.get("minutes", 0))
        seconds = float(val.get("seconds", 0)) + float(val.get("milliseconds", 0)) / 1000
        return max(0, int(round(days * 86400 + hours * 3600 + minutes * 60 + seconds)))
    raise ValueError(f"Invalid duration specification: {val!r}")


def _extract_target_entities(step_or_target: dict[str, Any], data: dict[str, Any] | None = None) -> list[str]:
    found: list[str] = []
    target = step_or_target.get("target")
    if isinstance(target, dict) and "entity_id" in target:
        found.extend(str(e) for e in entity_ids(target["entity_id"]))
    if "entity_id" in step_or_target:
        found.extend(str(e) for e in entity_ids(step_or_target["entity_id"]))
    if isinstance(data, dict) and "entity_id" in data:
        found.extend(str(e) for e in entity_ids(data["entity_id"]))
    return list(dict.fromkeys(found))


def apply_service_call(
    home: VirtualHome,
    action: str,
    entity_id: str | list[str] | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a live Home Assistant service call on a VirtualHome in place."""
    if not isinstance(action, str) or "." not in action:
        return {"ok": False, "error": f"Invalid action {action!r}; expected 'domain.service'."}
    domain, service = action.strip().lower().split(".", 1)
    payload = dict(data or {})

    targets: list[str] = []
    for item in entity_ids(entity_id):
        if item:
            targets.append(str(item))
    if "entity_id" in payload:
        for item in entity_ids(payload["entity_id"]):
            if item and str(item) not in targets:
                targets.append(str(item))

    if domain in {"notify", "persistent_notification"}:
        return {"ok": True, "action": f"{domain}.{service}", "updated": []}

    allowed_svcs = _DOMAIN_ACTIONS.get(domain)
    if allowed_svcs is not None and service not in allowed_svcs:
        return {"ok": False, "error": f"Unsupported service {service!r} for domain {domain!r}."}

    if not targets:
        return {"ok": False, "error": f"Action {action!r} requires at least one entity_id target."}
    if domain == "climate" and "hvac_mode" in payload and str(payload["hvac_mode"]) not in _HVAC_MODES:
        return {
            "ok": False,
            "error": f"Invalid hvac_mode {payload['hvac_mode']!r} for {action!r}; expected one of {', '.join(_HVAC_MODES)}.",
        }

    updated: list[dict[str, Any]] = []
    for eid in targets:
        ent = home.entities.get(eid)
        if ent is None:
            return {"ok": False, "error": f"Entity {eid!r} does not exist in home."}
        if domain != "homeassistant" and ent.domain != domain:
            return {
                "ok": False,
                "error": f"Domain mismatch: cannot call {action!r} on entity {eid!r} (domain {ent.domain!r}).",
            }
        if domain == "homeassistant" and ent.domain not in _TOGGLE_DOMAINS:
            return {
                "ok": False,
                "error": f"Entity {eid!r} (domain {ent.domain!r}) cannot be toggled by homeassistant.{service}.",
            }

        prev = ent.state
        new_state = _compute_next_state(ent, domain, service, payload)
        ent.state = new_state
        for k, v in payload.items():
            if k != "entity_id":
                ent.attributes[k] = v
        updated.append({"entity_id": eid, "from": prev, "to": new_state})

    return {"ok": True, "action": f"{domain}.{service}", "updated": updated}


def _compute_next_state(ent: EntityState, domain: str, service: str, payload: dict[str, Any]) -> str:
    if service == "turn_on":
        if ent.domain == "climate":
            return "heat"
        return "open" if ent.domain == "cover" else "on"
    if service == "turn_off":
        return "closed" if ent.domain == "cover" else "off"
    if service == "toggle":
        if ent.domain == "cover":
            return "closed" if ent.state == "open" else "open"
        return "off" if ent.state == "on" else "on"
    if domain == "climate":
        if service == "set_hvac_mode" and "hvac_mode" in payload:
            return str(payload["hvac_mode"])
        if service == "set_temperature":
            if "hvac_mode" in payload:
                return str(payload["hvac_mode"])
            return ent.state if ent.state != "off" else "heat"
    if domain == "lock":
        return {"lock": "locked", "unlock": "unlocked", "open": "open"}[service]
    if domain == "cover":
        if service == "open_cover":
            return "open"
        if service == "close_cover":
            return "closed"
        if service == "set_cover_position":
            pos = ha_int(payload.get("position", 0), 0)
            return "closed" if pos <= 0 else "open"
        return ent.state
    if domain == "alarm_control_panel":
        return {
            "alarm_arm_home": "armed_home",
            "alarm_arm_away": "armed_away",
            "alarm_arm_night": "armed_night",
            "alarm_disarm": "disarmed",
            "alarm_trigger": "triggered",
        }[service]
    if domain == "vacuum":
        return {"start": "cleaning", "pause": "paused", "stop": "idle", "return_to_base": "docked"}[service]
    if domain == "media_player":
        if service in {"media_play", "play_media"}:
            return "playing"
        if service == "media_pause":
            return "paused"
        if service == "media_stop":
            return "idle"
    if domain == "input_number" and service == "set_value" and "value" in payload:
        return str(payload["value"])
    return ent.state


@dataclass
class _SimContext:
    home: VirtualHome
    initial_clock_sec: int
    initial_weekday_idx: int
    sunrise_sec: int
    sunset_sec: int
    current_t: int = 0
    last_changed: dict[str, int] = field(default_factory=dict)
    heap: list[tuple[int, int, str, Any]] = field(default_factory=list)
    seq_counter: int = 0
    service_calls: list[dict[str, Any]] = field(default_factory=list)
    trace: list[SimTraceEntry] = field(default_factory=list)
    numeric_active: set[tuple[Any, ...]] = field(default_factory=set)
    for_tokens: dict[tuple[Any, ...], int] = field(default_factory=dict)
    auto_gen: dict[int, int] = field(default_factory=dict)
    auto_active: dict[int, int] = field(default_factory=dict)
    auto_queues: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    waiters: dict[tuple[int, int], list[dict[str, Any]]] = field(default_factory=dict)

    def push(self, at_sec: int, kind: str, payload: Any) -> None:
        self.seq_counter += 1
        heapq.heappush(self.heap, (at_sec, self.seq_counter, kind, payload))

    def clock_seconds(self) -> int:
        return (self.initial_clock_sec + self.current_t) % 86400

    def weekday(self, at_sec: int | None = None) -> str:
        days_elapsed = (self.initial_clock_sec + (self.current_t if at_sec is None else at_sec)) // 86400
        return WEEKDAYS[(self.initial_weekday_idx + days_elapsed) % 7]


def _render_template(
    expr: Any, ctx: _SimContext, trigger_ctx: dict[str, Any] | None, local_vars: dict[str, Any]
) -> Any:
    if not isinstance(expr, str) or ("{{" not in expr and "{%" not in expr):
        return expr
    try:
        return render_ha_template(
            expr,
            ctx.home,
            clock_sec=ctx.clock_seconds(),
            weekday=ctx.weekday(),
            variables={"trigger": trigger_ctx or {}, **local_vars},
            strict_numbers=False,
        )
    except Exception:
        return ""


def _resolve_value_or_template(
    val: Any, ctx: _SimContext, trigger_ctx: dict[str, Any] | None, local_vars: dict[str, Any]
) -> Any:
    if isinstance(val, str):
        return _render_template(val, ctx, trigger_ctx, local_vars)
    if isinstance(val, dict):
        return {k: _resolve_value_or_template(v, ctx, trigger_ctx, local_vars) for k, v in val.items()}
    if isinstance(val, list):
        return [_resolve_value_or_template(v, ctx, trigger_ctx, local_vars) for v in val]
    return val


def _eval_variables_block(
    variables: Any, ctx: _SimContext, trigger_ctx: dict[str, Any] | None, base_vars: dict[str, Any]
) -> dict[str, Any]:
    out = dict(base_vars)
    if not isinstance(variables, dict):
        return out
    for k, v in variables.items():
        out[k] = _resolve_value_or_template(v, ctx, trigger_ctx, out)
    return out


def _resolve_numeric_bound(bound: Any, ctx: _SimContext) -> float | None:
    """Resolve a numeric literal or entity ID (`input_number.*`, `number.*`, `sensor.*`) to float."""
    if bound is None:
        return None
    if isinstance(bound, (int, float)) and not isinstance(bound, bool):
        return float(bound)
    text = str(bound).strip()
    try:
        return float(text)
    except ValueError:
        pass
    if "." in text:
        ent = ctx.home.entities.get(text)
        if ent is not None:
            try:
                return float(ent.state)
            except (TypeError, ValueError):
                return None
    return None


def _service_data_matches(expected: dict[str, Any] | None, actual: dict[str, Any] | None) -> bool:
    if not expected:
        return True
    act = actual or {}
    for k, exp_v in expected.items():
        if k not in act:
            return False
        act_v = act[k]
        try:
            if abs(float(exp_v) - float(act_v)) < 1e-6:
                continue
        except (TypeError, ValueError):
            pass
        if str(act_v) != str(exp_v):
            return False
    return True


def _parse_signed_offset_seconds(val: Any) -> int:
    """Parse a signed duration offset (e.g. '-00:30:00', '+00:15:00', -1800, or dict)."""
    if val is None:
        return 0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(round(val))
    if isinstance(val, str):
        text = val.strip()
        sign = -1 if text.startswith("-") else 1
        unsigned = text.lstrip("+-").strip()
        return sign * parse_duration_seconds(unsigned)
    if isinstance(val, dict):
        return parse_duration_seconds(val)
    raise ValueError(f"Invalid signed offset specification: {val!r}")


def _eval_condition(
    cond: Any, ctx: _SimContext, trigger_ctx: dict[str, Any] | None, local_vars: dict[str, Any]
) -> bool:
    if isinstance(cond, str):
        rendered = _render_template(cond, ctx, trigger_ctx, local_vars)
        return str(rendered).lower() in {"true", "1", "yes", "on"}
    if not isinstance(cond, dict):
        return False

    kind = cond.get("condition")
    if kind is None:
        shorthand = [key for key in ("and", "or", "not") if key in cond]
        if len(shorthand) == 1:
            kind = shorthand[0]
            cond = {"condition": kind, "conditions": cond[kind]}
    if kind == "and":
        return all(_eval_condition(c, ctx, trigger_ctx, local_vars) for c in _as_list(cond.get("conditions", [])))
    if kind == "or":
        return any(_eval_condition(c, ctx, trigger_ctx, local_vars) for c in _as_list(cond.get("conditions", [])))
    if kind == "not":
        return not any(_eval_condition(c, ctx, trigger_ctx, local_vars) for c in _as_list(cond.get("conditions", [])))

    if kind == "trigger":
        expected_ids = {str(x) for x in _as_list(cond.get("id"))}
        return (trigger_ctx or {}).get("id") in expected_ids

    if kind == "state":
        entities = [str(e) for e in entity_ids(cond.get("entity_id"))]
        allowed = {str(s) for s in _as_list(cond.get("state"))}
        for_sec = parse_duration_seconds(cond.get("for"))
        match_mode = str(cond.get("match", "all"))
        checks: list[bool] = []
        for eid in entities:
            ent = ctx.home.entities.get(eid)
            cur_state = ent.state if ent is not None else (ctx.home.sun_state if eid == "sun.sun" else None)
            ok = cur_state is not None and cur_state in allowed
            if ok and for_sec > 0:
                ok = (ctx.current_t - ctx.last_changed.get(eid, 0)) >= for_sec
            checks.append(ok)
        return all(checks) if match_mode == "all" else any(checks)

    if kind == "numeric_state":
        entities = [str(e) for e in entity_ids(cond.get("entity_id"))]
        above = cond.get("above")
        below = cond.get("below")
        vt = cond.get("value_template")
        above_val = _resolve_numeric_bound(above, ctx) if above is not None else None
        below_val = _resolve_numeric_bound(below, ctx) if below is not None else None
        if (above is not None and above_val is None) or (below is not None and below_val is None):
            return False
        for eid in entities:
            ent = ctx.home.entities.get(eid)
            if ent is None:
                return False
            raw_val: Any = ent.state
            if isinstance(vt, str):
                raw_val = _render_template(vt, ctx, trigger_ctx, {**local_vars, "state": ent.state})
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                return False
            if above_val is not None and not (num > above_val):
                return False
            if below_val is not None and not (num < below_val):
                return False
        return True

    if kind == "time":
        if "weekday" in cond:
            allowed_days = {str(d).lower()[:3] for d in _as_list(cond["weekday"])}
            if ctx.weekday() not in allowed_days:
                return False
        clock = ctx.clock_seconds()
        after_s = parse_clock_seconds(cond["after"]) if "after" in cond else None
        before_s = parse_clock_seconds(cond["before"]) if "before" in cond else None
        if after_s is not None and before_s is not None:
            if after_s <= before_s:
                return after_s <= clock < before_s
            return clock >= after_s or clock < before_s  # midnight wraparound
        if after_s is not None:
            return clock >= after_s
        if before_s is not None:
            return clock < before_s
        return True

    if kind == "sun":
        # HA compares the clock with today's sunrise/sunset and ANDs `after` and `before`, except that
        # `after: sunset` with `before: sunrise` means before sunrise OR after sunset.
        clock = ctx.clock_seconds()
        events = {"sunrise": ctx.sunrise_sec, "sunset": ctx.sunset_sec}
        after, before = cond.get("after"), cond.get("before")
        after_ok = after not in events or clock >= events[after] + _parse_signed_offset_seconds(
            cond.get("after_offset")
        )
        before_ok = before not in events or clock < events[before] + _parse_signed_offset_seconds(
            cond.get("before_offset")
        )
        if after == "sunset" and before == "sunrise":
            return after_ok or before_ok
        return after_ok and before_ok

    if kind == "template":
        vt = cond.get("value_template", "")
        rendered = _render_template(vt, ctx, trigger_ctx, local_vars)
        return str(rendered).lower() in {"true", "1", "yes", "on"}

    return False


def _eval_conditions(
    conditions: Any, ctx: _SimContext, trigger_ctx: dict[str, Any] | None, local_vars: dict[str, Any]
) -> bool:
    cond_list = _as_list(conditions)
    if not cond_list:
        return True
    return all(_eval_condition(c, ctx, trigger_ctx, local_vars) for c in cond_list)


def _state_filter_misses(trig: dict[str, Any], key: str, state: str) -> bool:
    """True when the trigger's `from`/`to` excludes `state`; `"*"` is HA's MATCH_ALL."""
    if key not in trig:
        return False
    allowed = [str(x) for x in _as_list(trig[key])]
    return "*" not in allowed and state not in allowed


def _match_state_trigger_transition(trig: dict[str, Any], old_state: str, new_state: str) -> bool:
    filters = [str(x) for key in ("from", "to") for x in _as_list(trig.get(key))]
    match_all = all(f == "*" for f in filters)
    if "attribute" not in trig and old_state == new_state and not match_all:
        return False
    if _state_filter_misses(trig, "from", old_state) or _state_filter_misses(trig, "to", new_state):
        return False
    if "not_from" in trig and old_state in [str(x) for x in _as_list(trig["not_from"])]:
        return False
    return not ("not_to" in trig and new_state in [str(x) for x in _as_list(trig["not_to"])])


def _numeric_matches(trig: dict[str, Any], ent: EntityState, ctx: _SimContext) -> bool:
    vt = trig.get("value_template")
    raw_val: Any = ent.state
    if isinstance(vt, str):
        raw_val = _render_template(vt, ctx, None, {"state": ent.state})
    try:
        num = float(raw_val)
    except (TypeError, ValueError):
        return False
    if "above" in trig and trig["above"] is not None:
        above_val = _resolve_numeric_bound(trig["above"], ctx)
        if above_val is None or not (num > above_val):
            return False
    if "below" in trig and trig["below"] is not None:
        below_val = _resolve_numeric_bound(trig["below"], ctx)
        if below_val is None or not (num < below_val):
            return False
    return True


def _normalize_purpose_trigger(trig: dict[str, Any], ctx: _SimContext | None = None) -> tuple[dict[str, Any], bool]:
    kind = str(trig.get("trigger", trig.get("platform", "")))
    if "." not in kind:
        return trig, False
    domain, evt_name = kind.split(".", 1)
    from_s, to_s = _PURPOSE_TRIGGER_STATES.get(evt_name, (None, None))
    if to_s is None:
        return trig, False
    targets = _extract_target_entities(trig)
    spec = _PURPOSE_TRIGGER_SPECS.get((domain, evt_name))
    if ctx is not None and spec is not None:
        allowed_domains, req_dc = spec
        filtered: list[str] = []
        for eid in targets:
            ent = ctx.home.entities.get(eid)
            ent_dom = eid.split(".", 1)[0] if "." in eid else ""
            if ent is None or ent_dom not in allowed_domains:
                continue
            if req_dc is not None and ent.attributes.get("device_class") != req_dc:
                continue
            filtered.append(eid)
        targets = filtered
    norm = dict(trig)
    norm["trigger"] = "state"
    norm["entity_id"] = targets
    norm["to"] = to_s
    if from_s is not None and "from" not in norm:
        norm["from"] = from_s
    return norm, True


def _seed_initial_numeric_state(automations: list[dict[str, Any]], ctx: _SimContext) -> None:
    for aidx, auto in enumerate(automations):
        for tidx, raw_trig in enumerate(_as_list(auto.get("triggers", auto.get("trigger")))):
            if not isinstance(raw_trig, dict):
                continue
            kind = raw_trig.get("trigger", raw_trig.get("platform"))
            if kind == "numeric_state":
                for eid in [str(e) for e in entity_ids(raw_trig.get("entity_id"))]:
                    ent = ctx.home.entities.get(eid)
                    if ent is not None and _numeric_matches(raw_trig, ent, ctx):
                        ctx.numeric_active.add((aidx, tidx, eid))


def _schedule_time_triggers(automations: list[dict[str, Any]], ctx: _SimContext, duration_sec: int) -> None:
    for aidx, auto in enumerate(automations):
        for tidx, raw_trig in enumerate(_as_list(auto.get("triggers", auto.get("trigger")))):
            if not isinstance(raw_trig, dict):
                continue
            kind = raw_trig.get("trigger", raw_trig.get("platform"))
            if kind != "time":
                continue
            days = {str(d).lower()[:3] for d in _as_list(raw_trig.get("weekday"))}
            for at_val in _as_list(raw_trig.get("at")):
                target_sec = parse_clock_seconds(str(at_val))
                offset = (target_sec - ctx.initial_clock_sec) % 86400
                while offset <= duration_sec:
                    if days and ctx.weekday(offset) not in days:
                        offset += 86400
                        continue
                    ctx.push(
                        offset,
                        "time_trigger",
                        (aidx, tidx, {"id": str(raw_trig.get("id", tidx)), "platform": "time", "now": str(at_val)}),
                    )
                    offset += 86400


def _schedule_sun_triggers(
    automations: list[dict[str, Any]],
    ctx: _SimContext,
    case: TimelineCase,
    duration_sec: int,
) -> None:
    """Schedule clock-aligned sun triggers (legacy `sun` with offset and 2026 `sun.sunrise`/`sun.sunset`)."""
    explicit_sun_events = {
        ev.sun_state for ev in case.events if ev.event_type == "sun" and ev.sun_state in {"sunrise", "sunset"}
    }
    sunrise_sec = parse_clock_seconds(case.sunrise_clock)
    sunset_sec = parse_clock_seconds(case.sunset_clock)

    for aidx, auto in enumerate(automations):
        for tidx, raw_trig in enumerate(_as_list(auto.get("triggers", auto.get("trigger")))):
            if not isinstance(raw_trig, dict):
                continue
            kind = raw_trig.get("trigger", raw_trig.get("platform"))
            sun_event: str | None = None
            signed_offset = 0

            if kind == "sun":
                ev_name = str(raw_trig.get("event", "")).strip().lower()
                if ev_name in {"sunrise", "sunset"}:
                    sun_event = ev_name
                    signed_offset = _parse_signed_offset_seconds(raw_trig.get("offset"))
            elif kind in {"sun.sunrise", "sun.sunset"}:
                sun_event = kind.split(".", 1)[1]
                opts = raw_trig.get("options") if isinstance(raw_trig.get("options"), dict) else {}
                raw_off = opts.get("offset", raw_trig.get("offset"))
                off_type = str(opts.get("offset_type", "after")).strip().lower()
                mag = _parse_signed_offset_seconds(raw_off)
                signed_offset = -abs(mag) if off_type == "before" else mag

            if sun_event is None:
                continue
            # Avoid double-firing when an explicit TimelineEvent handles zero-offset sun event.
            if sun_event in explicit_sun_events and signed_offset == 0:
                continue

            base_sec = sunrise_sec if sun_event == "sunrise" else sunset_sec
            target_sec = (base_sec + signed_offset) % 86400
            fire_offset = (target_sec - ctx.initial_clock_sec) % 86400
            while fire_offset <= duration_sec:
                ctx.push(
                    fire_offset,
                    "time_trigger",
                    (aidx, tidx, {"id": str(raw_trig.get("id", tidx)), "platform": "sun", "event": sun_event}),
                )
                fire_offset += 86400


def _auto_id(auto: dict[str, Any], idx: int) -> str:
    return str(auto.get("id") or auto.get("alias") or f"automation_{idx}")


def _on_trigger_fired(
    aidx: int, automations: list[dict[str, Any]], trigger_ctx: dict[str, Any], ctx: _SimContext
) -> None:
    auto = automations[aidx]
    auto_ent_id = f"automation.{_auto_id(auto, aidx).lower().replace(' ', '_')}"
    ent = ctx.home.entities.get(auto_ent_id)
    if ent is not None and ent.state == "off":
        return

    mode = str(auto.get("mode", "single"))
    max_runs = int(auto.get("max", 10))
    active = ctx.auto_active.get(aidx, 0)

    if mode == "single" and active > 0:
        return
    if mode == "restart" and active > 0:
        ctx.auto_gen[aidx] = ctx.auto_gen.get(aidx, 0) + 1
        ctx.auto_active[aidx] = 0
        ctx.waiters.pop((aidx, ctx.auto_gen[aidx] - 1), None)
    elif mode == "queued" and active > 0:
        queue = ctx.auto_queues.setdefault(aidx, [])
        if len(queue) < max_runs:
            queue.append(trigger_ctx)
        return
    elif mode == "parallel" and active >= max_runs:
        return

    _start_automation_run(aidx, automations, trigger_ctx, ctx)


def _start_automation_run(
    aidx: int, automations: list[dict[str, Any]], trigger_ctx: dict[str, Any], ctx: _SimContext
) -> None:
    auto = automations[aidx]
    local_vars = _eval_variables_block(auto.get("trigger_variables"), ctx, trigger_ctx, {})
    local_vars = _eval_variables_block(auto.get("variables"), ctx, trigger_ctx, local_vars)

    conditions = auto.get("conditions", auto.get("condition"))
    if not _eval_conditions(conditions, ctx, trigger_ctx, local_vars):
        return

    actions = _as_list(auto.get("actions", auto.get("action")))
    if not actions:
        return

    ctx.auto_active[aidx] = ctx.auto_active.get(aidx, 0) + 1
    gen = ctx.auto_gen.get(aidx, 0)
    run_state = {
        "aidx": aidx,
        "gen": gen,
        "frames": [(actions, 0)],
        "trigger": trigger_ctx,
        "vars": local_vars,
    }
    _advance_run(run_state, automations, ctx)


def _finish_run(run_state: dict[str, Any], automations: list[dict[str, Any]], ctx: _SimContext) -> None:
    aidx = run_state["aidx"]
    if run_state["gen"] != ctx.auto_gen.get(aidx, 0):
        return
    ctx.auto_active[aidx] = max(0, ctx.auto_active.get(aidx, 1) - 1)
    queue = ctx.auto_queues.get(aidx)
    if queue and ctx.auto_active[aidx] == 0:
        next_trig = queue.pop(0)
        _start_automation_run(aidx, automations, next_trig, ctx)


def _advance_run(run_state: dict[str, Any], automations: list[dict[str, Any]], ctx: _SimContext) -> None:
    aidx = run_state["aidx"]
    gen = run_state["gen"]
    trigger_ctx = run_state["trigger"]
    vars_ctx = run_state["vars"]
    frames: list[tuple[list[Any], int]] = run_state["frames"]
    auto = automations[aidx]
    aid = _auto_id(auto, aidx)

    while frames:
        if gen != ctx.auto_gen.get(aidx, 0):
            return
        steps, idx = frames[-1]
        if idx >= len(steps):
            frames.pop()
            continue
        frames[-1] = (steps, idx + 1)
        step = steps[idx]
        if not isinstance(step, dict):
            continue

        if "variables" in step:
            vars_ctx = _eval_variables_block(step["variables"], ctx, trigger_ctx, vars_ctx)
            run_state["vars"] = vars_ctx
            continue

        if "stop" in step:
            frames.clear()
            break

        if "delay" in step:
            delay_s = parse_duration_seconds(_resolve_value_or_template(step["delay"], ctx, trigger_ctx, vars_ctx))
            if delay_s > 0:
                ctx.push(ctx.current_t + delay_s, "resume_run", (aidx, gen, run_state))
                return
            continue

        if "wait_for_trigger" in step:
            wait_trigs = _as_list(step["wait_for_trigger"])
            timeout_s = parse_duration_seconds(step.get("timeout"))
            continue_on_timeout = bool(step.get("continue_on_timeout", True))
            waiter_id = ctx.seq_counter + 1
            waiter = {
                "id": waiter_id,
                "triggers": wait_trigs,
                "run_state": run_state,
                "continue_on_timeout": continue_on_timeout,
                "resolved": False,
            }
            ctx.waiters.setdefault((aidx, gen), []).append(waiter)
            if timeout_s > 0:
                ctx.push(ctx.current_t + timeout_s, "wait_timeout", (aidx, gen, waiter))
            return

        cond_kind = step.get("condition")
        if isinstance(cond_kind, str) and "action" not in step and "service" not in step:
            if not _eval_condition(step, ctx, trigger_ctx, vars_ctx):
                frames.pop()
                continue
            continue

        if "if" in step:
            branch = (
                step.get("then", [])
                if _eval_conditions(step["if"], ctx, trigger_ctx, vars_ctx)
                else step.get("else", [])
            )
            sub = _as_list(branch)
            if sub:
                frames.append((sub, 0))
            continue

        if "choose" in step:
            picked = False
            for opt in _as_list(step["choose"]):
                if isinstance(opt, dict) and _eval_conditions(opt.get("conditions", []), ctx, trigger_ctx, vars_ctx):
                    sub = _as_list(opt.get("sequence", []))
                    if sub:
                        frames.append((sub, 0))
                    picked = True
                    break
            if not picked and "default" in step:
                sub = _as_list(step["default"])
                if sub:
                    frames.append((sub, 0))
            continue

        if "sequence" in step:
            sub = _as_list(step["sequence"])
            if sub:
                frames.append((sub, 0))
            continue

        action_name = step.get("action", step.get("service"))
        if isinstance(action_name, str):
            raw_data = step.get("data", step.get("service_data"))
            resolved_data = (
                _resolve_value_or_template(raw_data, ctx, trigger_ctx, vars_ctx) if isinstance(raw_data, dict) else {}
            )
            targets = _extract_target_entities(step, resolved_data)
            resolved_targets = [str(_resolve_value_or_template(t, ctx, trigger_ctx, vars_ctx)) for t in targets]
            res = apply_service_call(ctx.home, action_name, resolved_targets, resolved_data)
            ctx.service_calls.append(
                {
                    "at_seconds": ctx.current_t,
                    "automation_id": aid,
                    "action": action_name,
                    "entity_ids": resolved_targets,
                    "data": resolved_data,
                    "ok": res.get("ok", False),
                }
            )
            ctx.trace.append(
                SimTraceEntry(
                    at_seconds=ctx.current_t,
                    automation_id=aid,
                    trigger_id=trigger_ctx.get("id") if trigger_ctx else None,
                    action=action_name,
                    target=",".join(resolved_targets) if resolved_targets else None,
                    detail="ok" if res.get("ok") else str(res.get("error", "error")),
                )
            )
            for item in res.get("updated", []):
                eid = item["entity_id"]
                if item["from"] != item["to"]:
                    ctx.push(ctx.current_t, "entity_transition", (eid, item["from"], item["to"]))

    _finish_run(run_state, automations, ctx)


def _resolve_waiter(waiter: dict[str, Any], hit_ctx: dict[str, Any], aidx: int, gen: int, ctx: _SimContext) -> None:
    waiter["resolved"] = True
    rs = waiter["run_state"]
    rs["vars"]["wait"] = {"trigger": hit_ctx, "remaining": 1}
    ctx.push(ctx.current_t, "resume_run", (aidx, gen, rs))


def _process_entity_transition(
    eid: str, old_state: str, new_state: str, automations: list[dict[str, Any]], ctx: _SimContext
) -> None:
    if old_state != new_state:
        ctx.last_changed[eid] = ctx.current_t

    # 1. Check active wait_for_trigger waiters first.
    for (aidx, gen), waiters in list(ctx.waiters.items()):
        if gen != ctx.auto_gen.get(aidx, 0):
            continue
        remaining_waiters: list[dict[str, Any]] = []
        for waiter in waiters:
            if waiter["resolved"]:
                continue
            hit_ctx: dict[str, Any] | None = None
            for idx, raw_trig in enumerate(waiter["triggers"]):
                if not isinstance(raw_trig, dict):
                    continue
                trig, _ = _normalize_purpose_trigger(raw_trig, ctx)
                wait_kind = trig.get("trigger", trig.get("platform"))
                watches = eid in [str(x) for x in entity_ids(trig.get("entity_id"))]
                ent = ctx.home.entities.get(eid)
                if watches and (
                    (wait_kind == "state" and _match_state_trigger_transition(trig, old_state, new_state))
                    or (
                        wait_kind == "numeric_state"
                        and ent is not None
                        and _numeric_matches(trig, ent, ctx)
                        and not _numeric_matches(trig, ent.model_copy(update={"state": old_state}), ctx)
                    )
                ):
                    trig_hit = {
                        "id": str(trig.get("id", idx)),
                        "entity_id": eid,
                        "from_state": {"state": old_state},
                        "to_state": {"state": new_state},
                    }
                    for_sec = parse_duration_seconds(trig.get("for"))
                    if for_sec <= 0:
                        hit_ctx = trig_hit
                        break
                    # A `for:` wait resolves only if nothing changes the entity before the hold elapses.
                    key = ("wait", waiter["id"], idx, eid)
                    tok = ctx.for_tokens.get(key, 0) + 1
                    ctx.for_tokens[key] = tok
                    ctx.push(ctx.current_t + for_sec, "wait_for_fire", (aidx, gen, waiter, key, tok, trig_hit))
                elif watches and old_state != new_state and ("wait", waiter["id"], idx, eid) in ctx.for_tokens:
                    ctx.for_tokens[("wait", waiter["id"], idx, eid)] += 1
            if hit_ctx is not None:
                _resolve_waiter(waiter, hit_ctx, aidx, gen, ctx)
            else:
                remaining_waiters.append(waiter)
        if remaining_waiters:
            ctx.waiters[(aidx, gen)] = remaining_waiters
        else:
            ctx.waiters.pop((aidx, gen), None)

    # 2. Check all automation triggers.
    for aidx, auto in enumerate(automations):
        if "use_blueprint" in auto:
            continue
        for tidx, raw_trig in enumerate(_as_list(auto.get("triggers", auto.get("trigger")))):
            if not isinstance(raw_trig, dict):
                continue
            trig, _ = _normalize_purpose_trigger(raw_trig, ctx)
            kind = trig.get("trigger", trig.get("platform"))
            trig_id = str(trig.get("id", tidx))
            t_entities = [str(e) for e in entity_ids(trig.get("entity_id"))]

            if kind == "state" and eid in t_entities:
                for_sec = parse_duration_seconds(trig.get("for"))
                key = (aidx, tidx, eid)
                trig_ctx = {
                    "id": trig_id,
                    "platform": "state",
                    "entity_id": eid,
                    "from_state": {"state": old_state},
                    "to_state": {"state": new_state},
                }
                if _match_state_trigger_transition(trig, old_state, new_state):
                    if for_sec > 0:
                        tok = ctx.for_tokens.get(key, 0) + 1
                        ctx.for_tokens[key] = tok
                        ctx.push(ctx.current_t + for_sec, "for_fire", (aidx, key, tok, trig_ctx))
                    else:
                        _on_trigger_fired(aidx, automations, trig_ctx, ctx)
                elif key in ctx.for_tokens and new_state != old_state:
                    ctx.for_tokens[key] = ctx.for_tokens[key] + 1

            elif kind == "numeric_state" and eid in t_entities:
                ent = ctx.home.entities.get(eid)
                if ent is None:
                    continue
                key = (aidx, tidx, eid)
                was_active = key in ctx.numeric_active
                now_active = _numeric_matches(trig, ent, ctx)
                for_sec = parse_duration_seconds(trig.get("for"))
                if now_active and not was_active:
                    ctx.numeric_active.add(key)
                    trig_ctx = {
                        "id": trig_id,
                        "platform": "numeric_state",
                        "entity_id": eid,
                        "from_state": {"state": old_state},
                        "to_state": {"state": new_state},
                    }
                    if for_sec > 0:
                        tok = ctx.for_tokens.get(key, 0) + 1
                        ctx.for_tokens[key] = tok
                        ctx.push(ctx.current_t + for_sec, "for_fire", (aidx, key, tok, trig_ctx))
                    else:
                        _on_trigger_fired(aidx, automations, trig_ctx, ctx)
                elif not now_active and was_active:
                    ctx.numeric_active.discard(key)
                    if key in ctx.for_tokens:
                        ctx.for_tokens[key] = ctx.for_tokens[key] + 1


def _simulate_single_case(
    automations: list[dict[str, Any]], base_home: VirtualHome, case: TimelineCase
) -> SimCaseResult:
    home = base_home.clone()
    home.sun_state = case.sun_state
    home.weekday = case.weekday.lower()[:3]
    for eid, st in case.initial_states.items():
        if eid in home.entities:
            home.entities[eid].state = str(st)

    weekday_idx = WEEKDAYS.index(home.weekday) if home.weekday in WEEKDAYS else 0
    ctx = _SimContext(
        home=home,
        initial_clock_sec=parse_clock_seconds(case.initial_clock),
        initial_weekday_idx=weekday_idx,
        sunrise_sec=parse_clock_seconds(case.sunrise_clock),
        sunset_sec=parse_clock_seconds(case.sunset_clock),
        last_changed=dict.fromkeys(home.entities, 0),
    )
    _seed_initial_numeric_state(automations, ctx)
    _schedule_time_triggers(automations, ctx, case.duration_seconds)
    _schedule_sun_triggers(automations, ctx, case, case.duration_seconds)

    for ev in case.events:
        if ev.at_seconds <= case.duration_seconds:
            ctx.push(ev.at_seconds, "timeline_event", ev)

    while ctx.heap:
        t, _seq, kind, payload = heapq.heappop(ctx.heap)
        if t > case.duration_seconds:
            break
        ctx.current_t = t

        if kind == "timeline_event":
            ev: TimelineEvent = payload
            if ev.event_type == "sun" and ev.sun_state:
                ctx.home.sun_state = ev.sun_state
                for aidx, auto in enumerate(automations):
                    for tidx, raw_trig in enumerate(_as_list(auto.get("triggers", auto.get("trigger")))):
                        if not isinstance(raw_trig, dict):
                            continue
                        if (
                            raw_trig.get("trigger", raw_trig.get("platform")) == "sun"
                            and raw_trig.get("event") == ev.sun_state
                        ):
                            _on_trigger_fired(
                                aidx,
                                automations,
                                {"id": str(raw_trig.get("id", tidx)), "platform": "sun", "event": ev.sun_state},
                                ctx,
                            )
            elif ev.event_type == "clock" and ev.clock_time:
                ctx.initial_clock_sec = (parse_clock_seconds(ev.clock_time) - ctx.current_t) % 86400
            elif ev.event_type == "state" and ev.entity_id and ev.entity_id in ctx.home.entities:
                ent = ctx.home.entities[ev.entity_id]
                old_state = ent.state
                if ev.to_state is not None:
                    ent.state = str(ev.to_state)
                if ev.attributes:
                    ent.attributes.update(ev.attributes)
                _process_entity_transition(ev.entity_id, old_state, ent.state, automations, ctx)

        elif kind == "entity_transition":
            eid, old_s, new_s = payload
            _process_entity_transition(eid, old_s, new_s, automations, ctx)

        elif kind == "for_fire":
            aidx, key, tok, trig_ctx = payload
            if ctx.for_tokens.get(key) == tok:
                _on_trigger_fired(aidx, automations, trig_ctx, ctx)

        elif kind == "wait_for_fire":
            aidx, gen, waiter, key, tok, hit_ctx = payload
            if gen == ctx.auto_gen.get(aidx, 0) and not waiter["resolved"] and ctx.for_tokens.get(key) == tok:
                _resolve_waiter(waiter, hit_ctx, aidx, gen, ctx)

        elif kind == "time_trigger":
            aidx, _tidx, trig_ctx = payload
            _on_trigger_fired(aidx, automations, trig_ctx, ctx)

        elif kind == "resume_run":
            aidx, gen, run_state = payload
            if gen == ctx.auto_gen.get(aidx, 0):
                _advance_run(run_state, automations, ctx)

        elif kind == "wait_timeout":
            aidx, gen, waiter = payload
            if gen == ctx.auto_gen.get(aidx, 0) and not waiter["resolved"]:
                waiter["resolved"] = True
                if waiter["continue_on_timeout"]:
                    rs = waiter["run_state"]
                    rs["vars"]["wait"] = {"trigger": None, "remaining": 0}
                    _advance_run(rs, automations, ctx)
                else:
                    _finish_run(waiter["run_state"], automations, ctx)

    failures: list[str] = []
    final_states = {eid: ent.state for eid, ent in ctx.home.entities.items()}
    for eid, exp in case.expect_states.items():
        actual = final_states.get(eid)
        if actual != str(exp):
            failures.append(f"Expected {eid}={exp!r}, got {actual!r}.")

    for exp_svc in case.expect_services:
        matched = any(
            call["action"] == exp_svc.get("action")
            and (not exp_svc.get("entity_id") or exp_svc["entity_id"] in call["entity_ids"])
            and _service_data_matches(exp_svc.get("data"), call.get("data"))
            for call in ctx.service_calls
        )
        if not matched:
            failures.append(f"Expected service call {exp_svc!r} did not occur.")

    for forb_svc in case.forbid_services:
        matched = any(
            call["action"] == forb_svc.get("action")
            and (not forb_svc.get("entity_id") or forb_svc["entity_id"] in call["entity_ids"])
            for call in ctx.service_calls
        )
        if matched:
            failures.append(f"Forbidden service call {forb_svc!r} occurred.")

    return SimCaseResult(
        name=case.name,
        passed=not failures,
        failures=failures,
        final_states=final_states,
        service_calls=ctx.service_calls,
        trace=ctx.trace,
    )


def _classify_case_type(case: TimelineCase, base_home: VirtualHome) -> str:
    """Classify a timeline case as 'positive' (expects action) or 'negative' (must stay idle/safe)."""
    if case.case_type is not None:
        return case.case_type
    if case.forbid_services and not case.expect_services:
        return "negative"
    if not case.expect_services and case.expect_states:
        unchanged = all(
            case.initial_states.get(eid, base_home.entities[eid].state if eid in base_home.entities else None)
            == str(exp)
            for eid, exp in case.expect_states.items()
        )
        if unchanged:
            return "negative"
    return "positive"


def simulate_automations(
    automations_or_yaml: str | list[dict[str, Any]],
    home: VirtualHome | dict[str, Any],
    timelines: list[TimelineCase],
) -> SimResult:
    """Deterministically simulate Home Assistant automations over discrete timelines (<10 ms)."""
    t0 = time.perf_counter()
    vh = home if isinstance(home, VirtualHome) else VirtualHome.model_validate(home)

    if isinstance(automations_or_yaml, str):
        parsed = yaml_safe_list(automations_or_yaml)
    else:
        parsed = copy.deepcopy(automations_or_yaml)

    case_results = [_simulate_single_case(parsed, vh, case) for case in timelines]
    passed_count = sum(1 for r in case_results if r.passed)
    total = len(case_results)

    pos_results = [
        r for case, r in zip(timelines, case_results, strict=True) if _classify_case_type(case, vh) == "positive"
    ]
    neg_results = [
        r for case, r in zip(timelines, case_results, strict=True) if _classify_case_type(case, vh) == "negative"
    ]
    pos_rate = (sum(1 for r in pos_results if r.passed) / len(pos_results)) if pos_results else 1.0
    neg_rate = (sum(1 for r in neg_results if r.passed) / len(neg_results)) if neg_results else 1.0
    # Each failed negative case also halves the score, so a trigger that fires on everything cannot bank idle cases.
    neg_factor = min(neg_rate, 0.5 ** sum(1 for r in neg_results if not r.passed))
    mult_score = round(pos_rate * neg_factor, 4)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SimResult(
        passed=(passed_count == total),
        pass_rate=(passed_count / total) if total else 1.0,
        positive_pass_rate=round(pos_rate, 4),
        negative_pass_rate=round(neg_rate, 4),
        multiplicative_score=mult_score,
        case_results=case_results,
        elapsed_ms=round(elapsed_ms, 3),
    )


def yaml_safe_list(yaml_text: str) -> list[dict[str, Any]]:
    data = load_ha_yaml(yaml_text)
    if isinstance(data, dict):
        data = data["automation"] if "automation" in data and isinstance(data["automation"], (list, dict)) else [data]
    return [x for x in (data or []) if isinstance(x, dict)]


def _canonicalize_automation(auto: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(auto)
    for plural, singular in (("triggers", "trigger"), ("conditions", "condition"), ("actions", "action")):
        if singular in out and plural not in out:
            out[plural] = out.pop(singular)
    out.pop("description", None)
    return out


def _first_difference(expected: Any, actual: Any, path: str) -> str | None:
    """Return the first path where `actual` differs from `expected`, with both values; None when equal."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in [*expected, *(k for k in actual if k not in expected)]:
            if key not in actual:
                return f"{path}.{key}: missing (expected {expected[key]!r})"
            if key not in expected:
                return f"{path}.{key}: unexpected key (got {actual[key]!r})"
            diff = _first_difference(expected[key], actual[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        for idx, (exp_item, act_item) in enumerate(zip(expected, actual, strict=False)):
            diff = _first_difference(exp_item, act_item, f"{path}[{idx}]")
            if diff:
                return diff
        if len(expected) != len(actual):
            return f"{path}: expected {len(expected)} items, got {len(actual)}"
        return None
    if expected == actual and isinstance(expected, bool) == isinstance(actual, bool):
        return None
    hint = ""
    if isinstance(actual, bool) and isinstance(expected, str):
        hint = f"; quote it as '{expected}' (YAML reads an unquoted {expected} as {actual})"
    elif isinstance(expected, str) and not isinstance(actual, str):
        hint = f"; quote it as '{expected}'"
    return f"{path}: expected {expected!r}, got {actual!r}{hint}"


def check_sibling_preservation(
    existing_automations: list[dict[str, Any]],
    submitted_automations: list[dict[str, Any]],
    target_ids: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Verify non-targeted existing automations were preserved functionally unchanged."""
    targets = set(target_ids or [])
    by_id: dict[str, dict[str, Any]] = {}
    by_alias: dict[str, dict[str, Any]] = {}
    for item in submitted_automations:
        if "id" in item:
            by_id[str(item["id"])] = _canonicalize_automation(item)
        if "alias" in item:
            by_alias[str(item["alias"])] = _canonicalize_automation(item)

    errors: list[str] = []
    for idx, orig in enumerate(existing_automations):
        oid = str(orig.get("id", ""))
        alias = str(orig.get("alias", ""))
        if (oid and oid in targets) or (alias and alias in targets):
            continue
        match = by_id.get(oid) if oid else None
        if match is None and alias:
            match = by_alias.get(alias)
        if match is None:
            errors.append(f"Sibling automation {oid or alias or f'#{idx}'!r} was deleted.")
            continue
        diff = _first_difference(_canonicalize_automation(orig), match, "")
        if diff:
            errors.append(
                f"Sibling automation {oid or alias or f'#{idx}'!r} was unexpectedly modified at {diff.lstrip('.')}; "
                "copy it unchanged from ha_get_config."
            )
    return not errors, errors
