"""Real Home Assistant cross-verifier: `hass --script check_config` & 300-task Sim-vs-Real-HA agreement."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from .gen_ha_dataset import PATTERN_WEIGHTS, generate_task
from .ha_purpose import snapshot_of
from .ha_services import HA_SERVICES
from .ha_simulator import (
    _DOMAIN_ACTIONS,
    apply_service_call,
    parse_clock_seconds,
    simulate_automations,
    sun_event_clock,
    yaml_safe_list,
)
from .models import SimCaseResult, TaskSpec, TimelineCase, VirtualHome
from .verify_dataset import load_tasks_jsonl

_SUN_CONDITION_MODULES = ("homeassistant.components.sun.condition", "homeassistant.helpers.condition")


def _normalize_automations_yaml(yaml_text: str) -> str:
    data = yaml.safe_load(yaml_text)
    if isinstance(data, dict):
        data = data["automation"] if "automation" in data and isinstance(data["automation"], list) else [data]
    if not isinstance(data, list):
        raise ValueError("Automation YAML must decode to a mapping or list of mappings.")
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=False)


def run_hass_check_config(
    yaml_items: list[tuple[str, str]],
    *,
    hass_bin: str = "hass",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run real `hass --script check_config` against a list of `(task_id, yaml_text)` items."""
    passed = 0
    failures: list[dict[str, str]] = []

    for tid, yml in yaml_items:
        with tempfile.TemporaryDirectory(prefix="hg_checkcfg_") as tmp:
            cfg_dir = Path(tmp)
            try:
                norm_auto = _normalize_automations_yaml(yml)
            except Exception as exc:
                failures.append({"task_id": tid, "error": f"YAML parse/normalize error: {exc}"})
                continue

            (cfg_dir / "configuration.yaml").write_text(
                "homeassistant:\nautomation: !include automations.yaml\n",
                encoding="utf-8",
            )
            (cfg_dir / "automations.yaml").write_text(norm_auto, encoding="utf-8")

            proc = subprocess.run(
                [hass_bin, "--script", "check_config", "-c", str(cfg_dir)],
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                passed += 1
            else:
                msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
                failures.append({"task_id": tid, "error": msg[:800]})

    total = len(yaml_items)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 1.0,
        "failures": failures,
    }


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


def _eval_real_case_pass(
    real_states: dict[str, str],
    real_services: list[dict[str, Any]],
    case: TimelineCase,
) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for eid, exp in case.expect_states.items():
        actual = real_states.get(eid)
        if actual != str(exp):
            failures.append(f"Expected {eid}={exp!r}, got {actual!r}.")
    for exp_svc in case.expect_services:
        matched = any(
            call.get("action") == exp_svc.get("action")
            and (not exp_svc.get("entity_id") or exp_svc["entity_id"] in call.get("entity_ids", []))
            and _service_data_matches(exp_svc.get("data"), call.get("data"))
            for call in real_services
        )
        if not matched:
            failures.append(f"Expected service {exp_svc!r} did not occur.")
    for forb_svc in case.forbid_services:
        matched = any(
            call.get("action") == forb_svc.get("action")
            and (not forb_svc.get("entity_id") or forb_svc["entity_id"] in call.get("entity_ids", []))
            for call in real_services
        )
        if matched:
            failures.append(f"Forbidden service {forb_svc!r} occurred.")
    return not failures, failures


def compare_sim_vs_real_case(
    sim_case: SimCaseResult,
    real_states: dict[str, str],
    real_services: list[dict[str, Any]],
    case: TimelineCase,
) -> dict[str, Any]:
    """Compare one TimelineCase outcome between ha_simulator.py and real Home Assistant Core."""
    real_passed, real_failures = _eval_real_case_pass(real_states, real_services, case)
    checked_entities = sorted(set(case.expect_states) | set(case.initial_states) | set(sim_case.final_states))
    state_diffs: list[dict[str, Any]] = []
    for eid in checked_entities:
        s_val = sim_case.final_states.get(eid)
        r_val = real_states.get(eid)
        if s_val is not None and r_val is not None and s_val != r_val:
            state_diffs.append({"entity_id": eid, "sim": s_val, "real": r_val})

    def _svc_sig(calls: list[dict[str, Any]]) -> list[tuple[str, tuple[str, ...]]]:
        return sorted(
            (str(c.get("action", "")), tuple(sorted(str(e) for e in c.get("entity_ids", [])))) for c in calls
        )

    sim_sig = _svc_sig(sim_case.service_calls)
    real_sig = _svc_sig(real_services)
    service_mismatch = sim_sig != real_sig

    agreed = (sim_case.passed == real_passed) and not state_diffs and not service_mismatch
    return {
        "name": case.name,
        "agreed": agreed,
        "sim_passed": sim_case.passed,
        "real_passed": real_passed,
        "state_diffs": state_diffs,
        "service_mismatch": service_mismatch,
        "sim_services": sim_sig,
        "real_services": real_sig,
        "real_failures": real_failures,
    }


def aggregate_agreement_results(
    case_comparisons: list[dict[str, Any]],
    *,
    min_agreement: float = 0.98,
) -> dict[str, Any]:
    total = len(case_comparisons)
    agreed = sum(1 for c in case_comparisons if c["agreed"])
    rate = round(agreed / total, 4) if total else 1.0

    by_pattern: dict[str, list[bool]] = defaultdict(list)
    mismatches: list[dict[str, Any]] = []
    for c in case_comparisons:
        pat = str(c.get("pattern", "unknown"))
        by_pattern[pat].append(bool(c["agreed"]))
        if not c["agreed"]:
            mismatches.append(c)

    pat_rates = {pat: round(sum(vals) / len(vals), 4) for pat, vals in sorted(by_pattern.items())}
    return {
        "ok": rate >= min_agreement,
        "min_agreement": min_agreement,
        "total_cases": total,
        "agreed_cases": agreed,
        "agreement_rate": rate,
        "by_pattern": pat_rates,
        "mismatches": mismatches[:50],
    }


async def _drain_loop(hass: Any, max_ticks: int = 60) -> None:
    """Let immediately-ready event/automation coroutines settle without blocking on future timers."""
    ticks = 0
    while ticks < max_ticks:
        await asyncio.sleep(0)
        ticks += 1
        if ticks >= 4 and not getattr(hass.loop, "_ready", None):
            break


async def _advance_ha_clock_to(
    hass: Any,
    freezer: Any,
    start_dt: datetime.datetime,
    loop_base: float,
    target_elapsed: float,
) -> None:
    """Advance freeze_time chronologically through due HA TimerHandles up to target_elapsed."""
    min_when = loop_base - 1.0
    max_when = loop_base + target_elapsed + 1e-4

    steps = 0
    while steps < 500:
        scheduled = [
            h
            for h in getattr(hass.loop, "_scheduled", [])
            if not h.cancelled() and getattr(h, "_callback", None) is not None and min_when <= h._when <= max_when
        ]
        if not scheduled:
            break
        nxt = min(scheduled, key=lambda h: h._when)
        due_offset = max(0.0, min(target_elapsed, float(nxt._when - loop_base)))
        freezer.move_to(start_dt + datetime.timedelta(seconds=due_offset))
        cb = nxt._callback
        args = nxt._args or ()
        ctx = nxt._context
        nxt.cancel()
        if cb is not None:
            with contextlib.suppress(Exception):
                ctx.run(cb, *args)
        await _drain_loop(hass)
        steps += 1

    freezer.move_to(start_dt + datetime.timedelta(seconds=target_elapsed))
    await _drain_loop(hass)


async def _run_case_in_real_ha_async(
    automations: list[dict[str, Any]],
    home: VirtualHome,
    case: TimelineCase,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Execute one TimelineCase inside a real in-memory HomeAssistant instance."""
    # Lazy: these optional deps exist only in the real-HA Docker image.
    try:
        from freezegun import freeze_time  # noqa: PLC0415
        from homeassistant import config_entries, loader  # noqa: PLC0415
        from homeassistant.bootstrap import async_load_base_functionality  # noqa: PLC0415
        from homeassistant.components.sun import trigger as ha_sun_trigger  # noqa: PLC0415
        from homeassistant.core import HomeAssistant  # noqa: PLC0415
        from homeassistant.helpers import area_registry, entity_registry  # noqa: PLC0415
        from homeassistant.helpers import event as ha_event  # noqa: PLC0415
        from homeassistant.helpers import sun as ha_sun  # noqa: PLC0415
        from homeassistant.helpers import target as ha_target  # noqa: PLC0415
        from homeassistant.setup import async_setup_component  # noqa: PLC0415
        from homeassistant.util import dt as dt_util  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "Real Home Assistant Core / freezegun packages are not installed in this environment. "
            "Run inside the Docker image built from homeguard_ha/docker/Dockerfile.real_ha."
        ) from exc

    weekday_offsets = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
    clock_s = parse_clock_seconds(case.initial_clock)
    base_day = datetime.date(2026, 12, 7) + datetime.timedelta(days=weekday_offsets.get(case.weekday.lower()[:3], 0))
    start_dt = datetime.datetime.combine(
        base_day,
        datetime.time(clock_s // 3600, (clock_s % 3600) // 60, clock_s % 60),
        tzinfo=datetime.UTC,
    )

    vh = home.clone()
    for eid, st in case.initial_states.items():
        if eid in vh.entities:
            vh.entities[eid].state = str(st)

    with tempfile.TemporaryDirectory(prefix="hg_realha_", ignore_cleanup_errors=True) as tmp:
        cm = freeze_time(start_dt)
        freezer = cm.start()
        orig_utcnow = dt_util.utcnow
        orig_tracker_utcnow = ha_event.time_tracker_utcnow
        orig_astral_helpers = ha_sun.get_astral_event_next
        orig_astral_trigger = ha_sun_trigger.get_astral_event_next
        orig_astral_dates: list[tuple[Any, Any]] = []
        hass: Any = None
        frozen_active = True
        try:
            # freezegun cannot see through these partials of the real clock; HA's own test suite swaps them the same way.
            dt_util.utcnow = lambda: datetime.datetime.now(datetime.UTC)
            ha_event.time_tracker_utcnow = dt_util.utcnow

            def _case_event_clock(event: str) -> int:
                return sun_event_clock(
                    event, parse_clock_seconds(case.sunrise_clock), parse_clock_seconds(case.sunset_clock)
                )

            def _case_astral_next(
                _hass: Any,
                event: str,
                utc_point_in_time: datetime.datetime | None = None,
                offset: datetime.timedelta | None = None,
            ) -> datetime.datetime:
                now = utc_point_in_time or dt_util.utcnow()
                off = offset or datetime.timedelta(0)
                clk_s = _case_event_clock(event)
                t_clk = datetime.time(clk_s // 3600, (clk_s % 3600) // 60, clk_s % 60)
                for day_delta in (-1, 0, 1, 2):
                    d = now.date() + datetime.timedelta(days=day_delta)
                    cand = datetime.datetime.combine(d, t_clk, tzinfo=datetime.UTC) + off
                    if cand > now:
                        return cand
                d = now.date() + datetime.timedelta(days=1)
                return datetime.datetime.combine(d, t_clk, tzinfo=datetime.UTC) + off

            def _case_astral_date(_hass: Any, event: str, date: Any = None) -> datetime.datetime:
                day = date if isinstance(date, datetime.date) else dt_util.utcnow().date()
                clk_s = _case_event_clock(event)
                t_clk = datetime.time(clk_s // 3600, (clk_s % 3600) // 60, clk_s % 60)
                return datetime.datetime.combine(day, t_clk, tzinfo=datetime.UTC)

            ha_sun.get_astral_event_next = _case_astral_next  # type: ignore[assignment]
            ha_sun_trigger.get_astral_event_next = _case_astral_next  # type: ignore[assignment]
            # The sun condition reads today's events through get_astral_event_date, bound at import.
            astral_date_owners = [
                ha_sun,
                *(
                    sys.modules[m]
                    for m in _SUN_CONDITION_MODULES
                    if hasattr(sys.modules.get(m), "get_astral_event_date")
                ),
            ]
            orig_astral_dates.extend((mod, mod.get_astral_event_date) for mod in astral_date_owners)
            for mod in astral_date_owners:
                mod.get_astral_event_date = _case_astral_date

            hass = HomeAssistant(tmp)
            hass.config.time_zone = "UTC"
            loop_base = hass.loop.time()
            loader.async_setup(hass)
            hass.config_entries = config_entries.ConfigEntries(hass, {})
            await async_load_base_functionality(hass)
            await async_setup_component(hass, "homeassistant", {"homeassistant": {}})
            await hass.async_start()

            recorded_services: list[dict[str, Any]] = []

            async def _handle_service(call: Any) -> None:
                action = f"{call.domain}.{call.service}"
                eids = call.data.get("entity_id")
                if isinstance(eids, str):
                    eid_list = [eids]
                elif isinstance(eids, list):
                    eid_list = [str(x) for x in eids]
                else:
                    eid_list = []
                # An entity service acts on its own domain's entities from an area; `exclude:` is applied by HA.
                selected = ha_target.async_extract_referenced_entity_ids(hass, ha_target.TargetSelection(call.data))
                kept = selected.referenced | selected.indirectly_referenced
                eid_list = [e for e in eid_list if e in kept] + sorted(
                    e
                    for e in selected.indirectly_referenced
                    if call.domain == "homeassistant" or e.split(".", 1)[0] == call.domain
                )
                recorded_services.append({"action": action, "entity_ids": eid_list, "data": dict(call.data)})
                res = apply_service_call(vh, action, eid_list, dict(call.data))
                for upd in res.get("updated", []):
                    eid = upd["entity_id"]
                    hass.states.async_set(
                        eid,
                        vh.entities[eid].state,
                        snapshot_of(eid, vh.entities[eid].state, vh.entities[eid].attributes).attributes,
                    )

            for dom in {*HA_SERVICES, *_DOMAIN_ACTIONS}:
                for svc in HA_SERVICES.get(dom, frozenset()) | _DOMAIN_ACTIONS.get(dom, set()):
                    hass.services.async_register(dom, svc, _handle_service)

            # Register areas and entities so `area_id` targets resolve as in a real install.
            areas = area_registry.async_get(hass)
            entities = entity_registry.async_get(hass)
            for eid, ent in vh.entities.items():
                if not ent.area or "." not in eid:
                    continue
                domain, object_id = eid.split(".", 1)
                entry = entities.async_get_or_create(domain, "homeguard", eid, suggested_object_id=object_id)
                entities.async_update_entity(entry.entity_id, area_id=areas.async_get_or_create(ent.area).id)

            hass.states.async_set("sun.sun", case.sun_state)
            for eid, ent in vh.entities.items():
                hass.states.async_set(eid, ent.state, snapshot_of(eid, ent.state, ent.attributes).attributes)
            await hass.async_block_till_done()

            ok = await async_setup_component(hass, "automation", {"automation": automations})
            if not ok:
                raise RuntimeError("Real Home Assistant failed to set up automation component.")
            await _drain_loop(hass)

            sorted_events = sorted(case.events, key=lambda e: e.at_seconds)
            for ev in sorted_events:
                if ev.at_seconds > case.duration_seconds:
                    continue
                await _advance_ha_clock_to(hass, freezer, start_dt, loop_base, float(ev.at_seconds))
                if ev.event_type == "sun" and ev.sun_state:
                    hass.states.async_set("sun.sun", ev.sun_state)
                elif ev.event_type == "state" and ev.entity_id and ev.entity_id in vh.entities:
                    if ev.to_state is not None:
                        vh.entities[ev.entity_id].state = str(ev.to_state)
                    if ev.attributes:
                        vh.entities[ev.entity_id].attributes.update(ev.attributes)
                    hass.states.async_set(
                        ev.entity_id,
                        vh.entities[ev.entity_id].state,
                        snapshot_of(
                            ev.entity_id, vh.entities[ev.entity_id].state, vh.entities[ev.entity_id].attributes
                        ).attributes,
                    )
                await _drain_loop(hass)

            await _advance_ha_clock_to(hass, freezer, start_dt, loop_base, float(case.duration_seconds))

            final_states: dict[str, str] = {}
            for eid in vh.entities:
                st = hass.states.get(eid)
                if st is not None:
                    final_states[eid] = str(st.state)
            return final_states, recorded_services
        finally:
            dt_util.utcnow = orig_utcnow  # type: ignore[assignment]
            ha_event.time_tracker_utcnow = orig_tracker_utcnow
            for mod, orig in orig_astral_dates:
                mod.get_astral_event_date = orig
            ha_sun.get_astral_event_next = orig_astral_helpers  # type: ignore[assignment]
            ha_sun_trigger.get_astral_event_next = orig_astral_trigger  # type: ignore[assignment]
            if frozen_active:
                cm.stop()
                frozen_active = False
            if hass is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(hass.async_stop(), timeout=0.5)
                for h in list(getattr(hass.loop, "_scheduled", [])):
                    if not h.cancelled():
                        h.cancel()


class _LogCapture(logging.Handler):
    """Keep Home Assistant's warnings and errors for one case, so a rejected config shows up in the report."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.lines) < 8:
            self.lines.append(f"{record.name}: {record.getMessage()}"[:400])


def _eval_task_in_real_ha(args: tuple[str, str, VirtualHome, str, list[TimelineCase]]) -> list[dict[str, Any]]:
    task_id, pattern, home, yml, timelines = args
    automations = yaml_safe_list(yml)
    sim_res = simulate_automations(automations, home, timelines)
    out: list[dict[str, Any]] = []
    for case, sim_case in zip(timelines, sim_res.case_results, strict=True):
        capture = _LogCapture()
        logging.getLogger("homeassistant").addHandler(capture)
        try:
            real_states, real_services = asyncio.run(_run_case_in_real_ha_async(automations, home, case))
            comp = compare_sim_vs_real_case(sim_case, real_states, real_services, case)
        except Exception as exc:
            comp = {
                "name": case.name,
                "agreed": False,
                "sim_passed": sim_case.passed,
                "real_passed": False,
                "state_diffs": [],
                "service_mismatch": True,
                "sim_services": [],
                "real_services": [],
                "real_failures": [f"Real HA error: {type(exc).__name__}: {exc}"],
            }
        finally:
            logging.getLogger("homeassistant").removeHandler(capture)
        comp["real_log"] = capture.lines
        comp["task_id"] = task_id
        comp["pattern"] = pattern
        out.append(comp)
    return out


def verify_sim_vs_real_ha_tasks(
    tasks: list[TaskSpec],
    *,
    min_agreement: float = 0.98,
    workers: int = 1,
    progress: bool = False,
) -> dict[str, Any]:
    """Run all YAML tasks through BOTH ha_simulator.py and real HA Core and aggregate agreement."""
    work_items: list[tuple[str, str, VirtualHome, str, list[TimelineCase]]] = []
    for task in tasks:
        yml = (task.reference_solution or {}).get("yaml_text")
        if not isinstance(yml, str) or not yml.strip():
            continue
        timelines = task.hidden_timelines or task.public_timelines
        if not timelines:
            continue
        work_items.append((task.task_id, str(task.metadata.get("pattern", task.tier)), task.home, yml, timelines))

    comparisons: list[dict[str, Any]] = []
    total_tasks = len(work_items)
    if workers > 1 and total_tasks > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [(item[0], item[1], item[4], pool.submit(_eval_task_in_real_ha, item)) for item in work_items]
            for idx, (task_id, pattern, timelines, fut) in enumerate(futures, start=1):
                try:
                    batch = fut.result(timeout=45.0)
                except Exception as exc:
                    batch = [
                        {
                            "name": c.name,
                            "agreed": False,
                            "sim_passed": True,
                            "real_passed": False,
                            "state_diffs": [],
                            "service_mismatch": True,
                            "sim_services": [],
                            "real_services": [],
                            "real_failures": [f"Worker timeout/error: {type(exc).__name__}: {exc}"],
                            "task_id": task_id,
                            "pattern": pattern,
                        }
                        for c in timelines
                    ]
                comparisons.extend(batch)
                if progress and (idx % 5 == 0 or idx == total_tasks):
                    agreed_so_far = sum(1 for c in comparisons if c["agreed"])
                    print(
                        f"Progress: {idx}/{total_tasks} tasks ({agreed_so_far}/{len(comparisons)} cases agreed)",
                        flush=True,
                    )
    else:
        for idx, item in enumerate(work_items, start=1):
            batch = _eval_task_in_real_ha(item)
            comparisons.extend(batch)
            if progress and (idx % 5 == 0 or idx == total_tasks):
                agreed_so_far = sum(1 for c in comparisons if c["agreed"])
                print(
                    f"Progress: {idx}/{total_tasks} tasks ({agreed_so_far}/{len(comparisons)} cases agreed)",
                    flush=True,
                )
    return aggregate_agreement_results(comparisons, min_agreement=min_agreement)


def _sample_yaml_tasks(count: int, seed_base: int = 12000) -> list[TaskSpec]:
    yaml_patterns = [
        p
        for p, wf, _ in PATTERN_WEIGHTS
        if wf in {"debug_log", "author_yaml"} or p in {"sec_injection_repair", "sec_injection_author"}
    ]
    return [generate_task(yaml_patterns[i % len(yaml_patterns)], "train", seed_base + i) for i in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real Home Assistant verification tools (check_config + 300-task agreement)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cfg = sub.add_parser("check-config", help="Run real `hass --script check_config` on reference or exported YAML.")
    p_cfg.add_argument("--input", type=Path, help="Optional TaskSpec JSONL; defaults to generated sample YAML tasks.")
    p_cfg.add_argument("--count", type=int, default=50)
    p_cfg.add_argument("--hass-bin", default="hass")
    p_cfg.add_argument("--out-report", type=Path)

    p_agr = sub.add_parser("agree", help="Run Sim-vs-Real-HA behavioral agreement across N YAML automations.")
    p_agr.add_argument("--input", type=Path, help="Optional TaskSpec JSONL; defaults to N generated YAML tasks.")
    p_agr.add_argument("--count", type=int, default=300)
    p_agr.add_argument("--min-agreement", type=float, default=0.98)
    p_agr.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    p_agr.add_argument("--out-report", type=Path)

    args = parser.parse_args()
    try:
        from homeassistant import const as ha_const  # type: ignore[import-not-found]  # noqa: PLC0415 — optional dep

        print(f"Home Assistant Core version: {getattr(ha_const, '__version__', 'unknown')}", flush=True)
    except ImportError:
        pass
    tasks = load_tasks_jsonl(args.input) if args.input else _sample_yaml_tasks(args.count)
    if args.cmd == "check-config":
        items = [
            (t.task_id, str(t.reference_solution["yaml_text"]))
            for t in tasks
            if isinstance((t.reference_solution or {}).get("yaml_text"), str)
        ][: args.count]
        res = run_hass_check_config(items, hass_bin=args.hass_bin)
        print(f"hass check_config: {res['passed']}/{res['total']} passed ({res['pass_rate']:.2%})", flush=True)
        if args.out_report:
            args.out_report.write_text(json.dumps(res, indent=2), encoding="utf-8")
        sys.exit(0 if res["pass_rate"] == 1.0 else 1)
    else:
        yaml_tasks = [t for t in tasks if isinstance((t.reference_solution or {}).get("yaml_text"), str)][: args.count]
        res = verify_sim_vs_real_ha_tasks(
            yaml_tasks,
            min_agreement=args.min_agreement,
            workers=max(1, args.workers),
            progress=True,
        )
        print(
            f"Sim vs Real HA agreement: {res['agreed_cases']}/{res['total_cases']} ({res['agreement_rate']:.2%}) | ok={res['ok']}",
            flush=True,
        )
        if args.out_report:
            args.out_report.write_text(json.dumps(res, indent=2), encoding="utf-8")
        sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
