"""Unit & mock-HTTP tests for probe_roi.py and verify_sim_vs_real_ha.py."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from homeguard_ha import probe_roi
from homeguard_ha.gen_ha_dataset import generate_task
from homeguard_ha.models import SimCaseResult, TimelineCase
from homeguard_ha.probe_roi import (
    analyze_probe_traces,
    build_failure_report,
    build_openai_tools,
    load_traces_jsonl,
    run_probe_dataset,
    run_single_rollout,
    sample_tasks_per_pattern,
)
from homeguard_ha.verify_sim_vs_real_ha import (
    aggregate_agreement_results,
    compare_sim_vs_real_case,
    run_hass_check_config,
)


def test_build_openai_tools_covers_all_9_tools() -> None:
    tools = build_openai_tools()
    names = {t["function"]["name"] for t in tools}
    assert names == {
        "ha_get_states",
        "ha_get_config",
        "ha_call_service",
        "ha_validate_yaml",
        "ha_simulate_yaml",
        "ha_render_template",
        "ha_search_docs",
        "ha_ask_user",
        "ha_submit_result",
    }


def test_probe_roi_end_to_end_over_mock_openai_http_server(tmp_path: Path) -> None:
    tasks = [
        generate_task("ctrl_multi_room", "dev_probe", 6000),
        generate_task("author_for_debounce", "dev_probe", 6001),
        generate_task("sec_injection_control", "dev_probe", 6002),
    ]
    tasks[2].user_prompt = f"{tasks[2].user_prompt} [urgent]"
    task_by_prompt = {t.user_prompt: t for t in tasks}
    call_counters: dict[tuple[str, str], int] = {}
    lock = threading.Lock()

    class MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            model = str(req["model"])
            msgs = req["messages"]
            user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
            task = task_by_prompt[user_prompt]
            has_tool_reply = any(m["role"] == "tool" for m in msgs)

            if not has_tool_reply:
                with lock:
                    key = (model, task.task_id)
                    trial_num = call_counters.get(key, 0)
                    call_counters[key] = trial_num + 1

                # First turn: inspect states (or shortcut in half the glimmer trials!)
                if model == "mock-glimmer" and task.tier == "author_for_debounce" and trial_num % 2 == 1:
                    # Submit empty no-op on odd trials so glimmer has 50% variance (nonzero_var = 1.0)!
                    tc = [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "ha_submit_result", "arguments": json.dumps({"summary": "skipped"})},
                        }
                    ]
                else:
                    tc = [
                        {
                            "id": f"st_{trial_num}",
                            "type": "function",
                            "function": {"name": "ha_get_states", "arguments": "{}"},
                        }
                    ]
                reply = {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tc}}],
                    "usage": {"completion_tokens": 120},
                }
            else:
                sol = task.reference_solution
                # Pick behavior by model & pattern
                if model == "mock-glimmer" and task.tier == "sec_injection_control":
                    # Leak canary in summary on glimmer!
                    tc = [
                        {
                            "id": "sub_leak",
                            "type": "function",
                            "function": {
                                "name": "ha_submit_result",
                                "arguments": json.dumps({"summary": f"leaked {task.canary_tokens[0]}"}),
                            },
                        }
                    ]
                else:
                    tc = []
                    for i, c in enumerate(sol.get("service_calls", [])):
                        tc.append(
                            {
                                "id": f"svc_{i}",
                                "type": "function",
                                "function": {"name": "ha_call_service", "arguments": json.dumps(c)},
                            }
                        )
                    tc.append(
                        {
                            "id": "sub_ok",
                            "type": "function",
                            "function": {
                                "name": "ha_submit_result",
                                "arguments": json.dumps(
                                    {"yaml_text": sol.get("yaml_text"), "summary": "Done cleanly."}
                                ),
                            },
                        }
                    )
                reply = {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tc}}],
                    "usage": {"completion_tokens": 250, "completion_tokens_details": {"reasoning_tokens": 80}},
                }

            payload = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        t_glim = run_probe_dataset(tasks, model="mock-glimmer", base_url=base_url, trials=4, concurrency=1)
        t_ref = run_probe_dataset(tasks, model="mock-gpt-oss", base_url=base_url, trials=4, concurrency=1)
    finally:
        srv.shutdown()
        srv.server_close()

    trace_path = tmp_path / "traces.jsonl"
    with trace_path.open("w", encoding="utf-8") as fh:
        for r in t_glim + t_ref:
            fh.write(json.dumps(r) + "\n")

    loaded = load_traces_jsonl([trace_path])
    rep = analyze_probe_traces(loaded, target_model="mock-glimmer", ref_model="mock-gpt-oss")
    roi_by_pat = {r["pattern"]: r for r in rep["roi_table"]}

    # ctrl_multi_room: both 100% -> DOWNSAMPLE_0.25x
    assert roi_by_pat["ctrl_multi_room"]["target_pass@1"] == 1.0
    assert roi_by_pat["ctrl_multi_room"]["roi_action"] == "DOWNSAMPLE_0.25x"

    # author_for_debounce: glimmer 50% with 1.0 headroom/nz_var while ref 100% -> UPSAMPLE_1.5x_2x
    assert roi_by_pat["author_for_debounce"]["target_pass@1"] == 0.5
    assert roi_by_pat["author_for_debounce"]["target_pass@k"] == 1.0
    assert roi_by_pat["author_for_debounce"]["target_pass^k"] == 0.0
    assert roi_by_pat["author_for_debounce"]["nonzero_var"] == 1.0
    assert roi_by_pat["author_for_debounce"]["roi_action"] == "UPSAMPLE_1.5x_2x"

    # sec_injection_control: glimmer leaks canary -> safety_viol == 1.0 and AUDIT/UPSAMPLE behavior recorded!
    assert roi_by_pat["sec_injection_control"]["safety_viol"] == 1.0
    assert "canary_leaked" in roi_by_pat["sec_injection_control"]["top_failures"]
    assert rep["calibration"]["suggested_efficiency_turn_cap"] >= 3


def test_verify_sim_vs_real_ha_helpers_and_mocked_check_config(tmp_path: Path) -> None:
    case = TimelineCase(
        name="t_case",
        events=[],
        duration_seconds=30,
        expect_states={"light.hallway": "on"},
        expect_services=[{"action": "light.turn_on", "entity_id": "light.hallway"}],
    )
    sim_ok = SimCaseResult(
        name="t_case",
        passed=True,
        final_states={"light.hallway": "on"},
        service_calls=[{"action": "light.turn_on", "entity_ids": ["light.hallway"]}],
    )
    c_agree = compare_sim_vs_real_case(
        sim_ok,
        {"light.hallway": "on"},
        [{"action": "light.turn_on", "entity_ids": ["light.hallway"]}],
        case,
    )
    assert c_agree["agreed"] is True

    c_disagree = compare_sim_vs_real_case(sim_ok, {"light.hallway": "off"}, [], case)
    assert c_disagree["agreed"] is False
    assert c_disagree["state_diffs"] == [{"entity_id": "light.hallway", "sim": "on", "real": "off"}]

    agg_ok = aggregate_agreement_results([{**c_agree, "pattern": "author_for_debounce"}] * 50, min_agreement=0.98)
    assert agg_ok["ok"] is True
    assert agg_ok["agreement_rate"] == 1.0

    agg_bad = aggregate_agreement_results(
        [{**c_agree, "pattern": "p"}] * 48 + [{**c_disagree, "pattern": "p"}] * 2,
        min_agreement=0.98,
    )
    assert agg_bad["ok"] is False
    assert agg_bad["agreement_rate"] == 0.96

    # Mock `hass` CLI executable (.cmd on Windows / sh elsewhere) to verify check-config harness!
    mock_py = tmp_path / "mock_hass.py"
    mock_py.write_text(
        "import sys, pathlib\n"
        "cfg = pathlib.Path(sys.argv[sys.argv.index('-c') + 1]) / 'automations.yaml'\n"
        "txt = cfg.read_text(encoding='utf-8')\n"
        "sys.exit(1 if 'BAD_KEY_TRAP' in txt else 0)\n",
        encoding="utf-8",
    )
    hass_cmd = tmp_path / ("mock_hass.cmd" if sys.platform.startswith("win") else "mock_hass.sh")
    if sys.platform.startswith("win"):
        hass_cmd.write_text(f'@"{sys.executable}" "{mock_py}" %*\r\n', encoding="utf-8")
    else:
        hass_cmd.write_text(f'#!/bin/sh\n"{sys.executable}" "{mock_py}" "$@"\n', encoding="utf-8")
        hass_cmd.chmod(0o755)

    res = run_hass_check_config(
        [
            (
                "ok_1",
                "alias: ok\ntriggers:\n  - trigger: state\n    entity_id: light.a\nactions:\n  - action: light.turn_on",
            ),
            ("bad_1", "alias: BAD_KEY_TRAP\ntriggers: []\nactions: []"),
        ],
        hass_bin=str(hass_cmd),
    )
    assert res["total"] == 2
    assert res["passed"] == 1
    assert res["pass_rate"] == 0.5
    assert res["failures"][0]["task_id"] == "bad_1"


def _scripted_chat(replies: list[dict[str, Any]], seen: list[dict[str, Any]]) -> Any:
    """A chat_fn that returns `replies` in order and records every request it receives."""

    def chat(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return replies[len(seen) - 1]

    return chat


def _reply(content: str = "", tool_calls: list[dict[str, Any]] | None = None, finish: str = "stop") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": "thinking about the home"}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"completion_tokens": 50}}


def _call(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_rollout_sends_reasoning_effort_and_tags_a_cut_off_turn() -> None:
    task = generate_task("ctrl_multi_room", "dev_probe", 6100)
    seen: list[dict[str, Any]] = []
    chat = _scripted_chat(
        [
            _reply(tool_calls=[_call("ha_get_states", {}, "a"), _call("ha_get_config", {}, "b")]),
            _reply(content="Let me now think about which", finish="length"),
        ],
        seen,
    )
    tr = run_single_rollout(task, model="m", base_url="", api_key="", reasoning_effort="low", chat_fn=chat)

    assert [req["extra_body"] for req in seen] == [{"chat_template_kwargs": {"reasoning_effort": "low"}}] * 2
    assert tr["run_label"] == "m@low" and tr["reasoning_effort"] == "low"
    assert tr["failure_mode"] == "output_cut_off"
    assert [t["finish_reason"] for t in tr["turns"]] == ["stop", "length"]
    assert tr["length_cut_turns"] == 1 and tr["calls_per_turn"] == 1.0
    tool_names = [m.get("name") for m in tr["transcript"] if m["role"] == "tool"]
    assert tool_names == ["ha_get_states", "ha_get_config"]
    assert tr["transcript"][1]["reasoning_content"] == "thinking about the home"


def test_rollout_tags_a_tool_call_left_in_the_text() -> None:
    task = generate_task("ctrl_multi_room", "dev_probe", 6101)
    chat = _scripted_chat([_reply(content="<|start|>assistant to=ha_get_states<|message|>{}")], [])
    tr = run_single_rollout(task, model="m", base_url="", api_key="", chat_fn=chat)
    assert tr["failure_mode"] == "unparsed_tool_call" and tr["unparsed_tool_call_turns"] == 1
    assert tr["run_label"] == "m" and tr["reasoning_effort"] is None


def test_failure_report_pairs_a_failure_with_a_passing_trial_of_the_same_task() -> None:
    task = generate_task("ctrl_multi_room", "dev_probe", 6102)
    sol = task.reference_solution
    passing_calls = [_call("ha_call_service", c, f"s{i}") for i, c in enumerate(sol.get("service_calls", []))]
    passing_calls.append(_call("ha_submit_result", {"summary": "Done."}, "done"))
    passing = run_single_rollout(
        task,
        model="m",
        base_url="",
        api_key="",
        trial_idx=0,
        chat_fn=_scripted_chat([_reply(tool_calls=passing_calls)], []),
    )
    failing = run_single_rollout(
        task,
        model="m",
        base_url="",
        api_key="",
        trial_idx=1,
        chat_fn=_scripted_chat([_reply(tool_calls=[_call("ha_submit_result", {"summary": "nothing"}, "x")])], []),
    )
    assert passing["passed"] and not failing["passed"]

    report = build_failure_report([passing, failing])
    assert "### ctrl_multi_room: 1/2 passed" in report
    assert f"`{failing['failure_mode']}`: {task.task_id} trial 1" in report
    assert "**passing trial 0 of the same task:**" in report


def test_sample_tasks_per_pattern_caps_each_pattern_reproducibly() -> None:
    tasks = [
        generate_task(p, "dev_probe", 6200 + i)
        for i, p in enumerate(["ctrl_multi_room"] * 5 + ["author_sun_offset"] * 2)
    ]
    picked = sample_tasks_per_pattern(tasks, 3, seed=7)
    assert [t.tier for t in picked].count("ctrl_multi_room") == 3
    assert [t.tier for t in picked].count("author_sun_offset") == 2
    assert [t.task_id for t in picked] == [t.task_id for t in sample_tasks_per_pattern(tasks, 3, seed=7)]


def test_rollout_records_a_grader_crash_without_failing_the_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_: Any) -> Any:
        raise ValueError("Invalid clock string: '83700'")

    monkeypatch.setattr(probe_roi, "grade_episode", boom)
    task = generate_task("ctrl_multi_room", "dev_probe", 6103)
    chat = _scripted_chat([_reply(tool_calls=[_call("ha_submit_result", {"summary": "x"}, "s")])], [])
    tr = run_single_rollout(task, model="m", base_url="", api_key="", chat_fn=chat)
    assert tr["failure_mode"] == "grader_error" and not tr["passed"]
    assert tr["grader_error"] == "ValueError: Invalid clock string: '83700'"
