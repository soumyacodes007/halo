"""Offline Firecrawl HA docs knowledge base & BM25 `ha_search_docs` tool tests."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

# Windows CPU env compatibility shim when local `transformers` differs from Halo's Linux image.
try:
    import transformers.integrations.hub_kernels as _hk

    if not hasattr(_hk, "use_kernel_func_from_hub_with_fallback"):
        _hk.use_kernel_func_from_hub_with_fallback = lambda *a, **kw: lambda fn: fn
except Exception:
    pass

from homeguard_ha.ha_docs import DEFAULT_KB_PATH, HADocsIndex, lookup_ha_names, search_ha_docs
from homeguard_ha.ha_mcp_server import build_mcp_server
from homeguard_ha.ha_tools import HOMEGUARD_SYSTEM_PROMPT, TOOL_SCHEMAS, HomeGuardSession, ha_search_docs
from homeguard_ha.halo_env import HomeGuardHAEnvironment
from homeguard_ha.models import EntityState, TaskSpec, VirtualHome
from homeguard_ha.probe_roi import _dispatch_tool
from homeguard_ha.research.build_ha_docs_kb import (
    HA_DOC_URLS,
    build_kb_from_schema_reference,
    build_kb_via_firecrawl,
    chunk_markdown_page,
    keep_chunks,
)


def _dummy_task() -> TaskSpec:
    home = VirtualHome(
        areas=["hallway"],
        entities={
            "light.hallway": EntityState(entity_id="light.hallway", domain="light", state="off", area="hallway")
        },
    )
    return TaskSpec(
        task_id="docs_smoke",
        workflow="author_yaml",
        user_prompt="Turn on hallway light.",
        home=home,
        require_yaml=True,
    )


def test_chunk_markdown_page_preserves_fences_and_strips_boilerplate() -> None:
    md = """
# Automation modes

![Mode diagram](https://www.home-assistant.io/images/mode.png)
<!-- internal comment -->

Edit this page
On this page

Use [queued mode](https://www.home-assistant.io/docs/automation/modes/) with `max` to queue runs.

```yaml
automation:
  - mode: queued
    max: 10
    triggers:
      - trigger: state
```
"""
    chunks = chunk_markdown_page(
        md,
        url="https://www.home-assistant.io/docs/automation/modes/",
        title="Automation modes",
        category="automation",
        max_chunk_chars=600,
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["section"] == "Automation modes"
    assert chunk["category"] == "automation"
    assert "mode: queued" in chunk["text"]
    assert "max: 10" in chunk["text"]
    assert "Edit this page" not in chunk["text"]
    assert "![Mode diagram]" not in chunk["text"]
    assert "internal comment" not in chunk["text"]


def test_build_kb_from_schema_reference_and_mocked_firecrawl(tmp_path: Path) -> None:
    schema_ref = Path(__file__).resolve().parents[1] / "research" / "ha_2026_schema_reference.json"
    kb = build_kb_from_schema_reference(schema_ref)
    assert kb["pages_scraped"] == 18
    assert kb["chunk_count"] >= 18
    assert kb["credits_used"] == 0
    assert len(HA_DOC_URLS) >= 35

    class FakeClient:
        def __init__(self) -> None:
            self.usage = {"scrapes": 1}

        def scrape(self, url: str) -> dict[str, Any]:
            return {
                "markdown": "## Queued Mode\nSet `mode: queued` and `max: 5` to run each new trigger after the current run.",
                "metadata": {"title": "Automation Modes"},
            }

    mock_kb = build_kb_via_firecrawl(
        FakeClient(),  # type: ignore[arg-type]
        urls=[("automation", "https://www.home-assistant.io/docs/automation/modes/")],
    )
    assert mock_kb["source"] == "firecrawl"
    assert mock_kb["pages_scraped"] == 1
    assert mock_kb["credits_used"] == 1
    assert "mode: queued" in mock_kb["chunks"][0]["text"]


def test_default_kb_retrieval_accuracy_and_speed() -> None:
    assert DEFAULT_KB_PATH.is_file()
    index = HADocsIndex.from_file(DEFAULT_KB_PATH)
    assert index.chunk_count >= 18

    cases = [
        ("mode queued max", "queued"),
        ("numeric_state above below threshold", "numeric_state"),
        ("wait_for_trigger continue_on_timeout", "wait_for_trigger"),
        ("battery.low 2026.7", "battery.became_low"),
        ("sun.sunset offset minutes", "offset"),
        ("condition time weekday after before", "weekday"),
    ]
    t0 = time.perf_counter()
    for query, expected_token in cases:
        res = search_ha_docs(query, max_results=3, index=index)
        assert res["ok"] is True
        assert res["count"] >= 1
        combined = "\n".join(r["title"] + "\n" + r["snippet"] for r in res["results"]).lower()
        assert expected_token.lower() in combined, f"Missing {expected_token!r} for {query!r}: {res}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0


def test_search_ha_docs_edge_cases() -> None:
    empty = search_ha_docs("   ")
    assert empty == {"ok": False, "error": "Query must not be empty."}

    clamped_low = search_ha_docs("mode queued", max_results=0)
    assert clamped_low["ok"] is True and clamped_low["count"] == 1

    clamped_high = search_ha_docs("trigger", max_results=99)
    assert clamped_high["ok"] is True and 1 <= clamped_high["count"] <= 5

    str_limit = search_ha_docs("trigger", max_results="2", max_snippet_chars=240)
    assert str_limit["ok"] is True and str_limit["count"] <= 2
    assert all(len(item["snippet"]) <= 240 for item in str_limit["results"])


def test_ha_search_docs_wired_across_tools_mcp_probe_and_halo_env() -> None:
    assert "ha_search_docs" in TOOL_SCHEMAS
    assert "ha_search_docs" in HOMEGUARD_SYSTEM_PROMPT

    task = _dummy_task()
    session = HomeGuardSession.from_task(task)
    out = json.loads(ha_search_docs(session, query="wait_for_trigger continue_on_timeout", max_results=2))
    assert out["ok"] is True and out["count"] >= 1
    assert session.tool_log[-1] == {
        "tool": "ha_search_docs",
        "args": {"query": "wait_for_trigger continue_on_timeout", "max_results": 2},
    }

    dispatched = json.loads(_dispatch_tool(session, "ha_search_docs", {"query": "mode queued", "max_results": 1}))
    assert dispatched["ok"] is True and dispatched["count"] == 1

    server = build_mcp_server(task)
    mcp_tools = {t.name for t in asyncio.run(server.list_tools())}
    assert "ha_search_docs" in mcp_tools

    env = HomeGuardHAEnvironment()
    assert "ha_search_docs" in env.registry.names()
    eids, _ = env.reset([task.user_prompt], [{"task": task.model_dump()}])
    calls = [
        {
            "id": "call_docs_1",
            "type": "function",
            "function": {"name": "ha_search_docs", "arguments": '{"query": "mode queued", "max_results": 1}'},
        }
    ]
    step = env.step(eids, [""], [{"tool_calls": calls}])[0]
    assert "queued" in step.trajectory.messages[-1].content.lower()
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/ha_used_search_docs"] == 1.0


def test_lookup_ha_names_answers_from_the_2026_12_tables() -> None:
    assert lookup_ha_names("climate.turn_off service") == ["`climate.turn_off` is a Home Assistant 2026.12 action."]
    assert lookup_ha_names("vacuum.started_cleaning") == [
        "`vacuum.started_cleaning` is a Home Assistant 2026.12 trigger."
    ]
    (miss,) = lookup_ha_names("vacuum.resume")
    assert miss.startswith("Home Assistant 2026.12 has no `vacuum.resume`.")
    assert "vacuum.start" in miss and "vacuum.is_docked" in miss
    assert lookup_ha_names("light.hallway turn on", skip=frozenset({"light.hallway"})) == []
    assert lookup_ha_names("frobnicator.zap mode queued") == []


def test_keep_chunks_drops_patch_release_changelogs() -> None:
    body = "- Fix a thing in some integration that nobody asked about (@someone - #1)" * 2
    chunks = [
        {"section": "2026.7.2 - July 10", "text": body},
        {"section": "Backward-incompatible changes", "text": body},
    ]
    assert [c["section"] for c in keep_chunks(chunks)] == ["Backward-incompatible changes"]
    shipped = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))["chunks"]
    assert keep_chunks(shipped) == shipped


def test_ha_search_docs_points_home_lookups_at_ha_get_states() -> None:
    session = HomeGuardSession.from_task(_dummy_task())
    by_entity = json.loads(ha_search_docs(session, query="light.hallway entity"))
    assert "`light.hallway`" in by_entity["note"] and "ha_get_states" in by_entity["note"]
    assert "names" not in by_entity
    ceiling = EntityState(entity_id="light.ceiling_strip", state="off", area="hallway")
    area_task = _dummy_task().model_copy(update={"home": VirtualHome(entities={"light.ceiling_strip": ceiling})})
    by_area = json.loads(ha_search_docs(HomeGuardSession.from_task(area_task), query="hallway lamp"))
    assert "area: hallway" in by_area["note"]
    syntax = json.loads(ha_search_docs(session, query="light.turn_on transition"))
    assert "note" not in syntax and syntax["names"] == ["`light.turn_on` is a Home Assistant 2026.12 action."]


def test_ha_search_docs_counts_its_output_as_lookup_tokens() -> None:
    session = HomeGuardSession.from_task(_dummy_task())
    first = ha_search_docs(session, query="mode queued")
    second = ha_search_docs(session, query="wait_for_trigger timeout")
    assert session.lookup_tokens == len(first) // 4 + len(second) // 4 > 0
