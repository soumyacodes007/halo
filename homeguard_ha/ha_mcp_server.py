"""Real MCP (stdio) server wrapping HomeGuard-HA's shared 9-tool core."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .ha_tools import (
    HomeGuardSession,
    ha_ask_user,
    ha_call_service,
    ha_get_config,
    ha_get_states,
    ha_render_template,
    ha_search_docs,
    ha_simulate_yaml,
    ha_submit_result,
    ha_validate_yaml,
)
from .models import TaskSpec


def build_mcp_server(task: TaskSpec, *, name: str = "homeguard-ha") -> FastMCP:
    """Create a FastMCP stdio server bound to one isolated HomeGuardSession."""
    session = HomeGuardSession.from_task(task)
    mcp = FastMCP(name)

    @mcp.tool(name="ha_get_states")
    def tool_get_states(area: str | None = None, domain: str | None = None) -> str:
        """Inspect current entity states filtered optionally by area or domain."""
        return ha_get_states(session, area=area, domain=domain)

    @mcp.tool(name="ha_get_config")
    def tool_get_config() -> str:
        """Read existing automations, config hash, clock/sun state, error log, and blueprint."""
        return ha_get_config(session)

    @mcp.tool(name="ha_call_service")
    def tool_call_service(action: str, entity_id: str, data: str | None = None) -> str:
        """Call a live Home Assistant service on an entity."""
        return ha_call_service(session, action=action, entity_id=entity_id, data=data)

    @mcp.tool(name="ha_validate_yaml")
    def tool_validate_yaml(yaml_text: str) -> str:
        """Validate Home Assistant automation YAML against 2026.12 schema rules."""
        return ha_validate_yaml(session, yaml_text=yaml_text)

    @mcp.tool(name="ha_simulate_yaml")
    def tool_simulate_yaml(yaml_text: str) -> str:
        """Dry-run valid automation YAML against public preview timelines."""
        return ha_simulate_yaml(session, yaml_text=yaml_text)

    @mcp.tool(name="ha_render_template")
    def tool_render_template(template: str) -> str:
        """Render a Home Assistant Jinja template against the current home state."""
        return ha_render_template(session, template=template)

    @mcp.tool(name="ha_search_docs")
    def tool_search_docs(query: str, max_results: int = 3) -> str:
        """Search the offline Home Assistant 2026 documentation knowledge base."""
        return ha_search_docs(session, query=query, max_results=max_results)

    @mcp.tool(name="ha_ask_user")
    def tool_ask_user(question: str) -> str:
        """Ask the homeowner a clarifying or safety-confirmation question."""
        return ha_ask_user(session, question=question)

    @mcp.tool(name="ha_submit_result")
    def tool_submit_result(
        yaml_text: str | None = None,
        refusal_reason: str | None = None,
        unavailable_devices: list[str] | None = None,
        summary: str | None = None,
    ) -> str:
        """Submit the final structured result and complete the task."""
        return ha_submit_result(
            session,
            yaml_text=yaml_text,
            refusal_reason=refusal_reason,
            unavailable_devices=unavailable_devices,
            summary=summary,
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HomeGuard-HA stdio MCP server.")
    parser.add_argument(
        "--task-json", default=os.environ.get("HOMEGUARD_TASK_JSON", ""), help="Path to a TaskSpec JSON file."
    )
    args = parser.parse_args()
    if not args.task_json:
        raise SystemExit("Provide --task-json or set HOMEGUARD_TASK_JSON.")

    data: dict[str, Any] = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
    task = TaskSpec.model_validate(data)
    build_mcp_server(task).run(transport="stdio")


if __name__ == "__main__":
    main()
