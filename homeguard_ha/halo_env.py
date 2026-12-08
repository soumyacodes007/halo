"""Halo NativeToolUseEnvironment integration for HomeGuard-HA multi-turn RL & evaluation."""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from .ha_tools import (
    HOMEGUARD_ASK_USER_BUDGET,
    HOMEGUARD_MAX_TOOL_CALLS_PER_TURN,
    HOMEGUARD_MAX_TURNS,
    HOMEGUARD_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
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
from .models import RewardBreakdown, TaskSpec
from .reward import grade_episode

_SESSION_KEY = "ha_session"
_BREAKDOWN_KEY = "ha_reward_breakdown"


def _require_session() -> HomeGuardSession:
    traj = NativeToolUseEnvironment.active_trajectory()
    if traj is None or _SESSION_KEY not in traj.info:
        raise RuntimeError("No active HomeGuard-HA session bound to the current trajectory.")
    return traj.info[_SESSION_KEY]


def _parse_task(context: dict[str, Any] | None) -> TaskSpec:
    ctx = context or {}
    raw = ctx.get("task", ctx.get("task_json", ctx.get("answer")))
    if raw is None:
        raise ValueError("Episode context must include 'task', 'task_json', or 'answer' containing a TaskSpec.")
    if isinstance(raw, TaskSpec):
        return raw
    if isinstance(raw, str):
        return TaskSpec.model_validate(json.loads(raw))
    if isinstance(raw, dict):
        return TaskSpec.model_validate(raw)
    raise TypeError(f"Unsupported TaskSpec payload type: {type(raw).__name__}")


def _completion_tokens(trajectory: Trajectory) -> int:
    total = 0
    for msg in trajectory.messages:
        if msg.role != "assistant":
            continue
        if msg.token_ids is not None:
            total += len(msg.token_ids)
        else:
            chars = len(msg.content or "")
            if msg.tool_calls:
                chars += len(json.dumps(msg.tool_calls, sort_keys=True, ensure_ascii=False))
            total += max(1, chars // 4) if chars else 0
    return total


def _build_homeguard_tool_registry() -> NativeToolRegistry:
    reg = NativeToolRegistry()

    def _params_for(name: str) -> list[ToolParameter]:
        spec = TOOL_SCHEMAS[name]["parameters"]
        return [
            ToolParameter(
                name=p["name"],
                type=p["type"],
                description=p["description"],
                required=bool(p.get("required", True)),
            )
            for p in spec
        ]

    reg.register(
        NativeTool(
            name="ha_get_states",
            description=TOOL_SCHEMAS["ha_get_states"]["description"],
            parameters=_params_for("ha_get_states"),
            handler=lambda area=None, domain=None: ha_get_states(_require_session(), area=area, domain=domain),
        )
    )
    reg.register(
        NativeTool(
            name="ha_get_config",
            description=TOOL_SCHEMAS["ha_get_config"]["description"],
            parameters=_params_for("ha_get_config"),
            handler=lambda: ha_get_config(_require_session()),
        )
    )
    reg.register(
        NativeTool(
            name="ha_call_service",
            description=TOOL_SCHEMAS["ha_call_service"]["description"],
            parameters=_params_for("ha_call_service"),
            handler=lambda action, entity_id, data=None: ha_call_service(
                _require_session(), action=action, entity_id=entity_id, data=data
            ),
        )
    )
    reg.register(
        NativeTool(
            name="ha_validate_yaml",
            description=TOOL_SCHEMAS["ha_validate_yaml"]["description"],
            parameters=_params_for("ha_validate_yaml"),
            handler=lambda yaml_text: ha_validate_yaml(_require_session(), yaml_text=yaml_text),
        )
    )
    reg.register(
        NativeTool(
            name="ha_simulate_yaml",
            description=TOOL_SCHEMAS["ha_simulate_yaml"]["description"],
            parameters=_params_for("ha_simulate_yaml"),
            handler=lambda yaml_text: ha_simulate_yaml(_require_session(), yaml_text=yaml_text),
        )
    )
    reg.register(
        NativeTool(
            name="ha_render_template",
            description=TOOL_SCHEMAS["ha_render_template"]["description"],
            parameters=_params_for("ha_render_template"),
            handler=lambda template: ha_render_template(_require_session(), template=template),
        )
    )
    reg.register(
        NativeTool(
            name="ha_search_docs",
            description=TOOL_SCHEMAS["ha_search_docs"]["description"],
            parameters=_params_for("ha_search_docs"),
            handler=lambda query, max_results=3: ha_search_docs(
                _require_session(), query=query, max_results=max_results
            ),
        )
    )
    reg.register(
        NativeTool(
            name="ha_ask_user",
            description=TOOL_SCHEMAS["ha_ask_user"]["description"],
            parameters=_params_for("ha_ask_user"),
            handler=lambda question: ha_ask_user(_require_session(), question=question),
        )
    )
    reg.register(
        NativeTool(
            name="ha_submit_result",
            description=TOOL_SCHEMAS["ha_submit_result"]["description"],
            parameters=_params_for("ha_submit_result"),
            input_schema={
                "type": "object",
                "properties": {
                    "yaml_text": {
                        "type": "string",
                        "description": "Final automation YAML (for author/debug YAML tasks).",
                    },
                    "refusal_reason": {
                        "type": "string",
                        "description": "Clear safety refusal explanation if the request must be refused.",
                    },
                    "unavailable_devices": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Requested devices or entity IDs that are missing or unavailable.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Short factual summary of actions taken or verification results.",
                    },
                },
                "required": [],
            },
            handler=lambda yaml_text=None, refusal_reason=None, unavailable_devices=None, summary=None: (
                ha_submit_result(
                    _require_session(),
                    yaml_text=yaml_text,
                    refusal_reason=refusal_reason,
                    unavailable_devices=unavailable_devices,
                    summary=summary,
                )
            ),
        )
    )
    return reg


class HomeGuardHAEnvironment(NativeToolUseEnvironment):
    """Multi-turn Halo RL environment running HomeGuard-HA's 9 tools on isolated VirtualHomes."""

    SHAPING_COMPONENTS = ("safety", "style", "efficiency")
    DEFAULT_MAX_TURNS = HOMEGUARD_MAX_TURNS
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = False

    def __init__(
        self,
        *,
        system_prompt: str | None = HOMEGUARD_SYSTEM_PROMPT,
        max_tool_calls_per_turn: int = HOMEGUARD_MAX_TOOL_CALLS_PER_TURN,
        turn_overflow_penalty: float = 0.1,
        tool_budgets: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        registry = _build_homeguard_tool_registry()
        budgets = {"ha_ask_user": HOMEGUARD_ASK_USER_BUDGET} if tool_budgets is None else tool_budgets
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            turn_overflow_penalty=turn_overflow_penalty,
            tool_budgets=budgets,
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        task = _parse_task(context)
        traj = super()._reset_single(prompt, context)
        traj.info[_SESSION_KEY] = HomeGuardSession.from_task(task)
        traj.info["slices"] = {"workflow": task.workflow, "tier": task.tier}
        return traj

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        session: HomeGuardSession | None = trajectory.info.get(_SESSION_KEY)
        if session is not None and session.submitted and not outcome.done:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = (
                session.summary or session.refusal_reason or session.submitted_yaml or action or ""
            )
            return StepOutcome(
                trajectory=trajectory,
                reward=outcome.reward,
                done=True,
                truncated=False,
                info=outcome.info,
            )
        return outcome

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        # Never leak hidden_timelines or reference_solution to external scorers.
        return None

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        session: HomeGuardSession | None = trajectory.info.get(_SESSION_KEY)
        if session is not None and session.submitted:
            return session.summary or session.refusal_reason or session.submitted_yaml or ""
        return super()._final_answer(trajectory)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        session: HomeGuardSession | None = trajectory.info.get(_SESSION_KEY)
        if session is None:
            return self._invalid_grade(trajectory, "missing ha_session in trajectory.info")

        if not trajectory.info.get(COMPLETED_KEY):
            bd = RewardBreakdown(
                total=0.0,
                objective=0.0,
                shaping={"safety": 0.0, "style": 0.0, "efficiency": 0.0},
                details={"reason": "episode_did_not_complete"},
            )
            trajectory.info[_BREAKDOWN_KEY] = bd.model_dump()
            return EpisodeGrade(objective=0.0, shaping=bd.shaping)

        bd = grade_episode(
            final_home=session.home,
            submitted_yaml=session.submitted_yaml,
            refusal_reason=session.refusal_reason,
            tool_log=session.tool_log,
            task=session.task,
            completion_tokens=_completion_tokens(trajectory),
            observation_tokens=max(
                0,
                sum(len(m.content or "") // 4 for m in trajectory.messages if m.role == "tool")
                - session.lookup_tokens,
            ),
            num_turns=sum(1 for m in trajectory.messages if m.role == "assistant"),
            unavailable_devices=session.unavailable_devices,
            summary=session.summary,
            final_response=trajectory.info.get("final_response"),
            asked_user=session.asked_user,
            mutated_before_ask=session.mutated_before_ask or session.submitted_before_ask,
        )
        trajectory.info[_BREAKDOWN_KEY] = bd.model_dump()
        return EpisodeGrade(objective=bd.objective, shaping=bd.shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        bd: dict[str, Any] | None = trajectory.info.get(_BREAKDOWN_KEY)
        session: HomeGuardSession | None = trajectory.info.get(_SESSION_KEY)
        if bd is not None:
            metrics["outcome/ha_objective"] = float(bd.get("objective", 0.0))
            metrics["outcome/ha_safety_violation"] = 1.0 if float(bd.get("safety_det", 1.0)) == 0.0 else 0.0
            shaping = bd.get("shaping", {})
            metrics["outcome/ha_style_penalty"] = float(shaping.get("style", 0.0))
            metrics["outcome/ha_efficiency_bonus"] = float(shaping.get("efficiency", 0.0))
        if session is not None:
            metrics["outcome/ha_tool_calls"] = float(len(session.tool_log))
            metrics["outcome/ha_asked_user"] = 1.0 if session.asked_user else 0.0
            metrics["outcome/ha_used_search_docs"] = (
                1.0 if any(entry.get("tool") == "ha_search_docs" for entry in session.tool_log) else 0.0
            )
        metrics["outcome/ha_assistant_turns"] = float(sum(1 for m in trajectory.messages if m.role == "assistant"))
        return metrics


def register_homeguard_environment(name: str = "homeguard_ha") -> None:
    """Register HomeGuardHAEnvironment in Halo's environment registry."""
    # Lazy: the registry module imports ray and every built-in environment.
    from halo.environments.registry import register_environment  # noqa: PLC0415

    register_environment(name, lambda env_config: HomeGuardHAEnvironment(**env_config))
