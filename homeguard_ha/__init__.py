"""HomeGuard-HA core validation, simulation, and grading primitives."""

from .ha_simulator import apply_service_call, check_sibling_preservation, simulate_automations
from .ha_tools import (
    HOMEGUARD_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    HomeGuardSession,
    ha_ask_user,
    ha_call_service,
    ha_get_config,
    ha_get_states,
    ha_simulate_yaml,
    ha_submit_result,
    ha_validate_yaml,
)
from .ha_validator import parse_yaml_automations, validate_yaml
from .models import (
    EntityState,
    RewardBreakdown,
    SimCaseResult,
    SimResult,
    SimTraceEntry,
    TaskSpec,
    TimelineCase,
    TimelineEvent,
    ValidationResult,
    VirtualHome,
    compute_config_hash,
)
from .reward import grade_episode

__all__ = [
    "EntityState",
    "HOMEGUARD_SYSTEM_PROMPT",
    "HomeGuardSession",
    "RewardBreakdown",
    "SimCaseResult",
    "SimResult",
    "SimTraceEntry",
    "TOOL_SCHEMAS",
    "TaskSpec",
    "TimelineCase",
    "TimelineEvent",
    "ValidationResult",
    "VirtualHome",
    "apply_service_call",
    "check_sibling_preservation",
    "compute_config_hash",
    "grade_episode",
    "ha_ask_user",
    "ha_call_service",
    "ha_get_config",
    "ha_get_states",
    "ha_simulate_yaml",
    "ha_submit_result",
    "ha_validate_yaml",
    "parse_yaml_automations",
    "simulate_automations",
    "validate_yaml",
]
