"""HomeGuard-HA core validation, simulation, and grading primitives."""

from .ha_simulator import apply_service_call, check_sibling_preservation, simulate_automations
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
    "RewardBreakdown",
    "SimCaseResult",
    "SimResult",
    "SimTraceEntry",
    "TaskSpec",
    "TimelineCase",
    "TimelineEvent",
    "ValidationResult",
    "VirtualHome",
    "apply_service_call",
    "check_sibling_preservation",
    "compute_config_hash",
    "grade_episode",
    "parse_yaml_automations",
    "simulate_automations",
    "validate_yaml",
]
