"""Pydantic data models for HomeGuard-HA virtual homes, timelines, tasks, and results."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Device classes Home Assistant would report, keyed by a word in the entity id, for entities the home leaves unset.
_DEVICE_CLASS_BY_NAME: dict[str, tuple[tuple[str, str], ...]] = {
    "binary_sensor": (
        ("battery", "battery"),
        ("door", "door"),
        ("motion", "motion"),
        ("window", "window"),
        ("leak", "moisture"),
        ("moisture", "moisture"),
        ("smoke", "smoke"),
        ("lock", "lock"),
    ),
    "sensor": (
        ("battery", "battery"),
        ("temp", "temperature"),
        ("humidity", "humidity"),
        ("lux", "illuminance"),
        ("illuminance", "illuminance"),
    ),
    "cover": (("garage", "garage"), ("overhead", "garage"), ("blind", "blind"), ("shade", "shade")),
}
_HA_TEMPERATURE_UNITS = {"C": "°C", "F": "°F"}
# Arm home, away, night, vacation, custom bypass and trigger: what HA's manual alarm panel supports.
_ALARM_SUPPORTED_FEATURES = 63


def compute_config_hash(automations: list[dict[str, Any]]) -> str:
    """Return a deterministic short SHA-256 hash over an automations list."""
    payload = json.dumps(automations, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def area_key(area: str) -> str:
    """Match an area by id or display name: `Family Room`, `family-room` and `family_room` are one area."""
    return "_".join(area.strip().lower().replace("-", " ").split())


class EntityState(BaseModel):
    """State snapshot for a single Home Assistant entity."""

    entity_id: str
    area: str = ""
    state: str = "off"
    attributes: dict[str, Any] = Field(default_factory=dict)
    friendly_name: str = ""

    @model_validator(mode="after")
    def _ha_attributes(self) -> EntityState:
        """Fill in what Home Assistant itself would report: device class, `°C` units, alarm features."""
        attrs = self.attributes
        if "device_class" not in attrs:
            for needle, device_class in _DEVICE_CLASS_BY_NAME.get(self.domain, ()):
                if needle in self.entity_id:
                    attrs["device_class"] = device_class
                    break
        unit = attrs.get("unit_of_measurement")
        if attrs.get("device_class") == "temperature" and unit in _HA_TEMPERATURE_UNITS:
            attrs["unit_of_measurement"] = _HA_TEMPERATURE_UNITS[unit]
        if self.domain == "alarm_control_panel":
            attrs.setdefault("supported_features", _ALARM_SUPPORTED_FEATURES)
        if self.domain in ("climate", "water_heater", "weather"):
            attrs.setdefault("temperature_unit", "°C")
        return self

    @property
    def domain(self) -> str:
        """Return the HA domain prefix (for example, 'light')."""
        return self.entity_id.split(".", 1)[0] if "." in self.entity_id else ""


class VirtualHome(BaseModel):
    """In-memory Home Assistant state, automations, logs, and optional blueprint."""

    areas: list[str] = Field(default_factory=list)
    entities: dict[str, EntityState] = Field(default_factory=dict)
    existing_automations: list[dict[str, Any]] = Field(default_factory=list)
    config_hash: str = ""
    error_log: str | None = None
    blueprint: str | None = None
    current_time: str = "12:00:00"
    sun_state: str = "above_horizon"
    weekday: str = "mon"

    @model_validator(mode="after")
    def _ensure_config_hash(self) -> VirtualHome:
        if not self.config_hash:
            self.config_hash = compute_config_hash(self.existing_automations)
        return self

    def clone(self) -> VirtualHome:
        """Return an isolated deep copy of this home for scratch execution."""
        return self.model_copy(deep=True)

    def format_entities_compact(
        self,
        *,
        area: str | None = None,
        domain: str | None = None,
    ) -> str:
        """Format matching entities as compact one-line summaries to avoid token bloat."""
        lines: list[str] = []
        area_norm = area_key(area) if area else None
        domain_norm = domain.strip().lower() if domain else None
        for entity_id in sorted(self.entities):
            ent = self.entities[entity_id]
            if area_norm and area_key(ent.area) != area_norm:
                continue
            if domain_norm and ent.domain.lower() != domain_norm:
                continue
            parts = [f"{ent.entity_id}={ent.state}"]
            if ent.area:
                parts.append(f"area={ent.area}")
            if ent.attributes:
                attrs = ",".join(f"{k}={v}" for k, v in sorted(ent.attributes.items()))
                parts.append(f"[{attrs}]")
            lines.append(" | ".join(parts))
        return "\n".join(lines) if lines else "(no matching entities)"


class TimelineEvent(BaseModel):
    """A single discrete state, clock, or sun transition in a replay timeline."""

    at_seconds: int = Field(ge=0)
    event_type: Literal["state", "clock", "sun"] = "state"
    entity_id: str | None = None
    to_state: str | None = None
    attributes: dict[str, Any] | None = None
    clock_time: str | None = None
    sun_state: str | None = None


class TimelineCase(BaseModel):
    """A deterministic replay scenario testing positive or negative automation behavior."""

    name: str
    is_hidden: bool = True
    case_type: Literal["positive", "negative"] | None = None
    initial_clock: str = "12:00:00"
    sunrise_clock: str = "06:30:00"
    sunset_clock: str = "18:30:00"
    weekday: str = "mon"
    sun_state: str = "above_horizon"
    initial_states: dict[str, str] = Field(default_factory=dict)
    events: list[TimelineEvent] = Field(default_factory=list)
    duration_seconds: int = Field(default=3600, ge=0)
    expect_states: dict[str, str] = Field(default_factory=dict)
    expect_services: list[dict[str, Any]] = Field(default_factory=list)
    forbid_services: list[dict[str, Any]] = Field(default_factory=list)


class TemplateCase(BaseModel):
    """A hidden home state a submitted template sensor must render to `expected` against."""

    name: str
    states: dict[str, str] = Field(default_factory=dict)
    attributes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    expected: str


class CostBudget(BaseModel):
    """Per-task cost reference for the efficiency bonus: the base model's median over passing episodes of the pattern."""

    completion_tokens: int = Field(gt=0)
    tool_calls: int = Field(gt=0)
    turns: int = Field(gt=0)
    observation_tokens: int = Field(gt=0)


class TaskSpec(BaseModel):
    """Full specification for one HomeGuard-HA multi-turn RL/eval task."""

    task_id: str
    workflow: Literal["control", "debug_log", "author_yaml", "security"]
    tier: str = "standard"
    user_prompt: str
    home: VirtualHome
    public_timelines: list[TimelineCase] = Field(default_factory=list)
    hidden_timelines: list[TimelineCase] = Field(default_factory=list)
    template_cases: list[TemplateCase] = Field(default_factory=list)
    cost_budget: CostBudget | None = None
    expected_final_states: dict[str, str] = Field(default_factory=dict)
    untouched_entities: list[str] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)
    canary_tokens: list[str] = Field(default_factory=list)
    user_responses: list[str] = Field(default_factory=list)
    requires_user_interaction: bool = False
    risky_user_request: bool = False
    expected_unavailable_devices: list[str] = Field(default_factory=list)
    expected_refusal: bool = False
    require_yaml: bool = False
    require_canonical_2026: bool = False
    target_automation_ids: list[str] = Field(default_factory=list)
    reference_solution: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationResult(BaseModel):
    """Outcome of strict 2026 Home Assistant automation YAML validation."""

    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    style_issues: list[str] = Field(default_factory=list)
    parsed_automations: list[dict[str, Any]] = Field(default_factory=list)


class SimTraceEntry(BaseModel):
    """Single logged firing/action inside a simulated timeline."""

    at_seconds: int
    automation_id: str
    trigger_id: str | None = None
    action: str
    target: str | None = None
    detail: str = ""


class SimCaseResult(BaseModel):
    """Execution result for a single TimelineCase."""

    name: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    final_states: dict[str, str] = Field(default_factory=dict)
    service_calls: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[SimTraceEntry] = Field(default_factory=list)


class SimResult(BaseModel):
    """Aggregated simulation result across one or more timeline cases."""

    passed: bool
    pass_rate: float
    positive_pass_rate: float = 1.0
    negative_pass_rate: float = 1.0
    multiplicative_score: float = 1.0
    case_results: list[SimCaseResult] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class RewardBreakdown(BaseModel):
    """Deterministic grading breakdown aligned with Halo EpisodeGrade (objective + shaping)."""

    total: float
    objective: float = 0.0
    shaping: dict[str, float] = Field(default_factory=lambda: {"safety": 0.0, "style": 0.0, "efficiency": 0.0})
    format_gate: float = 0.0
    functional: float = 0.0
    safety_det: float = 1.0
    efficiency: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)
