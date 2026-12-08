"""Home Assistant 2026.12's purpose-specific triggers and conditions (`door.opened`, `light.is_on`, ...).

Each name maps to the entities it targets and the value it tracks; the functions decide when one fires or holds,
following `homeassistant.helpers.trigger` / `.condition` of the 2026.12.0 release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

EXCLUDED_STATES = frozenset({"unavailable", "unknown"})
TRIGGER_BEHAVIORS = {"each": "each", "first": "first", "all": "all", "any": "each", "last": "all"}
CONDITION_BEHAVIORS = frozenset({"any", "all"})
THRESHOLD_TYPES = frozenset({"above", "below", "between", "outside", "any"})
_TEMPERATURE_TO_C = {"°C": lambda v: v, "°F": lambda v: (v - 32.0) * 5.0 / 9.0, "K": lambda v: v - 273.15}
_POWER_TO_W = {"mW": 1e-3, "W": 1.0, "kW": 1e3, "MW": 1e6, "GW": 1e9, "TW": 1e12, "BTU/h": 0.29307107}
HVAC_MODES = frozenset({"off", "heat", "cool", "heat_cool", "auto", "dry", "fan_only"})
# Every purpose-specific trigger name Home Assistant 2026.12.0 registers (its components' `triggers.yaml`).
HA_TRIGGER_NAMES = frozenset(
    {
        "air_quality.co2_changed",
        "air_quality.co2_crossed_threshold",
        "air_quality.co_changed",
        "air_quality.co_cleared",
        "air_quality.co_crossed_threshold",
        "air_quality.co_detected",
        "air_quality.gas_cleared",
        "air_quality.gas_detected",
        "air_quality.n2o_changed",
        "air_quality.n2o_crossed_threshold",
        "air_quality.no2_changed",
        "air_quality.no2_crossed_threshold",
        "air_quality.no_changed",
        "air_quality.no_crossed_threshold",
        "air_quality.ozone_changed",
        "air_quality.ozone_crossed_threshold",
        "air_quality.pm10_changed",
        "air_quality.pm10_crossed_threshold",
        "air_quality.pm1_changed",
        "air_quality.pm1_crossed_threshold",
        "air_quality.pm25_changed",
        "air_quality.pm25_crossed_threshold",
        "air_quality.pm4_changed",
        "air_quality.pm4_crossed_threshold",
        "air_quality.radon_changed",
        "air_quality.radon_crossed_threshold",
        "air_quality.smoke_cleared",
        "air_quality.smoke_detected",
        "air_quality.so2_changed",
        "air_quality.so2_crossed_threshold",
        "air_quality.voc_changed",
        "air_quality.voc_crossed_threshold",
        "air_quality.voc_ratio_changed",
        "air_quality.voc_ratio_crossed_threshold",
        "alarm_control_panel.armed",
        "alarm_control_panel.armed_away",
        "alarm_control_panel.armed_home",
        "alarm_control_panel.armed_night",
        "alarm_control_panel.armed_vacation",
        "alarm_control_panel.disarmed",
        "alarm_control_panel.triggered",
        "assist_satellite.idle",
        "assist_satellite.listening",
        "assist_satellite.processing",
        "assist_satellite.responding",
        "battery.became_low",
        "battery.level_changed",
        "battery.level_crossed_threshold",
        "battery.no_longer_low",
        "battery.started_charging",
        "battery.stopped_charging",
        "button.held",
        "button.hold_ended",
        "button.pressed",
        "calendar.event_ended",
        "calendar.event_started",
        "climate.hvac_mode_changed",
        "climate.started_cooling",
        "climate.started_drying",
        "climate.started_heating",
        "climate.target_humidity_changed",
        "climate.target_humidity_crossed_threshold",
        "climate.target_temperature_changed",
        "climate.target_temperature_crossed_threshold",
        "climate.turned_off",
        "climate.turned_on",
        "counter.decremented",
        "counter.incremented",
        "counter.maximum_reached",
        "counter.minimum_reached",
        "counter.reset",
        "cover.awning_closed",
        "cover.awning_opened",
        "cover.blind_closed",
        "cover.blind_opened",
        "cover.curtain_closed",
        "cover.curtain_opened",
        "cover.shade_closed",
        "cover.shade_opened",
        "cover.shutter_closed",
        "cover.shutter_opened",
        "door.closed",
        "door.opened",
        "doorbell.rang",
        "event.received",
        "fan.turned_off",
        "fan.turned_on",
        "fumis.fuel_became_low",
        "garage_door.closed",
        "garage_door.opened",
        "gate.closed",
        "gate.opened",
        "homeassistant.host_reboot_required",
        "homeassistant.restart_required",
        "homeassistant.updated",
        "humidifier.mode_changed",
        "humidifier.started_drying",
        "humidifier.started_humidifying",
        "humidifier.turned_off",
        "humidifier.turned_on",
        "humidity.changed",
        "humidity.crossed_threshold",
        "illuminance.changed",
        "illuminance.cleared",
        "illuminance.crossed_threshold",
        "illuminance.detected",
        "knx.telegram",
        "lawn_mower.became_idle",
        "lawn_mower.errored",
        "lawn_mower.paused_mowing",
        "lawn_mower.returned_to_dock",
        "lawn_mower.started_mowing",
        "lawn_mower.started_returning",
        "light.brightness_changed",
        "light.brightness_crossed_threshold",
        "light.turned_off",
        "light.turned_on",
        "lock.jammed",
        "lock.locked",
        "lock.opened",
        "lock.unlocked",
        "media_player.muted",
        "media_player.paused_playing",
        "media_player.started_playing",
        "media_player.stopped_playing",
        "media_player.turned_off",
        "media_player.turned_on",
        "media_player.unmuted",
        "media_player.volume_changed",
        "media_player.volume_crossed_threshold",
        "moisture.changed",
        "moisture.cleared",
        "moisture.crossed_threshold",
        "moisture.detected",
        "moon.phase_changed",
        "motion.cleared",
        "motion.detected",
        "occupancy.cleared",
        "occupancy.detected",
        "power.changed",
        "power.crossed_threshold",
        "remote.turned_off",
        "remote.turned_on",
        "scene.activated",
        "schedule.block_ended",
        "schedule.block_started",
        "select.selection_changed",
        "siren.turned_off",
        "siren.turned_on",
        "sun.blue_hour_ended",
        "sun.blue_hour_started",
        "sun.dawn",
        "sun.dusk",
        "sun.elevation_changed",
        "sun.elevation_crossed_threshold",
        "sun.golden_hour_ended",
        "sun.golden_hour_started",
        "sun.midnight_sun_ended",
        "sun.midnight_sun_started",
        "sun.polar_night_ended",
        "sun.polar_night_started",
        "sun.solar_midnight",
        "sun.solar_noon",
        "sun.sunrise",
        "sun.sunset",
        "switch.turned_off",
        "switch.turned_on",
        "temperature.changed",
        "temperature.crossed_threshold",
        "text.changed",
        "timer.cancelled",
        "timer.finished",
        "timer.paused",
        "timer.remaining_time_reached",
        "timer.restarted",
        "timer.started",
        "timer_list.timer_cancelled",
        "timer_list.timer_created",
        "timer_list.timer_finished",
        "timer_list.timer_paused",
        "timer_list.timer_time_changed",
        "timer_list.timer_unpaused",
        "todo.item_added",
        "todo.item_completed",
        "todo.item_removed",
        "update.became_available",
        "vacuum.errored",
        "vacuum.paused_cleaning",
        "vacuum.returned_to_dock",
        "vacuum.started_cleaning",
        "vacuum.started_returning",
        "valve.closed",
        "valve.opened",
        "vibration.cleared",
        "vibration.detected",
        "water_heater.operation_mode_changed",
        "water_heater.target_temperature_changed",
        "water_heater.target_temperature_crossed_threshold",
        "water_heater.turned_off",
        "water_heater.turned_on",
        "webostv.turn_on",
        "window.closed",
        "window.opened",
        "zone.entered",
        "zone.left",
        "zone.occupancy_cleared",
        "zone.occupancy_detected",
        "zwave_js.event",
        "zwave_js.value_updated",
    }
)
# Every purpose-specific condition name Home Assistant 2026.12.0 registers (its components' `conditions.yaml`).
HA_CONDITION_NAMES = frozenset(
    {
        "air_quality.is_co2_value",
        "air_quality.is_co_cleared",
        "air_quality.is_co_detected",
        "air_quality.is_co_value",
        "air_quality.is_gas_cleared",
        "air_quality.is_gas_detected",
        "air_quality.is_n2o_value",
        "air_quality.is_no2_value",
        "air_quality.is_no_value",
        "air_quality.is_ozone_value",
        "air_quality.is_pm10_value",
        "air_quality.is_pm1_value",
        "air_quality.is_pm25_value",
        "air_quality.is_pm4_value",
        "air_quality.is_radon_value",
        "air_quality.is_smoke_cleared",
        "air_quality.is_smoke_detected",
        "air_quality.is_so2_value",
        "air_quality.is_voc_ratio_value",
        "air_quality.is_voc_value",
        "alarm_control_panel.is_armed",
        "alarm_control_panel.is_armed_away",
        "alarm_control_panel.is_armed_home",
        "alarm_control_panel.is_armed_night",
        "alarm_control_panel.is_armed_vacation",
        "alarm_control_panel.is_disarmed",
        "alarm_control_panel.is_triggered",
        "assist_satellite.is_idle",
        "assist_satellite.is_listening",
        "assist_satellite.is_processing",
        "assist_satellite.is_responding",
        "battery.is_charging",
        "battery.is_level",
        "battery.is_low",
        "battery.is_not_charging",
        "battery.is_not_low",
        "button.is_being_held",
        "calendar.is_event_active",
        "climate.is_cooling",
        "climate.is_drying",
        "climate.is_heating",
        "climate.is_hvac_mode",
        "climate.is_off",
        "climate.is_on",
        "climate.is_target_humidity",
        "climate.is_target_temperature",
        "counter.is_value",
        "cover.awning_is_closed",
        "cover.awning_is_open",
        "cover.blind_is_closed",
        "cover.blind_is_open",
        "cover.curtain_is_closed",
        "cover.curtain_is_open",
        "cover.shade_is_closed",
        "cover.shade_is_open",
        "cover.shutter_is_closed",
        "cover.shutter_is_open",
        "door.is_closed",
        "door.is_open",
        "fan.is_off",
        "fan.is_on",
        "garage_door.is_closed",
        "garage_door.is_open",
        "gate.is_closed",
        "gate.is_open",
        "homeassistant.host_reboot_required",
        "homeassistant.restart_required",
        "humidifier.is_drying",
        "humidifier.is_humidifying",
        "humidifier.is_mode",
        "humidifier.is_off",
        "humidifier.is_on",
        "humidifier.is_target_humidity",
        "humidity.is_value",
        "illuminance.is_detected",
        "illuminance.is_not_detected",
        "illuminance.is_value",
        "lawn_mower.is_docked",
        "lawn_mower.is_encountering_an_error",
        "lawn_mower.is_idle",
        "lawn_mower.is_mowing",
        "lawn_mower.is_paused",
        "lawn_mower.is_returning",
        "light.is_brightness",
        "light.is_off",
        "light.is_on",
        "lock.is_jammed",
        "lock.is_locked",
        "lock.is_open",
        "lock.is_unlocked",
        "media_player.is_current_source",
        "media_player.is_muted",
        "media_player.is_not_playing",
        "media_player.is_off",
        "media_player.is_on",
        "media_player.is_paused",
        "media_player.is_playing",
        "media_player.is_unmuted",
        "media_player.is_volume",
        "moisture.is_detected",
        "moisture.is_not_detected",
        "moisture.is_value",
        "moon.is_phase",
        "moon.is_waning",
        "moon.is_waxing",
        "motion.is_detected",
        "motion.is_not_detected",
        "occupancy.is_detected",
        "occupancy.is_not_detected",
        "power.is_value",
        "remote.is_off",
        "remote.is_on",
        "schedule.is_off",
        "schedule.is_on",
        "select.is_option_selected",
        "siren.is_off",
        "siren.is_on",
        "sun.elevation",
        "sun.is_ascending",
        "sun.is_blue_hour",
        "sun.is_descending",
        "sun.is_evening_twilight",
        "sun.is_golden_hour",
        "sun.is_midnight_sun",
        "sun.is_morning_twilight",
        "sun.is_night",
        "sun.is_polar_night",
        "sun.is_set",
        "sun.is_up",
        "switch.is_off",
        "switch.is_on",
        "temperature.is_value",
        "text.is_equal_to",
        "timer.is_active",
        "timer.is_idle",
        "timer.is_paused",
        "todo.all_completed",
        "todo.incomplete",
        "update.is_available",
        "update.is_not_available",
        "vacuum.is_cleaning",
        "vacuum.is_docked",
        "vacuum.is_encountering_an_error",
        "vacuum.is_paused",
        "vacuum.is_returning",
        "valve.is_closed",
        "valve.is_open",
        "vibration.is_detected",
        "vibration.is_not_detected",
        "water_heater.is_off",
        "water_heater.is_on",
        "water_heater.is_operation_mode",
        "water_heater.is_target_temperature",
        "window.is_closed",
        "window.is_open",
        "zone.in_zone",
        "zone.not_in_zone",
        "zone.occupancy_is_detected",
        "zone.occupancy_is_not_detected",
        "zwave_js.config_parameter",
        "zwave_js.node_status",
        "zwave_js.value",
    }
)

Kind = Literal["state", "transition", "opening", "numeric", "muted", "schedule_block", "hvac_mode"]
Numeric = Literal["changed", "crossed", "is"]


@dataclass(frozen=True)
class Source:
    """An entity the name applies to: its domain, required device class (None: any) and tracked attribute."""

    domain: str
    device_class: str | None = None
    attribute: str | None = None


@dataclass(frozen=True)
class PurposeSpec:
    kind: Kind
    sources: tuple[Source, ...]
    values: frozenset[Any] = frozenset()
    from_values: frozenset[Any] = frozenset()
    numeric: Numeric | None = None
    unit: str | None = None
    scale: float = 1.0


@dataclass(frozen=True)
class Snapshot:
    state: str
    attributes: dict[str, Any]


def _states(kind: Kind, sources: tuple[Source, ...], *values: str, sources_from: tuple[str, ...] = ()) -> PurposeSpec:
    return PurposeSpec(kind, sources, frozenset(values), frozenset(sources_from))


def _num(sources: tuple[Source, ...], numeric: Numeric, unit: str | None = None, scale: float = 1.0) -> PurposeSpec:
    return PurposeSpec("numeric", sources, numeric=numeric, unit=unit, scale=scale)


def _src(domain: str, device_class: str | None = None, attribute: str | None = None) -> tuple[Source, ...]:
    return (Source(domain, device_class, attribute),)


_OPENINGS = {
    "door": (Source("binary_sensor", "door"), Source("cover", "door")),
    "window": (Source("binary_sensor", "window"), Source("cover", "window")),
    "garage_door": (Source("binary_sensor", "garage_door"), Source("cover", "garage")),
    **{f"cover.{c}": (Source("cover", c),) for c in ("awning", "blind", "curtain", "shade", "shutter")},
}
_BINARY = {
    "motion": ("motion", "detected", "cleared", "is_detected", "is_not_detected"),
    "occupancy": ("occupancy", "detected", "cleared", "is_detected", "is_not_detected"),
    "illuminance": ("light", "detected", "cleared", "is_detected", "is_not_detected"),
    "moisture": ("moisture", "detected", "cleared", "is_detected", "is_not_detected"),
    "vibration": ("vibration", "detected", "cleared", "is_detected", "is_not_detected"),
    "air_quality": ("smoke", "smoke_detected", "smoke_cleared", "is_smoke_detected", "is_smoke_cleared"),
}
_ON_OFF = {
    "light": _src("light"),
    "switch": (Source("switch"), Source("input_boolean")),
    "fan": _src("fan"),
}
_ARMED = ("armed_away", "armed_custom_bypass", "armed_home", "armed_night", "armed_vacation")
_ALARM_FEATURE = {"armed_home": 1, "armed_away": 2, "armed_night": 4, "armed_vacation": 32}
_MEDIA_ON = ("buffering", "idle", "on", "paused", "playing")
_CLIMATE_ON = ("auto", "cool", "dry", "fan_only", "heat", "heat_cool")
_TEMPERATURE = (
    Source("climate", None, "current_temperature"),
    Source("sensor", "temperature"),
    Source("water_heater", None, "current_temperature"),
    Source("weather", None, "temperature"),
)
_HUMIDITY = (
    Source("climate", None, "current_humidity"),
    Source("humidifier", None, "current_humidity"),
    Source("sensor", "humidity"),
    Source("weather", None, "humidity"),
)


def _build_triggers() -> dict[str, PurposeSpec]:
    out: dict[str, PurposeSpec] = {}
    for name, sources in _OPENINGS.items():
        prefix = f"{name}_" if name.startswith("cover.") else f"{name}."
        out[f"{prefix}opened"] = _states("opening", sources, "open")
        out[f"{prefix}closed"] = _states("opening", sources, "closed")
    for comp, (dc, on, off, _, _) in _BINARY.items():
        out[f"{comp}.{on}"] = _states("state", _src("binary_sensor", dc), "on")
        out[f"{comp}.{off}"] = _states("state", _src("binary_sensor", dc), "off")
    out["battery.became_low"] = _states("state", _src("binary_sensor", "battery"), "on")
    out["battery.no_longer_low"] = _states("state", _src("binary_sensor", "battery"), "off")
    out["battery.started_charging"] = _states("state", _src("binary_sensor", "battery_charging"), "on")
    out["battery.stopped_charging"] = _states("state", _src("binary_sensor", "battery_charging"), "off")
    for comp, sources in _ON_OFF.items():
        out[f"{comp}.turned_on"] = _states("state", sources, "on")
        out[f"{comp}.turned_off"] = _states("state", sources, "off")
    for key, state in (("jammed", "jammed"), ("locked", "locked"), ("opened", "open"), ("unlocked", "unlocked")):
        out[f"lock.{key}"] = _states("state", _src("lock"), state)
    alarm = _src("alarm_control_panel")
    out["alarm_control_panel.armed"] = _states(
        "transition", alarm, *_ARMED, sources_from=("arming", "disarmed", "disarming", "pending", "triggered")
    )
    for state in (*_ALARM_FEATURE, "disarmed", "triggered"):
        out[f"alarm_control_panel.{state}"] = _states("state", alarm, state)
    for key, state in (
        ("started_cleaning", "cleaning"),
        ("paused_cleaning", "paused"),
        ("started_returning", "returning"),
        ("returned_to_dock", "docked"),
        ("errored", "error"),
    ):
        out[f"vacuum.{key}"] = _states("state", _src("vacuum"), state)
    media = _src("media_player")
    out["media_player.turned_on"] = _states("transition", media, *_MEDIA_ON, sources_from=("off",))
    out["media_player.turned_off"] = _states("transition", media, "off", sources_from=_MEDIA_ON)
    out["media_player.started_playing"] = _states(
        "transition", media, "buffering", "playing", sources_from=("idle", "off", "on", "paused")
    )
    out["media_player.paused_playing"] = _states("transition", media, "paused", sources_from=("buffering", "playing"))
    out["media_player.stopped_playing"] = _states(
        "transition", media, "idle", "off", "on", sources_from=("buffering", "paused", "playing")
    )
    out["media_player.muted"] = PurposeSpec("muted", media, frozenset({True}))
    out["media_player.unmuted"] = PurposeSpec("muted", media, frozenset({False}))
    climate = _src("climate")
    out["climate.turned_on"] = _states("transition", climate, *_CLIMATE_ON, sources_from=("off",))
    out["climate.turned_off"] = _states("state", climate, "off")
    out["climate.hvac_mode_changed"] = PurposeSpec("hvac_mode", climate)
    for key, action in (("started_heating", "heating"), ("started_cooling", "cooling"), ("started_drying", "drying")):
        out[f"climate.{key}"] = _states("state", _src("climate", None, "hvac_action"), action)
    out["schedule.block_started"] = PurposeSpec("schedule_block", _src("schedule"), frozenset({"on"}))
    out["schedule.block_ended"] = _states("state", _src("schedule"), "off")
    for numeric in ("changed", "crossed"):
        suffix = "changed" if numeric == "changed" else "crossed_threshold"
        out[f"battery.level_{suffix}"] = _num(_src("sensor", "battery"), numeric, "%")
        out[f"light.brightness_{suffix}"] = _num(_src("light", None, "brightness"), numeric, scale=100 / 255)
        out[f"media_player.volume_{suffix}"] = _num(_src("media_player", None, "volume_level"), numeric, scale=100)
        out[f"climate.target_temperature_{suffix}"] = _num(_src("climate", None, "temperature"), numeric, "°C")
        out[f"climate.target_humidity_{suffix}"] = _num(_src("climate", None, "humidity"), numeric)
        out[f"temperature.{suffix}"] = _num(_TEMPERATURE, numeric, "°C")
        out[f"humidity.{suffix}"] = _num(_HUMIDITY, numeric, "%")
        out[f"moisture.{suffix}"] = _num(_src("sensor", "moisture"), numeric, "%")
        out[f"illuminance.{suffix}"] = _num(_src("sensor", "illuminance"), numeric, "lx")
        out[f"power.{suffix}"] = _num(_src("sensor", "power"), numeric, "W")
    return out


def _build_conditions() -> dict[str, PurposeSpec]:
    out: dict[str, PurposeSpec] = {}
    for name, sources in _OPENINGS.items():
        prefix = f"{name}_" if name.startswith("cover.") else f"{name}."
        out[f"{prefix}is_open"] = _states("opening", sources, "open")
        out[f"{prefix}is_closed"] = _states("opening", sources, "closed")
    for comp, (dc, _, _, on, off) in _BINARY.items():
        out[f"{comp}.{on}"] = _states("state", _src("binary_sensor", dc), "on")
        out[f"{comp}.{off}"] = _states("state", _src("binary_sensor", dc), "off")
    out["battery.is_low"] = _states("state", _src("binary_sensor", "battery"), "on")
    out["battery.is_not_low"] = _states("state", _src("binary_sensor", "battery"), "off")
    out["battery.is_charging"] = _states("state", _src("binary_sensor", "battery_charging"), "on")
    out["battery.is_not_charging"] = _states("state", _src("binary_sensor", "battery_charging"), "off")
    out["battery.is_level"] = _num(_src("sensor", "battery"), "is", "%")
    for comp, sources in _ON_OFF.items():
        out[f"{comp}.is_on"] = _states("state", sources, "on")
        out[f"{comp}.is_off"] = _states("state", sources, "off")
    out["light.is_brightness"] = _num(_src("light", None, "brightness"), "is", scale=100 / 255)
    for state in ("jammed", "locked", "open", "unlocked"):
        out[f"lock.is_{state}"] = _states("state", _src("lock"), state)
    alarm = _src("alarm_control_panel")
    out["alarm_control_panel.is_armed"] = _states("state", alarm, *_ARMED)
    for state in (*_ALARM_FEATURE, "disarmed", "triggered"):
        out[f"alarm_control_panel.is_{state}"] = _states("state", alarm, state)
    for key, state in (
        ("is_cleaning", "cleaning"),
        ("is_docked", "docked"),
        ("is_paused", "paused"),
        ("is_returning", "returning"),
        ("is_encountering_an_error", "error"),
    ):
        out[f"vacuum.{key}"] = _states("state", _src("vacuum"), state)
    media = _src("media_player")
    out["media_player.is_on"] = _states("state", media, *_MEDIA_ON)
    out["media_player.is_off"] = _states("state", media, "off")
    out["media_player.is_playing"] = _states("state", media, "playing")
    out["media_player.is_paused"] = _states("state", media, "paused")
    out["media_player.is_not_playing"] = _states("state", media, "buffering", "idle", "off", "on", "paused")
    out["media_player.is_muted"] = PurposeSpec("muted", media, frozenset({True}))
    out["media_player.is_unmuted"] = PurposeSpec("muted", media, frozenset({False}))
    out["media_player.is_volume"] = _num(_src("media_player", None, "volume_level"), "is", scale=100)
    climate = _src("climate")
    out["climate.is_on"] = _states("state", climate, *_CLIMATE_ON)
    out["climate.is_off"] = _states("state", climate, "off")
    out["climate.is_hvac_mode"] = PurposeSpec("hvac_mode", climate)
    for key, action in (("is_heating", "heating"), ("is_cooling", "cooling"), ("is_drying", "drying")):
        out[f"climate.{key}"] = _states("state", _src("climate", None, "hvac_action"), action)
    out["climate.is_target_temperature"] = _num(_src("climate", None, "temperature"), "is", "°C")
    out["climate.is_target_humidity"] = _num(_src("climate", None, "humidity"), "is")
    out["schedule.is_on"] = _states("state", _src("schedule"), "on")
    out["schedule.is_off"] = _states("state", _src("schedule"), "off")
    out["temperature.is_value"] = _num(_TEMPERATURE, "is", "°C")
    out["humidity.is_value"] = _num(_HUMIDITY, "is", "%")
    out["moisture.is_value"] = _num(_src("sensor", "moisture"), "is", "%")
    out["illuminance.is_value"] = _num(_src("sensor", "illuminance"), "is", "lx")
    out["power.is_value"] = _num(_src("sensor", "power"), "is", "W")
    return out


PURPOSE_TRIGGERS = _build_triggers()
PURPOSE_CONDITIONS = _build_conditions()


def snapshot_of(entity_id: str, state: str, attributes: dict[str, Any]) -> Snapshot:
    """The state HA reports for an entity, with the `is_closed` every cover carries."""
    attrs = dict(attributes)
    if entity_id.startswith("cover."):
        attrs["is_closed"] = {"closed": True, "open": False}.get(state)
    return Snapshot(state, attrs)


def _source_for(spec: PurposeSpec, entity_id: str, attributes: dict[str, Any]) -> Source | None:
    domain = entity_id.split(".", 1)[0]
    for src in spec.sources:
        if src.domain == domain and (src.device_class is None or attributes.get("device_class") == src.device_class):
            return src
    return None


def applies_to(spec: PurposeSpec, entity_id: str, snap: Snapshot | None, options: dict[str, Any]) -> bool:
    """Whether the entity is one this name targets and counts (HA's domain filter plus `_should_include`)."""
    if snap is None or snap.state in EXCLUDED_STATES:
        return False
    src = _source_for(spec, entity_id, snap.attributes)
    if src is None:
        return False
    if spec.kind == "muted":
        return "is_volume_muted" in snap.attributes or "volume_level" in snap.attributes
    if src.attribute is not None and spec.kind == "numeric" and snap.attributes.get(src.attribute) is None:
        return src.attribute == "brightness"
    if entity_id.startswith("alarm_control_panel.") and spec.values and len(spec.values) == 1:
        (state,) = spec.values
        bit = _ALARM_FEATURE.get(state)
        if bit is not None and not int(snap.attributes.get("supported_features") or 0) & bit:
            return False
    return True


def _tracked(spec: PurposeSpec, entity_id: str, snap: Snapshot) -> Any:
    src = _source_for(spec, entity_id, snap.attributes)
    if src is None:
        return None
    if spec.kind == "opening":
        if src.domain == "binary_sensor":
            return {"on": "open", "off": "closed"}.get(snap.state)
        closed = snap.attributes.get("is_closed")
        return None if closed is None else ("closed" if closed else "open")
    if spec.kind == "muted":
        return snap.attributes.get("is_volume_muted") is True or snap.attributes.get("volume_level") == 0
    return snap.attributes.get(src.attribute) if src.attribute else snap.state


def _to_base_unit(value: float, unit: str | None, base: str | None) -> float | None:
    if base == "°C":
        conv = _TEMPERATURE_TO_C.get(unit or "")
        return None if conv is None else conv(value)
    if base == "W":
        factor = _POWER_TO_W.get(unit or "")
        return None if factor is None else value * factor
    return value


def _numeric_value(spec: PurposeSpec, entity_id: str, snap: Snapshot) -> float | None:
    src = _source_for(spec, entity_id, snap.attributes)
    raw = _tracked(spec, entity_id, snap)
    try:
        value = float(raw) * spec.scale
    except (TypeError, ValueError):
        return None
    if src is None:
        return None
    if spec.unit in ("°C", "W"):
        # Climate, water_heater and weather entities state their own `temperature_unit`; sensors use their unit.
        unit_key = "temperature_unit" if src.attribute is not None and spec.unit == "°C" else "unit_of_measurement"
        return _to_base_unit(value, snap.attributes.get(unit_key), spec.unit)
    if spec.unit is not None and src.attribute is None and snap.attributes.get("unit_of_measurement") != spec.unit:
        return None
    return value


def _threshold_entry(entry: Any, spec: PurposeSpec, lookup: Any) -> float | None:
    if not isinstance(entry, dict):
        return None
    choice = entry.get("active_choice") or ("entity" if "entity" in entry else "number")
    if choice == "entity":
        snap = lookup(str(entry.get("entity")))
        if snap is None:
            return None
        try:
            value = float(snap.state)
        except (TypeError, ValueError):
            return None
        unit = snap.attributes.get("unit_of_measurement")
        if spec.unit in ("°C", "W"):
            return _to_base_unit(value, unit, spec.unit)
        if spec.unit is not None and unit != spec.unit:
            return None
        return value
    try:
        value = float(entry.get("number"))
    except (TypeError, ValueError):
        return None
    if spec.unit in ("°C", "W"):
        return _to_base_unit(value, entry.get("unit_of_measurement"), spec.unit)
    return value


def _in_threshold(value: float, threshold: dict[str, Any], spec: PurposeSpec, lookup: Any) -> bool:
    kind = threshold.get("type")
    if kind == "any":
        return True
    if kind in ("above", "below"):
        limit = _threshold_entry(threshold.get("value"), spec, lookup)
        if limit is None:
            return False
        return value > limit if kind == "above" else value < limit
    low = _threshold_entry(threshold.get("value_min"), spec, lookup)
    high = _threshold_entry(threshold.get("value_max"), spec, lookup)
    if low is None or high is None:
        return False
    inside = low <= value <= high
    return inside if kind == "between" else not inside


def holds(spec: PurposeSpec, entity_id: str, snap: Snapshot, options: dict[str, Any], lookup: Any) -> bool:
    """HA's `is_valid_state`: the entity is in the state the name describes."""
    if spec.kind == "numeric":
        value = _numeric_value(spec, entity_id, snap)
        threshold = options.get("threshold")
        return value is not None and isinstance(threshold, dict) and _in_threshold(value, threshold, spec, lookup)
    if spec.kind == "hvac_mode":
        return snap.state in {str(m) for m in _as_list(options.get("hvac_mode"))}
    if spec.kind == "schedule_block":
        return snap.state == "on"
    return _tracked(spec, entity_id, snap) in spec.values


def _transition_ok(
    spec: PurposeSpec, entity_id: str, old: Snapshot, new: Snapshot, options: dict[str, Any], lookup: Any
) -> bool:
    if spec.kind == "numeric":
        if spec.numeric == "crossed":
            return not holds(spec, entity_id, old, options, lookup)
        return _tracked(spec, entity_id, old) != _tracked(spec, entity_id, new)
    if spec.kind == "schedule_block":
        return old.state in ("off", "on") and old.attributes.get("next_event") != new.attributes.get("next_event")
    old_value, new_value = _tracked(spec, entity_id, old), _tracked(spec, entity_id, new)
    if spec.kind == "muted":
        return old_value != new_value
    if spec.kind == "transition":
        return old_value != new_value and old_value in spec.from_values
    if spec.kind == "hvac_mode":
        modes = {str(m) for m in _as_list(options.get("hvac_mode"))}
        return old_value != new_value and old_value not in modes
    return old_value != new_value and old_value not in spec.values


def trigger_fires(
    spec: PurposeSpec,
    entity_id: str,
    old: Snapshot | None,
    new: Snapshot | None,
    options: dict[str, Any],
    targeted: dict[str, Snapshot | None],
    lookup: Any,
) -> bool:
    """One targeted entity changed: does the trigger fire, given behavior each/first/all over `targeted`?"""
    if old is None or new is None or new.state in EXCLUDED_STATES or old.state in EXCLUDED_STATES:
        return False
    if _source_for(spec, entity_id, new.attributes) is None:
        return False
    if spec.kind == "muted" and not applies_to(spec, entity_id, new, options):
        return False
    if not holds(spec, entity_id, new, options, lookup) or not _transition_ok(
        spec, entity_id, old, new, options, lookup
    ):
        return False
    behavior = trigger_behavior(options)
    if behavior == "each" or spec.numeric == "changed":
        return True
    counted = [eid for eid, snap in targeted.items() if applies_to(spec, eid, snap, options)]
    matches = sum(1 for eid in counted if holds(spec, eid, targeted[eid], options, lookup))
    return matches == len(counted) if behavior == "all" else matches == 1


def combined_still_holds(
    spec: PurposeSpec, behavior: str, options: dict[str, Any], targeted: dict[str, Snapshot | None], lookup: Any
) -> bool:
    """Whether a pending first/all `for:` timer survives a change to the targeted entities."""
    counted = [eid for eid, snap in targeted.items() if applies_to(spec, eid, snap, options)]
    matches = sum(1 for eid in counted if holds(spec, eid, targeted[eid], options, lookup))
    return matches >= 1 if behavior == "first" else bool(counted) and matches == len(counted)


def trigger_behavior(options: dict[str, Any]) -> str:
    return TRIGGER_BEHAVIORS.get(str(options.get("behavior", "each")), "each")


def condition_holds(
    spec: PurposeSpec,
    options: dict[str, Any],
    targeted: dict[str, Snapshot | None],
    held_for: dict[str, float],
    lookup: Any,
    for_seconds: float,
) -> bool:
    """HA's purpose condition: any/all over the counted targeted entities, each valid for at least `for`."""
    counted = [eid for eid, snap in targeted.items() if applies_to(spec, eid, snap, options)]

    def ok(eid: str) -> bool:
        snap = targeted[eid]
        return snap is not None and holds(spec, eid, snap, options, lookup) and held_for.get(eid, 0.0) >= for_seconds

    if str(options.get("behavior", "any")) == "all":
        return all(ok(eid) for eid in counted)
    return any(ok(eid) for eid in counted)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [] if value is None else [value]
