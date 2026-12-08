"""The services Home Assistant 2026.12 offers in each domain a HomeGuard home uses."""

# Services Home Assistant 2026.12.0 registers per domain (its `services.yaml`); calling any other one raises
# ServiceNotFound and ends the run. `notify` is left open: its services are named after each device.
HA_SERVICES: dict[str, frozenset[str]] = {
    "light": frozenset({"toggle", "turn_off", "turn_on"}),
    "switch": frozenset({"toggle", "turn_off", "turn_on"}),
    "fan": frozenset(
        {
            "decrease_speed",
            "increase_speed",
            "oscillate",
            "set_direction",
            "set_percentage",
            "set_preset_mode",
            "toggle",
            "turn_off",
            "turn_on",
        }
    ),
    "climate": frozenset(
        {
            "set_fan_mode",
            "set_humidity",
            "set_hvac_mode",
            "set_preset_mode",
            "set_swing_horizontal_mode",
            "set_swing_mode",
            "set_temperature",
            "toggle",
            "turn_off",
            "turn_on",
        }
    ),
    "lock": frozenset({"lock", "open", "unlock"}),
    "cover": frozenset(
        {
            "close_cover",
            "close_cover_tilt",
            "open_cover",
            "open_cover_tilt",
            "set_cover_position",
            "set_cover_tilt_position",
            "stop_cover",
            "stop_cover_tilt",
            "toggle",
            "toggle_cover_tilt",
        }
    ),
    "alarm_control_panel": frozenset(
        {
            "alarm_arm_away",
            "alarm_arm_custom_bypass",
            "alarm_arm_home",
            "alarm_arm_night",
            "alarm_arm_vacation",
            "alarm_disarm",
            "alarm_trigger",
        }
    ),
    "vacuum": frozenset(
        {
            "clean_area",
            "clean_spot",
            "locate",
            "pause",
            "return_to_base",
            "send_command",
            "set_fan_speed",
            "start",
            "stop",
        }
    ),
    "media_player": frozenset(
        {
            "browse_media",
            "clear_playlist",
            "join",
            "media_next_track",
            "media_pause",
            "media_play",
            "media_play_pause",
            "media_previous_track",
            "media_seek",
            "media_stop",
            "play_media",
            "repeat_set",
            "search_media",
            "select_sound_mode",
            "select_source",
            "shuffle_set",
            "toggle",
            "turn_off",
            "turn_on",
            "unjoin",
            "volume_down",
            "volume_mute",
            "volume_set",
            "volume_up",
        }
    ),
    "input_boolean": frozenset({"reload", "toggle", "turn_off", "turn_on"}),
    "input_number": frozenset({"decrement", "increment", "reload", "set_value"}),
    "automation": frozenset({"reload", "toggle", "trigger", "turn_off", "turn_on"}),
    "homeassistant": frozenset(
        {
            "check_config",
            "reload_all",
            "reload_config_entry",
            "reload_core_config",
            "reload_custom_templates",
            "restart",
            "save_persistent_states",
            "set_location",
            "stop",
            "toggle",
            "turn_off",
            "turn_on",
            "update_entity",
        }
    ),
    "persistent_notification": frozenset({"create", "dismiss", "dismiss_all"}),
    "scene": frozenset({"apply", "create", "delete", "reload", "turn_on"}),
    "script": frozenset({"reload", "toggle", "turn_off", "turn_on"}),
    "input_select": frozenset(
        {"reload", "select_first", "select_last", "select_next", "select_option", "select_previous", "set_options"}
    ),
    "input_button": frozenset({"press", "reload"}),
    "button": frozenset({"press"}),
    "water_heater": frozenset({"set_away_mode", "set_operation_mode", "set_temperature", "turn_off", "turn_on"}),
    "humidifier": frozenset({"set_humidity", "set_mode", "toggle", "turn_off", "turn_on"}),
    "siren": frozenset({"toggle", "turn_off", "turn_on"}),
    "timer": frozenset({"cancel", "change", "finish", "pause", "reload", "start"}),
    "counter": frozenset({"decrement", "increment", "reset", "set_value"}),
    "valve": frozenset({"close_valve", "open_valve", "set_valve_position", "stop_valve", "toggle"}),
    "schedule": frozenset({"get_schedule", "reload"}),
    "input_text": frozenset({"reload", "set_value"}),
    "input_datetime": frozenset({"reload", "set_datetime"}),
}
