from __future__ import annotations

from typing import Any, Dict, List


SUPPORTED_SENSOR_TYPES = {
    "sensor.visual",
    "sensor.audio",
    "sensor.tactile",
    "sensor.olfactory",
    "world.state",
}


def _type_name(expected_type: Any) -> str:
    if isinstance(expected_type, tuple):
        return " or ".join(t.__name__ for t in expected_type)
    return expected_type.__name__


def _require_type(payload: Dict[str, Any], key: str, expected_type: Any) -> None:
    if key not in payload:
        raise ValueError(f"missing required field '{key}'")
    if not isinstance(payload[key], expected_type):
        exp = _type_name(expected_type)
        got = type(payload[key]).__name__
        raise ValueError(f"field '{key}' must be {exp}, got {got}")


def validate_sensor_event(event: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(event, dict):
        raise ValueError("event must be an object")
    _require_type(event, "type", str)
    event_type = event["type"]
    if event_type not in SUPPORTED_SENSOR_TYPES:
        raise ValueError(f"unsupported event type '{event_type}'")

    if event_type == "sensor.visual":
        _require_type(event, "frame_id", int)
        _require_type(event, "detected_objects", list)
        _require_type(event, "camera_pose", dict)
    elif event_type == "sensor.audio":
        _require_type(event, "sound_events", list)
        if "speech_text" in event and not isinstance(event["speech_text"], str):
            raise ValueError("field 'speech_text' must be str when provided")
    elif event_type == "sensor.tactile":
        _require_type(event, "collision_events", list)
        _require_type(event, "contact_force", (int, float))
        _require_type(event, "material_tags", list)
    elif event_type == "sensor.olfactory":
        _require_type(event, "gas_type", str)
        _require_type(event, "concentration", (int, float))
        _require_type(event, "threshold_flags", list)
    elif event_type == "world.state":
        _require_type(event, "entities", list)
        _require_type(event, "positions", dict)
        _require_type(event, "velocities", dict)
        _require_type(event, "tags", dict)
        _require_type(event, "environmental_flags", list)

    return event


def parse_unreal_message(raw_message: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_message, dict):
        events = [raw_message]
    elif isinstance(raw_message, list):
        events = raw_message
    else:
        raise ValueError("incoming websocket payload must be object or array")

    validated: List[Dict[str, Any]] = []
    for idx, event in enumerate(events):
        try:
            validated.append(validate_sensor_event(event))
        except ValueError as exc:
            raise ValueError(f"invalid event at index {idx}: {exc}") from exc
    return validated
