from __future__ import annotations

from typing import Any, Dict, List

from pydantic import ValidationError

from ..schemas import SENSOR_MODEL_MAP


SUPPORTED_SENSOR_TYPES = set(SENSOR_MODEL_MAP.keys())


def validate_sensor_event(event: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a single sensor/world event dict using pydantic models."""
    if not isinstance(event, dict):
        raise ValueError("event must be an object")
    event_type = event.get("type")
    if not isinstance(event_type, str):
        raise ValueError("missing required field 'type'")
    model_cls = SENSOR_MODEL_MAP.get(event_type)
    if model_cls is None:
        raise ValueError(f"unsupported event type '{event_type}'")
    try:
        validated = model_cls.model_validate(event)
        return validated.model_dump()
    except ValidationError as exc:
        # Convert pydantic errors to a single ValueError with a readable message.
        errors = exc.errors()
        parts = []
        for err in errors:
            loc = ".".join(str(l) for l in err["loc"])
            parts.append(f"field '{loc}' {err['msg']}")
        raise ValueError("; ".join(parts)) from exc


def parse_unreal_message(raw_message: Any) -> List[Dict[str, Any]]:
    """Parse and validate an incoming WebSocket payload (single dict or list of dicts)."""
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
