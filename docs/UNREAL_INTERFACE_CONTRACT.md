# Unreal <-> Python Interface Contract

This document defines concrete JSON payloads for the environment adapter.

## Transport

- Recommended: WebSocket
- Direction:
- Unreal -> Python: sensor/world events
- Python -> Unreal: committed action commands

## Unreal -> Python

Unreal may send a single event object or an array of events per tick.

### `sensor.visual` (required fields)

```json
{
  "type": "sensor.visual",
  "frame_id": 101,
  "timestamp": "2026-02-17T15:21:00Z",
  "detected_objects": [
    { "id": "crate-01", "name": "crate", "tags": ["movable"] }
  ],
  "camera_pose": { "x": 0.0, "y": 1.2, "z": 1.6, "yaw": 12.0 }
}
```

### `sensor.audio`

```json
{
  "type": "sensor.audio",
  "timestamp": "2026-02-17T15:21:00Z",
  "sound_events": ["ambient_hum"],
  "speech_text": "all clear"
}
```

### `sensor.tactile`

```json
{
  "type": "sensor.tactile",
  "timestamp": "2026-02-17T15:21:00Z",
  "collision_events": ["bump_wall"],
  "contact_force": 0.82,
  "material_tags": ["metal"]
}
```

### `sensor.olfactory`

```json
{
  "type": "sensor.olfactory",
  "timestamp": "2026-02-17T15:21:00Z",
  "gas_type": "co2",
  "concentration": 0.72,
  "threshold_flags": ["hazard"]
}
```

### `world.state` (optional)

```json
{
  "type": "world.state",
  "timestamp": "2026-02-17T15:21:00Z",
  "entities": ["crate-01", "door-02"],
  "positions": { "crate-01": [1.0, 2.0, 0.0], "door-02": [5.0, 2.0, 0.0] },
  "velocities": { "crate-01": [0.0, 0.0, 0.0], "door-02": [0.0, 0.0, 0.0] },
  "tags": { "crate-01": ["movable"], "door-02": ["interactable"] },
  "environmental_flags": ["smoke_zone_A"]
}
```

## Python -> Unreal

Python sends one action per committed tick:

```json
{
  "window_id": 42,
  "action": {
    "type": "action.move",
    "direction": "forward",
    "speed": 0.4
  }
}
```

On invalid inbound payloads, Python returns safe mode:

```json
{
  "window_id": null,
  "action": {
    "type": "action.system",
    "safe_mode": true
  },
  "error": "invalid event at index 0: missing required field 'threshold_flags'"
}
```

## Unreal Markers For Air Quality

To simulate air quality in Unreal:

1. Add hazard/air volumes in the level (zone actors/components).
2. Compute per-agent concentration from active zones each tick.
3. Emit `sensor.olfactory` with `gas_type`, numeric `concentration`, and threshold-derived flags.
4. Mirror persistent zones in `world.state.environmental_flags` for mapping and imagination.
