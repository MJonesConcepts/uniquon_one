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

### `body.state`

```json
{
  "type": "body.state",
  "health": 0.85,
  "current_stamina": 0.6,
  "max_stamina": 1.0,
  "injury_zones": [
    { "zone": "left_leg", "severity": 0.3 }
  ],
  "temperature_exposure": 0.7,
  "is_sheltered": false,
  "is_near_companion": true
}
```

| Field | Type | Description |
|---|---|---|
| health | float 0-1 | Overall health from Unreal damage system |
| current_stamina | float 0-1 | Current exertion capacity |
| max_stamina | float 0-1 | Base stamina cap |
| injury_zones | array | Per-limb injuries: `zone` (left_leg, right_leg, left_arm, right_arm, torso, head) + `severity` 0-1 |
| temperature_exposure | float | 0=freezing, 0.5=comfortable, 1=burning |
| is_sheltered | bool | Whether agent is inside shelter |
| is_near_companion | bool | Whether player/companion is within proximity radius |

Unreal must emit `body.state` every tick. The Python agent uses it to compute
homeostatic drives (hunger, thirst, fatigue, pain, bladder pressure, temperature
comfort, social need, morale) which modulate emotion, value assessment, and
imagination rollouts.

## Python → Unreal (Extended Action Types)

### `action.rest`

```json
{
  "window_id": 42,
  "action": {
    "type": "action.rest",
    "rest_type": "sleep"
  }
}
```

`rest_type` values: `"sleep"`, `"sit"`, `"tend_wounds"`

### `action.consume`

```json
{
  "window_id": 42,
  "action": {
    "type": "action.consume",
    "target": "food"
  }
}
```

`target` values: `"food"`, `"water"`

### `action.eliminate`

```json
{
  "window_id": 42,
  "action": {
    "type": "action.eliminate"
  }
}
```

Agent will seek a private location before executing. Unreal should play
appropriate animation and reset bladder state.

### Movement with body constraints

All `action.move` commands now include body-derived hints:

```json
{
  "window_id": 42,
  "action": {
    "type": "action.move",
    "direction": "forward",
    "speed": 0.28,
    "gait_hint": "limp"
  }
}
```

`gait_hint` values: `"normal"`, `"fatigued"`, `"limp"`, `"crawl"`

Unreal should select animation blend based on `gait_hint` and cap actual
movement speed to `speed` (which is already body-constrained by the agent).

## Unreal Markers For Air Quality

To simulate air quality in Unreal:

1. Add hazard/air volumes in the level (zone actors/components).
2. Compute per-agent concentration from active zones each tick.
3. Emit `sensor.olfactory` with `gas_type`, numeric `concentration`, and threshold-derived flags.
4. Mirror persistent zones in `world.state.environmental_flags` for mapping and imagination.
