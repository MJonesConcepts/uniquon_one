from __future__ import annotations

from time import sleep

from .runtime import UnifiedAgentRuntime


def make_dummy_events(step: int):
    base = [
        {
            "type": "sensor.visual",
            "frame_id": step,
            "detected_objects": [{"id": f"obj-{step}", "name": "crate"}],
            "camera_pose": {"x": 0, "y": 0, "z": 1.6},
        },
        {
            "type": "sensor.audio",
            "sound_events": ["ambient_hum"],
            "speech_text": "all clear" if step % 4 else "stop",
        },
        {
            "type": "sensor.tactile",
            "collision_events": ["bump"] if step % 5 == 0 else [],
            "contact_force": 0.8 if step % 5 == 0 else 0.1,
            "material_tags": ["metal"],
        },
        {
            "type": "sensor.olfactory",
            "gas_type": "none",
            "concentration": 0.1,
            "threshold_flags": ["hazard"] if step % 6 == 0 else [],
        },
        {
            "type": "world.state",
            "entities": [
                {"id": f"entity-{step}", "kind": "npc", "health": 100},
            ],
            "positions": {f"entity-{step}": {"x": step * 1.0, "y": 0.0, "z": 0.0}},
            "velocities": {f"entity-{step}": {"x": 0.5, "y": 0.0, "z": 0.0}},
            "tags": {f"entity-{step}": ["friendly"]},
            "environmental_flags": ["low_visibility"] if step % 3 == 0 else [],
        },
    ]
    return base


def main() -> None:
    runtime = UnifiedAgentRuntime()
    for step in range(1, 11):
        result = runtime.tick(make_dummy_events(step))
        print(
            f"window={result.window_id} action={result.committed_action} events={result.event_count}"
        )
        sleep(0.1)


if __name__ == "__main__":
    main()

