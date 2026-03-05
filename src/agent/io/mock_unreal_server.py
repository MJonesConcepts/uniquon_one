from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

import websockets


def make_sensor_packet(step: int) -> List[Dict[str, Any]]:
    return [
        {
            "type": "sensor.visual",
            "frame_id": step,
            "detected_objects": [{"id": f"obj-{step}", "name": "crate"}],
            "camera_pose": {"x": 0, "y": 0, "z": 1.6},
        },
        {
            "type": "sensor.audio",
            "sound_events": ["ambient_hum"],
            "speech_text": "all clear",
        },
        {
            "type": "sensor.tactile",
            "collision_events": [],
            "contact_force": 0.2,
            "material_tags": ["metal"],
        },
        {
            "type": "sensor.olfactory",
            "gas_type": "none",
            "concentration": 0.0,
            "threshold_flags": [],
        },
        {
            "type": "world.state",
            "entities": [
                {"id": "player", "kind": "player", "health": 100, "activity": "exploring"},
                {"id": f"entity-{step}", "kind": "npc"},
            ],
            "positions": {
                "player": {"x": float(step) * 0.8, "y": 1.0, "z": 0.0},
                f"entity-{step}": {"x": float(step), "y": 0.0, "z": 0.0},
            },
            "velocities": {
                "player": {"x": 0.3, "y": 0.0, "z": 0.0},
                f"entity-{step}": {"x": 0.5, "y": 0.0, "z": 0.0},
            },
            "tags": {
                "player": ["companion"],
                f"entity-{step}": ["friendly"],
            },
            "environmental_flags": [],
        },
        {
            "type": "body.state",
            "health": max(0.3, 1.0 - step * 0.05),
            "current_stamina": max(0.1, 1.0 - step * 0.08),
            "max_stamina": 1.0,
            "injury_zones": [{"zone": "left_leg", "severity": 0.3}] if step > 3 else [],
            "temperature_exposure": 0.5,
            "is_sheltered": True,
            "is_near_companion": step % 2 == 0,
        },
    ]


@dataclass
class MockUnrealServer:
    host: str = "127.0.0.1"
    port: int = 8765
    ticks: int = 5
    received_actions: List[Dict[str, Any]] = field(default_factory=list)

    async def _handler(self, ws) -> None:
        for step in range(1, self.ticks + 1):
            await ws.send(json.dumps(make_sensor_packet(step)))
            raw = await ws.recv()
            action_msg = json.loads(raw)
            self.received_actions.append(action_msg)
        await ws.close()

    async def run(self) -> None:
        async with websockets.serve(self._handler, self.host, self.port):
            # Keep server alive long enough to complete one client session.
            await asyncio.sleep(5)

