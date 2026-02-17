from __future__ import annotations

from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


class Visual_Module(AgentModule):
    name = "Visual_Module"

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        for ev in inbox:
            if ev.get("type") != "sensor.visual":
                continue
            claim = {
                "objects": ev.get("detected_objects", []),
                "camera_pose": ev.get("camera_pose"),
                "frame_id": ev.get("frame_id"),
            }
            blackboard.publish(
                make_envelope(
                    window_id=window_id,
                    source=self.name,
                    kind="claim.observation",
                    payload=claim,
                    confidence=0.9,
                    priority=8,
                )
            )

