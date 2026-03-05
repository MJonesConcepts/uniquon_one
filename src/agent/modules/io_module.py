from __future__ import annotations

from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


class IO_Module(AgentModule):
    name = "IO_Module"

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        for event in inbox:
            blackboard.publish(
                make_envelope(
                    window_id=window_id,
                    source=self.name,
                    kind="sensor.raw",
                    payload=event,
                    confidence=1.0,
                    priority=10,
                )
            )
            # Also publish world.state events under a dedicated kind so
            # ActiveMemory_Module can filter for them directly.
            if event.get("type") == "world.state":
                blackboard.publish(
                    make_envelope(
                        window_id=window_id,
                        source=self.name,
                        kind="world.state",
                        payload=event,
                        confidence=1.0,
                        priority=9,
                    )
                )
            # Publish body.state events under a dedicated kind so
            # Body_Module can filter for them directly.
            if event.get("type") == "body.state":
                blackboard.publish(
                    make_envelope(
                        window_id=window_id,
                        source=self.name,
                        kind="body.state",
                        payload=event,
                        confidence=1.0,
                        priority=9,
                    )
                )

