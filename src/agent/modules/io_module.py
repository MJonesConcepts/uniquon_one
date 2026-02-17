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

