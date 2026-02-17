from __future__ import annotations

from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


class Olfactory_Module(AgentModule):
    name = "Olfactory_Module"

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        for ev in inbox:
            if ev.get("type") != "sensor.olfactory":
                continue
            claim = {
                "gas_type": ev.get("gas_type"),
                "concentration": ev.get("concentration"),
                "threshold_flags": ev.get("threshold_flags", []),
            }
            blackboard.publish(
                make_envelope(
                    window_id=window_id,
                    source=self.name,
                    kind="claim.observation",
                    payload=claim,
                    confidence=0.85,
                    priority=7,
                )
            )

    def maybe_challenge(self, blackboard: Blackboard, window_id: int) -> None:
        draft = blackboard.latest(window_id, "decision.draft")
        if not draft:
            return
        if not blackboard.mark_challenge(window_id, self.name):
            return

        for obs in blackboard.events(window_id, kind="claim.observation"):
            if obs.source != self.name:
                continue
            if obs.payload.get("threshold_flags"):
                blackboard.publish(
                    make_envelope(
                        window_id=window_id,
                        source=self.name,
                        kind="decision.challenge",
                        payload={
                            "reason": "olfactory threshold exceeded",
                            "recommendation": {"type": "action.move", "direction": "backward", "speed": 0.4},
                        },
                        confidence=0.9,
                        priority=9,
                    )
                )
                return
