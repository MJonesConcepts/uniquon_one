from __future__ import annotations

from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


class Auditory_Module(AgentModule):
    name = "Auditory_Module"

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        for ev in inbox:
            if ev.get("type") != "sensor.audio":
                continue
            claim = {
                "sound_events": ev.get("sound_events", []),
                "speech_text": ev.get("speech_text"),
            }
            blackboard.publish(
                make_envelope(
                    window_id=window_id,
                    source=self.name,
                    kind="claim.observation",
                    payload=claim,
                    confidence=0.8,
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
            text = (obs.payload.get("speech_text") or "").lower()
            if "stop" in text or "danger" in text:
                blackboard.publish(
                    make_envelope(
                        window_id=window_id,
                        source=self.name,
                        kind="decision.challenge",
                        payload={
                            "reason": "auditory warning detected",
                            "recommendation": {"type": "action.look", "target": "sound_source"},
                        },
                        confidence=0.8,
                        priority=7,
                    )
                )
                return
