from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


class Main_Module(AgentModule):
    name = "Main_Module"

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        # Main flow is orchestrated by runtime for strict protocol sequencing.
        return

    def publish_draft(self, blackboard: Blackboard, window_id: int) -> Dict[str, Any]:
        imagination = blackboard.latest(window_id, "imagination.result")
        emotion = blackboard.latest(window_id, "emotion.state")
        value = blackboard.latest(window_id, "value.assessment")

        action = {"type": "action.look", "target": "forward"}
        rationale = "default orienting behavior"

        if imagination and imagination.payload.get("candidates"):
            ranked = sorted(imagination.payload["candidates"], key=lambda x: x.get("score", 0.0), reverse=True)
            action = ranked[0]["action"]
            rationale = "top imagination rollout candidate"

        if emotion and emotion.payload.get("risk_posture") == "defensive":
            action = {"type": "action.move", "direction": "backward", "speed": 0.2}
            rationale = "emotion defensive override"

        draft = {
            "proposed_action": action,
            "rationale": rationale,
            "inputs": {
                "emotion": emotion.payload if emotion else {},
                "value": value.payload if value else {},
            },
        }
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="decision.draft",
                payload=draft,
                confidence=0.75,
                priority=10,
            )
        )
        return draft

    def reconsider_once(self, blackboard: Blackboard, window_id: int) -> Dict[str, Any]:
        draft = blackboard.latest(window_id, "decision.draft")
        if not draft:
            return self.publish_draft(blackboard, window_id)

        challenges = blackboard.events(window_id, kind="decision.challenge")
        if not challenges:
            return draft.payload

        final = dict(draft.payload)
        highest = sorted(challenges, key=lambda e: e.priority, reverse=True)[0]
        if highest.payload.get("recommendation"):
            final["proposed_action"] = highest.payload["recommendation"]
            final["rationale"] = f"challenge accepted from {highest.source}"
        return final

    def publish_commit(self, blackboard: Blackboard, window_id: int, final_decision: Dict[str, Any]) -> Dict[str, Any]:
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="decision.commit",
                payload=final_decision,
                confidence=0.85,
                priority=10,
            )
        )
        return final_decision

