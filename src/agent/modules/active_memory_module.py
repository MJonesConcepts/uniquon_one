from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


CORE_VALUES = (
    "Sustenance",
    "Warmth",
    "Shelter",
    "Individual identity",
    "Courage",
    "Curiosity",
    "Companionship",
    "Kindness",
    "Family",
    "Humor",
    "Loyalty",
    "Being of Service",
    "Autonomy",
    "Security",
)


@dataclass
class ValueEngine:
    adaptive_weights: Dict[str, float] = field(default_factory=dict)

    def assess(self, observations: List[Dict[str, Any]]) -> Dict[str, Any]:
        risk = 0.0
        novelty = 0.0
        for obs in observations:
            if "threshold_flags" in obs and obs["threshold_flags"]:
                risk += 0.25
            if obs.get("objects"):
                novelty += min(len(obs["objects"]) * 0.02, 0.2)
        risk = min(risk, 1.0)
        novelty = min(novelty, 1.0)
        return {
            "core_values": CORE_VALUES,
            "adaptive_values": dict(self.adaptive_weights),
            "risk_pressure": risk,
            "novelty": novelty,
        }

    def update_adaptive(self, signal_name: str, delta: float) -> None:
        current = self.adaptive_weights.get(signal_name, 0.0)
        self.adaptive_weights[signal_name] = max(-1.0, min(1.0, current + delta))


@dataclass
class EmotionEngine:
    def compute(self, value_assessment: Dict[str, Any], task_proximity: float = 0.5) -> Dict[str, Any]:
        risk = float(value_assessment.get("risk_pressure", 0.0))
        novelty = float(value_assessment.get("novelty", 0.0))
        conflict = max(0.0, risk - task_proximity * 0.5)
        urgency = min(1.0, risk * 0.7 + (1.0 - task_proximity) * 0.3)
        return {
            "valence": max(-1.0, min(1.0, 0.2 - risk + novelty * 0.3)),
            "arousal": min(1.0, 0.3 + risk * 0.6 + novelty * 0.2),
            "dominance": max(0.0, min(1.0, 0.7 - risk * 0.5)),
            "uncertainty": min(1.0, 0.2 + novelty * 0.5),
            "urgency_pressure": urgency,
            "social_warmth": 0.5,
            "playfulness": max(0.0, 0.6 - risk * 0.6),
            "conflict_pressure": conflict,
            "risk_posture": "defensive" if risk > 0.5 else "balanced",
            "verification_bias": min(1.0, 0.2 + risk * 0.7),
            "helpfulness_bias": 0.7,
            "comms_style": "brief",
            "humor_enabled": risk < 0.4,
        }


@dataclass
class WorldModel:
    entities: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    hazards: List[str] = field(default_factory=list)
    positions: Dict[str, Any] = field(default_factory=dict)
    velocities: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, Any] = field(default_factory=dict)
    environmental_flags: List[str] = field(default_factory=list)

    def update(self, observations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge claim.observation payloads into the world model."""
        for obs in observations:
            for obj in obs.get("objects", []):
                obj_id = str(obj.get("id", obj.get("name", "unknown")))
                self.entities[obj_id] = obj
            for flag in obs.get("threshold_flags", []):
                if flag not in self.hazards:
                    self.hazards.append(flag)
        return self._snapshot()

    def merge_world_state(self, world_states: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge structured world.state payloads into the world model.

        Each world.state payload contains:
        - entities: list of entity dicts (must have 'id')
        - positions: dict mapping entity_id -> position
        - velocities: dict mapping entity_id -> velocity
        - tags: dict mapping entity_id -> tags
        - environmental_flags: list of flag strings
        """
        for ws in world_states:
            # Merge entities
            for entity in ws.get("entities", []):
                eid = str(entity.get("id", "unknown"))
                self.entities[eid] = entity
            # Merge positions
            for eid, pos in ws.get("positions", {}).items():
                self.positions[str(eid)] = pos
            # Merge velocities
            for eid, vel in ws.get("velocities", {}).items():
                self.velocities[str(eid)] = vel
            # Merge tags
            for eid, tag_data in ws.get("tags", {}).items():
                self.tags[str(eid)] = tag_data
            # Merge environmental flags (deduplicated)
            for flag in ws.get("environmental_flags", []):
                if flag not in self.environmental_flags:
                    self.environmental_flags.append(flag)
                # Also add to hazards for backward compatibility
                if flag not in self.hazards:
                    self.hazards.append(flag)
        return self._snapshot()

    def _snapshot(self) -> Dict[str, Any]:
        """Return current world model state as a dict."""
        return {
            "entities": self.entities,
            "hazards": self.hazards,
            "positions": self.positions,
            "velocities": self.velocities,
            "tags": self.tags,
            "environmental_flags": self.environmental_flags,
        }


@dataclass
class ImaginationEngine:
    def rollout(self, world_state: Dict[str, Any]) -> Dict[str, Any]:
        hazards = world_state.get("hazards", [])
        if hazards:
            plans = [
                {"action": {"type": "action.move", "direction": "backward", "speed": 0.3}, "score": 0.9},
                {"action": {"type": "action.look", "target": "hazard_source"}, "score": 0.6},
            ]
        else:
            plans = [
                {"action": {"type": "action.move", "direction": "forward", "speed": 0.4}, "score": 0.7},
                {"action": {"type": "action.look", "target": "novel_object"}, "score": 0.65},
            ]
        return {"candidates": plans}


class ActiveMemory_Module(AgentModule):
    name = "ActiveMemory_Module"

    def __init__(self) -> None:
        self.value_engine = ValueEngine()
        self.emotion_engine = EmotionEngine()
        self.world_model = WorldModel()
        self.imagination_engine = ImaginationEngine()

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        observations = [e.payload for e in blackboard.events(window_id, kind="claim.observation")]

        # Merge observation claims into world model
        world_state = self.world_model.update(observations)

        # Merge structured world.state events (published by IO_Module)
        ws_events = [e.payload for e in blackboard.events(window_id, kind="world.state")]
        if ws_events:
            world_state = self.world_model.merge_world_state(ws_events)

        blackboard.set_state("world_model", world_state)

        value_assessment = self.value_engine.assess(observations)
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="value.assessment",
                payload=value_assessment,
                confidence=0.85,
                priority=8,
            )
        )

        emotion_state = self.emotion_engine.compute(value_assessment)
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="emotion.state",
                payload=emotion_state,
                confidence=0.8,
                priority=8,
            )
        )

        imagination = self.imagination_engine.rollout(world_state)
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="imagination.result",
                payload=imagination,
                confidence=0.7,
                priority=6,
            )
        )

    def maybe_challenge(self, blackboard: Blackboard, window_id: int) -> None:
        draft = blackboard.latest(window_id, "decision.draft")
        emotion = blackboard.latest(window_id, "emotion.state")
        if not draft or not emotion:
            return
        if not blackboard.mark_challenge(window_id, self.name):
            return
        urgency = float(emotion.payload.get("urgency_pressure", 0.0))
        if urgency > 0.8:
            blackboard.publish(
                make_envelope(
                    window_id=window_id,
                    source=self.name,
                    kind="decision.challenge",
                    payload={
                        "reason": "high urgency pressure",
                        "recommendation": {"type": "action.system", "safe_mode": True},
                    },
                    confidence=0.85,
                    priority=10,
                )
            )
