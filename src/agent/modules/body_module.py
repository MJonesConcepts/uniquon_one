"""Body_Module — Homeostatic drive engine and virtual body state.

Reads body.state events from Unreal (health, stamina, injuries, temperature,
shelter, companion proximity) and maintains internal homeostatic drives
(hunger, thirst, fatigue, pain, bladder, temperature comfort, social need,
morale).  Publishes body.assessment each tick for ValueEngine, EmotionEngine,
and ImaginationEngine to consume.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


# ---------------------------------------------------------------------------
# Configurable drive parameters
# ---------------------------------------------------------------------------

@dataclass
class DriveConfig:
    """Per-drive decay/recovery rates.  All values are per-tick deltas."""
    hunger_decay: float = 0.01        # idle increase per tick
    thirst_decay: float = 0.015       # faster than hunger
    fatigue_active_decay: float = 0.008
    fatigue_rest_recovery: float = 0.02
    stamina_exertion_cost: float = 0.05   # per sprint/fight tick
    stamina_recovery: float = 0.03        # per idle/walk tick
    pain_injury_spike: float = 0.3        # added per new injury event
    pain_natural_decay: float = 0.005     # slow natural healing
    bladder_decay: float = 0.005
    social_need_decay: float = 0.003      # when alone
    social_need_recovery: float = 0.01    # when near companion
    morale_recovery: float = 0.002
    temperature_sensitivity: float = 0.4  # how fast discomfort builds


# ---------------------------------------------------------------------------
# Homeostatic drives (internal state, not from Unreal)
# ---------------------------------------------------------------------------

@dataclass
class HomeostaticDrives:
    """All drives range 0.0 (satisfied) to 1.0 (critical)."""
    hunger: float = 0.0
    thirst: float = 0.0
    fatigue: float = 0.0
    stamina: float = 1.0   # 1.0 = full, 0.0 = depleted (inverted)
    pain: float = 0.0
    bladder_pressure: float = 0.0
    temperature_comfort: float = 0.0  # 0 = comfortable, 1 = extreme discomfort
    social_need: float = 0.0
    morale: float = 0.8  # starts high

    @staticmethod
    def _clamp(v: float) -> float:
        return max(0.0, min(1.0, v))

    def tick(
        self,
        config: DriveConfig,
        is_resting: bool,
        is_sprinting: bool,
        is_near_companion: bool,
        is_sheltered: bool,
        temperature_exposure: float,
        new_injury_count: int,
        ate_this_tick: bool,
        drank_this_tick: bool,
        eliminated_this_tick: bool,
        rested_this_tick: bool,
    ) -> None:
        """Advance all drives by one tick."""

        # Hunger
        if ate_this_tick:
            self.hunger = self._clamp(self.hunger - 0.5)
        else:
            self.hunger = self._clamp(self.hunger + config.hunger_decay)

        # Thirst
        if drank_this_tick:
            self.thirst = self._clamp(self.thirst - 0.5)
        else:
            self.thirst = self._clamp(self.thirst + config.thirst_decay)

        # Fatigue
        if is_resting or rested_this_tick:
            self.fatigue = self._clamp(self.fatigue - config.fatigue_rest_recovery)
        else:
            self.fatigue = self._clamp(self.fatigue + config.fatigue_active_decay)

        # Stamina
        if is_sprinting:
            self.stamina = self._clamp(self.stamina - config.stamina_exertion_cost)
        else:
            self.stamina = self._clamp(self.stamina + config.stamina_recovery)

        # Pain
        self.pain = self._clamp(
            self.pain
            + new_injury_count * config.pain_injury_spike
            - config.pain_natural_decay
        )

        # Bladder
        if eliminated_this_tick:
            self.bladder_pressure = self._clamp(self.bladder_pressure - 0.6)
        else:
            self.bladder_pressure = self._clamp(self.bladder_pressure + config.bladder_decay)

        # Temperature comfort (distance from 0.5 = comfortable)
        temp_discomfort = abs(temperature_exposure - 0.5) * 2.0  # 0..1
        shelter_factor = 0.5 if is_sheltered else 1.0
        self.temperature_comfort = self._clamp(
            temp_discomfort * shelter_factor * config.temperature_sensitivity
        )

        # Social need
        if is_near_companion:
            self.social_need = self._clamp(self.social_need - config.social_need_recovery)
        else:
            self.social_need = self._clamp(self.social_need + config.social_need_decay)

        # Morale (composite — improves when needs are met, degrades under pressure)
        pressure = (
            self.hunger * 0.15
            + self.thirst * 0.15
            + self.fatigue * 0.15
            + self.pain * 0.25
            + self.bladder_pressure * 0.05
            + self.temperature_comfort * 0.1
            + self.social_need * 0.15
        )
        morale_delta = config.morale_recovery - pressure * 0.02
        self.morale = self._clamp(self.morale + morale_delta)

    def to_dict(self) -> Dict[str, float]:
        return {
            "hunger": round(self.hunger, 4),
            "thirst": round(self.thirst, 4),
            "fatigue": round(self.fatigue, 4),
            "stamina": round(self.stamina, 4),
            "pain": round(self.pain, 4),
            "bladder_pressure": round(self.bladder_pressure, 4),
            "temperature_comfort": round(self.temperature_comfort, 4),
            "social_need": round(self.social_need, 4),
            "morale": round(self.morale, 4),
        }


# ---------------------------------------------------------------------------
# Body state snapshot (from Unreal)
# ---------------------------------------------------------------------------

@dataclass
class BodyState:
    """Mirrors the latest body.state event from Unreal."""
    health: float = 1.0
    current_stamina: float = 1.0
    max_stamina: float = 1.0
    injury_zones: List[Dict[str, Any]] = field(default_factory=list)
    temperature_exposure: float = 0.5
    is_sheltered: bool = False
    is_near_companion: bool = False

    def update_from_event(self, payload: Dict[str, Any]) -> None:
        self.health = float(payload.get("health", self.health))
        self.current_stamina = float(payload.get("current_stamina", self.current_stamina))
        self.max_stamina = float(payload.get("max_stamina", self.max_stamina))
        self.injury_zones = payload.get("injury_zones", self.injury_zones)
        self.temperature_exposure = float(payload.get("temperature_exposure", self.temperature_exposure))
        self.is_sheltered = bool(payload.get("is_sheltered", self.is_sheltered))
        self.is_near_companion = bool(payload.get("is_near_companion", self.is_near_companion))

    @property
    def movement_penalty(self) -> float:
        """Compute movement penalty from injuries (0 = none, 1 = immobile)."""
        if not self.injury_zones:
            return 0.0
        leg_injuries = [
            iz for iz in self.injury_zones
            if iz.get("zone", "").lower() in ("left_leg", "right_leg", "legs")
        ]
        max_severity = max((iz.get("severity", 0.0) for iz in self.injury_zones), default=0.0)
        leg_severity = max((iz.get("severity", 0.0) for iz in leg_injuries), default=0.0)
        # Leg injuries have outsized movement impact
        return min(1.0, max_severity * 0.3 + leg_severity * 0.7)

    @property
    def max_speed_factor(self) -> float:
        """1.0 = full speed, 0.0 = cannot move."""
        stamina_factor = max(0.2, self.current_stamina / max(self.max_stamina, 0.01))
        injury_factor = 1.0 - self.movement_penalty
        health_factor = max(0.1, self.health)
        return min(1.0, stamina_factor * injury_factor * health_factor)

    @property
    def can_sprint(self) -> bool:
        return self.current_stamina > 0.2 and self.movement_penalty < 0.5 and self.health > 0.2

    @property
    def gait_hint(self) -> str:
        if self.health < 0.15:
            return "crawl"
        if self.movement_penalty > 0.5:
            return "limp"
        if self.current_stamina < 0.2:
            return "fatigued"
        return "normal"


# ---------------------------------------------------------------------------
# Body_Module
# ---------------------------------------------------------------------------

CRITICAL_THRESHOLD = 0.8


class Body_Module(AgentModule):
    """Processes body.state from Unreal, maintains homeostatic drives,
    publishes body.assessment to blackboard each tick."""

    name = "Body_Module"

    def __init__(self, config: DriveConfig | None = None) -> None:
        self.config = config or DriveConfig()
        self.drives = HomeostaticDrives()
        self.body_state = BodyState()
        self._prev_injury_count: int = 0

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        # Read body.state events published by IO_Module
        body_events = [e.payload for e in blackboard.events(window_id, kind="body.state")]
        for evt in body_events:
            self.body_state.update_from_event(evt)

        # Detect new injuries this tick
        current_injury_count = len(self.body_state.injury_zones)
        new_injuries = max(0, current_injury_count - self._prev_injury_count)
        self._prev_injury_count = current_injury_count

        # Check for consumption/rest/elimination actions from previous commit
        # (In a full system, these would come from action feedback; for now
        #  we check blackboard state flags that Unreal or the agent can set.)
        ate = bool(blackboard.get_state("ate_this_tick", False))
        drank = bool(blackboard.get_state("drank_this_tick", False))
        eliminated = bool(blackboard.get_state("eliminated_this_tick", False))
        rested = bool(blackboard.get_state("rested_this_tick", False))
        is_resting = bool(blackboard.get_state("is_resting", False))
        is_sprinting = bool(blackboard.get_state("is_sprinting", False))

        # Advance drives
        self.drives.tick(
            config=self.config,
            is_resting=is_resting,
            is_sprinting=is_sprinting,
            is_near_companion=self.body_state.is_near_companion,
            is_sheltered=self.body_state.is_sheltered,
            temperature_exposure=self.body_state.temperature_exposure,
            new_injury_count=new_injuries,
            ate_this_tick=ate,
            drank_this_tick=drank,
            eliminated_this_tick=eliminated,
            rested_this_tick=rested,
        )

        # Clear per-tick flags
        blackboard.set_state("ate_this_tick", False)
        blackboard.set_state("drank_this_tick", False)
        blackboard.set_state("eliminated_this_tick", False)
        blackboard.set_state("rested_this_tick", False)

        # Build assessment
        critical_needs: List[str] = []
        drives_dict = self.drives.to_dict()
        for drive_name in ("hunger", "thirst", "fatigue", "pain", "bladder_pressure",
                           "temperature_comfort", "social_need"):
            if drives_dict[drive_name] >= CRITICAL_THRESHOLD:
                critical_needs.append(drive_name)

        assessment = {
            **drives_dict,
            "health": self.body_state.health,
            "movement_penalty": self.body_state.movement_penalty,
            "max_speed_factor": self.body_state.max_speed_factor,
            "can_sprint": self.body_state.can_sprint,
            "gait_hint": self.body_state.gait_hint,
            "critical_needs": critical_needs,
        }

        # Publish to blackboard
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="body.assessment",
                payload=assessment,
                confidence=0.9,
                priority=9,
            )
        )
        blackboard.set_state("body_assessment", assessment)

    def maybe_challenge(self, blackboard: Blackboard, window_id: int) -> None:
        """Challenge if any drive is critical — agent should prioritize survival."""
        draft = blackboard.latest(window_id, "decision.draft")
        if not draft:
            return
        if not blackboard.mark_challenge(window_id, self.name):
            return

        assessment = blackboard.get_state("body_assessment")
        if not assessment:
            return

        critical = assessment.get("critical_needs", [])
        if not critical:
            return

        # Map critical need to recommended action
        need = critical[0]  # highest priority critical need
        action_map = {
            "hunger": {"type": "action.consume", "target": "food"},
            "thirst": {"type": "action.consume", "target": "water"},
            "fatigue": {"type": "action.rest", "rest_type": "sleep"},
            "pain": {"type": "action.rest", "rest_type": "tend_wounds"},
            "bladder_pressure": {"type": "action.eliminate"},
            "temperature_comfort": {"type": "action.move", "direction": "shelter", "speed": 0.3},
            "social_need": {"type": "action.move", "direction": "companion", "speed": 0.4},
        }
        recommendation = action_map.get(need, {"type": "action.system", "safe_mode": True})

        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="decision.challenge",
                payload={
                    "reason": f"critical body need: {need} ({assessment[need]:.2f})",
                    "recommendation": recommendation,
                },
                confidence=0.9,
                priority=10,
            )
        )
