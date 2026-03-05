"""Main_Module — Sovereign decision authority with autonomous goal management.

Contains:
- GoalManager: maintains a priority queue of competing goals
- CooperationEvaluator: assesses player relationship each tick
- InitiativeEngine: determines when agent should take the lead
- Main_Module: orchestrates draft → challenge → commit with goal-aware decisions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

from ..blackboard import Blackboard
from ..messages import make_envelope
from ..protocols import AgentModule


# ---------------------------------------------------------------------------
# Goal
# ---------------------------------------------------------------------------

VALID_GOAL_TYPES = {"self_care", "cooperate", "lead", "explore", "investigate", "social"}
VALID_STATUSES = {"active", "completed", "expired", "abandoned"}


@dataclass
class Goal:
    goal_id: str
    goal_type: str          # self_care, cooperate, lead, explore, investigate, social
    target: Optional[str]   # entity id, location, or None
    priority: float         # 0.0 – 1.0
    source: str             # body, world_model, player, curiosity, emotion
    reason: str
    status: str = "active"
    expiry_ticks: Optional[int] = None
    created_tick: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "goal_type": self.goal_type,
            "target": self.target,
            "priority": round(self.priority, 4),
            "source": self.source,
            "reason": self.reason,
            "status": self.status,
            "expiry_ticks": self.expiry_ticks,
            "created_tick": self.created_tick,
        }


def _make_goal(
    goal_type: str,
    priority: float,
    source: str,
    reason: str,
    target: Optional[str] = None,
    expiry_ticks: Optional[int] = None,
    created_tick: int = 0,
) -> Goal:
    return Goal(
        goal_id=str(uuid4())[:8],
        goal_type=goal_type,
        target=target,
        priority=max(0.0, min(1.0, priority)),
        source=source,
        reason=reason,
        expiry_ticks=expiry_ticks,
        created_tick=created_tick,
    )


# ---------------------------------------------------------------------------
# GoalManager
# ---------------------------------------------------------------------------

# Maps critical body need → goal parameters
_NEED_TO_GOAL: Dict[str, Dict[str, Any]] = {
    "hunger":              {"target": "food",       "reason": "need to eat"},
    "thirst":              {"target": "water",      "reason": "need to drink"},
    "fatigue":             {"target": None,         "reason": "need to rest"},
    "pain":                {"target": None,         "reason": "need to tend wounds"},
    "bladder_pressure":    {"target": "private_spot", "reason": "need to relieve bladder"},
    "temperature_comfort": {"target": "shelter",    "reason": "need shelter from elements"},
    "social_need":         {"target": "companion",  "reason": "feeling lonely"},
}

# Maps self_care target → action
_SELF_CARE_ACTIONS: Dict[Optional[str], Dict[str, Any]] = {
    "food":         {"type": "action.consume", "target": "food"},
    "water":        {"type": "action.consume", "target": "water"},
    None:           {"type": "action.rest", "rest_type": "sleep"},
    "private_spot": {"type": "action.eliminate"},
    "shelter":      {"type": "action.move", "direction": "shelter", "speed": 0.3},
    "companion":    {"type": "action.move", "direction": "companion", "speed": 0.4},
}


class GoalManager:
    """Maintains a priority queue of goals.  Goals are generated from body
    needs, world model observations, player context, and curiosity.  The
    highest-priority active goal drives the agent's next action."""

    def __init__(self) -> None:
        self.goals: List[Goal] = []
        self._max_goals = 12  # cap to prevent unbounded growth

    # -- lifecycle -----------------------------------------------------------

    def tick_maintenance(self, current_tick: int) -> None:
        """Expire old goals, prune completed/abandoned, cap size."""
        alive: List[Goal] = []
        for g in self.goals:
            if g.status in ("completed", "abandoned"):
                continue
            if g.expiry_ticks is not None and (current_tick - g.created_tick) >= g.expiry_ticks:
                continue  # expired
            alive.append(g)
        # Keep only top N by priority
        alive.sort(key=lambda g: g.priority, reverse=True)
        self.goals = alive[: self._max_goals]

    # -- generation ----------------------------------------------------------

    def generate_body_goals(self, body_assessment: Dict[str, Any], current_tick: int) -> None:
        """Create self_care goals from critical body needs."""
        critical = body_assessment.get("critical_needs", [])
        existing_targets = {
            g.target for g in self.goals
            if g.goal_type == "self_care" and g.status == "active"
        }
        for need in critical:
            params = _NEED_TO_GOAL.get(need)
            if not params:
                continue
            target = params["target"]
            if target in existing_targets:
                continue  # already have a goal for this
            # Priority scales with drive level
            drive_level = float(body_assessment.get(need, 0.8))
            self.goals.append(_make_goal(
                goal_type="self_care",
                priority=min(1.0, 0.7 + drive_level * 0.3),
                source="body",
                reason=params["reason"],
                target=target,
                expiry_ticks=30,
                created_tick=current_tick,
            ))

    def generate_exploration_goal(self, world_state: Dict[str, Any], current_tick: int) -> None:
        """Create an explore goal if no active explore/investigate goal exists."""
        has_explore = any(
            g.goal_type in ("explore", "investigate") and g.status == "active"
            for g in self.goals
        )
        if has_explore:
            return
        # Curiosity-driven exploration
        self.goals.append(_make_goal(
            goal_type="explore",
            priority=0.3,
            source="curiosity",
            reason="explore the environment",
            expiry_ticks=20,
            created_tick=current_tick,
        ))

    def generate_cooperation_goal(
        self,
        cooperation_value: float,
        player_activity: Optional[str],
        current_tick: int,
    ) -> None:
        """Create or update a cooperate goal based on cooperation evaluation."""
        # Remove stale cooperate goals
        self.goals = [
            g for g in self.goals
            if not (g.goal_type == "cooperate" and g.status == "active")
        ] + [
            g for g in self.goals
            if g.goal_type == "cooperate" and g.status == "active"
            and (current_tick - g.created_tick) < 5  # keep recent ones
        ]
        # Only add if cooperation is valuable enough
        if cooperation_value > 0.3:
            self.goals.append(_make_goal(
                goal_type="cooperate",
                priority=cooperation_value,
                source="player",
                reason=f"cooperate with player ({player_activity or 'general'})",
                target="player",
                expiry_ticks=10,
                created_tick=current_tick,
            ))

    def generate_lead_goal(
        self,
        initiative_score: float,
        reason: str,
        current_tick: int,
    ) -> None:
        """Create a lead goal when agent has better knowledge."""
        has_lead = any(
            g.goal_type == "lead" and g.status == "active"
            for g in self.goals
        )
        if has_lead or initiative_score < 0.5:
            return
        self.goals.append(_make_goal(
            goal_type="lead",
            priority=min(1.0, initiative_score),
            source="world_model",
            reason=reason,
            target="player",
            expiry_ticks=15,
            created_tick=current_tick,
        ))

    def generate_social_goal(self, social_need: float, current_tick: int) -> None:
        """Create a social goal when social need is moderate but not critical."""
        has_social = any(
            g.goal_type == "social" and g.status == "active"
            for g in self.goals
        )
        if has_social or social_need < 0.4:
            return
        self.goals.append(_make_goal(
            goal_type="social",
            priority=min(0.6, social_need * 0.8),
            source="emotion",
            reason="seek social interaction",
            target="companion",
            expiry_ticks=15,
            created_tick=current_tick,
        ))

    # -- query ---------------------------------------------------------------

    def active_goals(self) -> List[Goal]:
        return [g for g in self.goals if g.status == "active"]

    def top_goal(self) -> Optional[Goal]:
        active = self.active_goals()
        if not active:
            return None
        active.sort(key=lambda g: g.priority, reverse=True)
        return active[0]

    def complete_goal(self, goal_id: str) -> None:
        for g in self.goals:
            if g.goal_id == goal_id:
                g.status = "completed"

    def abandon_goal(self, goal_id: str) -> None:
        for g in self.goals:
            if g.goal_id == goal_id:
                g.status = "abandoned"

    def to_dict_list(self) -> List[Dict[str, Any]]:
        return [g.to_dict() for g in self.active_goals()]


# ---------------------------------------------------------------------------
# CooperationEvaluator
# ---------------------------------------------------------------------------

class CooperationEvaluator:
    """Evaluates whether cooperating with the player serves the agent's values
    and current state.  Outputs a cooperation_value (0-1) and a stance."""

    STANCES = ("cooperate", "lead", "independent", "rejoin")

    def __init__(self) -> None:
        self.current_stance: str = "cooperate"
        self._ticks_in_stance: int = 0

    def evaluate(
        self,
        body_assessment: Optional[Dict[str, Any]],
        emotion: Optional[Dict[str, Any]],
        world_state: Optional[Dict[str, Any]],
        initiative_score: float,
    ) -> Dict[str, Any]:
        """Return cooperation evaluation dict with stance, cooperation_value,
        separation_pressure, initiative_score."""

        # --- Cooperation value: how much does cooperating serve values? ---
        companionship_weight = 0.3
        service_weight = 0.25
        autonomy_weight = 0.2
        security_weight = 0.15
        curiosity_weight = 0.1

        # Social warmth and helpfulness from emotion
        social_warmth = 0.5
        helpfulness = 0.7
        if emotion:
            social_warmth = float(emotion.get("social_warmth", 0.5))
            helpfulness = float(emotion.get("helpfulness_bias", 0.7))

        # Is player nearby?
        is_near = False
        if body_assessment:
            # body_assessment doesn't directly have is_near_companion,
            # but we can infer from social_need (low = near companion)
            social_need = float(body_assessment.get("social_need", 0.5))
            is_near = social_need < 0.3
        # Also check world state for player entity
        player_visible = False
        if world_state:
            entities = world_state.get("entities", {})
            if isinstance(entities, dict):
                player_visible = "player" in entities
            elif isinstance(entities, list):
                player_visible = any(
                    (e.get("id") == "player" if isinstance(e, dict) else e == "player")
                    for e in entities
                )

        proximity_factor = 1.0 if (is_near or player_visible) else 0.4

        cooperation_value = (
            companionship_weight * social_warmth * proximity_factor
            + service_weight * helpfulness * proximity_factor
            + curiosity_weight * 0.5  # mild baseline curiosity about player activity
            + security_weight * proximity_factor * 0.6
        )
        # Autonomy *reduces* cooperation pull
        cooperation_value -= autonomy_weight * 0.3
        cooperation_value = max(0.0, min(1.0, cooperation_value))

        # --- Separation pressure: body needs that demand independence ---
        separation_pressure = 0.0
        if body_assessment:
            critical = body_assessment.get("critical_needs", [])
            # Each critical need adds separation pressure
            separation_pressure = min(1.0, len(critical) * 0.25)
            # Bladder and elimination are especially separation-forcing
            if "bladder_pressure" in critical:
                separation_pressure = min(1.0, separation_pressure + 0.2)

        # --- Determine stance ---
        new_stance = self._compute_stance(
            cooperation_value, separation_pressure, initiative_score, is_near or player_visible
        )

        self._ticks_in_stance += 1
        stance_changed = new_stance != self.current_stance
        if stance_changed:
            self._ticks_in_stance = 0

        previous = self.current_stance
        self.current_stance = new_stance

        return {
            "stance": new_stance,
            "previous_stance": previous,
            "stance_changed": stance_changed,
            "cooperation_value": round(cooperation_value, 4),
            "separation_pressure": round(separation_pressure, 4),
            "initiative_score": round(initiative_score, 4),
            "player_visible": player_visible,
            "ticks_in_stance": self._ticks_in_stance,
        }

    def _compute_stance(
        self,
        cooperation_value: float,
        separation_pressure: float,
        initiative_score: float,
        player_nearby: bool,
    ) -> str:
        # Critical body needs → go independent
        if separation_pressure > 0.6:
            return "independent"

        # Agent knows better → lead
        if initiative_score > 0.6 and player_nearby:
            return "lead"

        # Was independent, needs met, player nearby → rejoin
        if self.current_stance == "independent" and separation_pressure < 0.2:
            if player_nearby:
                return "cooperate"
            else:
                return "rejoin"  # moving back toward player

        # Was independent, needs met, player not nearby → rejoin
        if self.current_stance == "independent" and separation_pressure < 0.3:
            return "rejoin"

        # Default: cooperate if valuable enough, else explore independently
        if cooperation_value > 0.35 and player_nearby:
            return "cooperate"

        if not player_nearby and self.current_stance == "rejoin":
            return "rejoin"  # still heading back

        if cooperation_value < 0.25:
            return "independent"

        return self.current_stance  # maintain current stance


# ---------------------------------------------------------------------------
# InitiativeEngine
# ---------------------------------------------------------------------------

class InitiativeEngine:
    """Determines when the agent should take the lead based on superior
    knowledge from its world model vs. the player's apparent heading."""

    def evaluate(
        self,
        world_state: Optional[Dict[str, Any]],
        imagination_candidates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return initiative assessment: score (0-1) and reason."""
        if not world_state:
            return {"score": 0.0, "reason": "no world knowledge"}

        hazards = world_state.get("hazards", [])
        env_flags = world_state.get("environmental_flags", [])
        entities = world_state.get("entities", {})

        score = 0.0
        reasons: List[str] = []

        # Agent knows about hazards the player might walk into
        if hazards:
            score += min(0.4, len(hazards) * 0.15)
            reasons.append(f"aware of {len(hazards)} hazard(s)")

        # Agent knows about environmental dangers
        danger_flags = [f for f in env_flags if "smoke" in f or "toxic" in f or "hazard" in f]
        if danger_flags:
            score += min(0.3, len(danger_flags) * 0.15)
            reasons.append(f"environmental danger: {', '.join(danger_flags[:3])}")

        # Agent has high-scoring imagination candidates (knows a good plan)
        if imagination_candidates:
            top_score = max(c.get("score", 0) for c in imagination_candidates)
            if top_score > 0.8:
                score += 0.2
                reasons.append("strong action plan available")

        # Agent knows about resources/interactables
        if isinstance(entities, dict):
            interactables = [
                eid for eid, edata in entities.items()
                if isinstance(edata, dict) and "interactable" in str(edata.get("tags", []))
            ]
            if interactables:
                score += min(0.15, len(interactables) * 0.05)
                reasons.append(f"knows {len(interactables)} interactable(s)")

        score = min(1.0, score)
        reason = "; ".join(reasons) if reasons else "no special knowledge"

        return {"score": round(score, 4), "reason": reason}


# ---------------------------------------------------------------------------
# Action mapping from goals
# ---------------------------------------------------------------------------

def _goal_to_action(
    goal: Goal,
    body_assessment: Optional[Dict[str, Any]],
    imagination_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Convert the top goal into a concrete action."""
    max_speed = 1.0
    gait = "normal"
    if body_assessment:
        max_speed = float(body_assessment.get("max_speed_factor", 1.0))
        gait = body_assessment.get("gait_hint", "normal")

    if goal.goal_type == "self_care":
        action = _SELF_CARE_ACTIONS.get(goal.target, {"type": "action.rest", "rest_type": "sleep"})
        action = dict(action)  # copy
        if action.get("type") == "action.move":
            action["speed"] = round(action.get("speed", 0.3) * max_speed, 2)
            action["gait_hint"] = gait
        return action

    if goal.goal_type == "lead":
        # Lead: speak intent + move toward better path
        # Use top imagination candidate if available
        if imagination_candidates:
            top = max(imagination_candidates, key=lambda c: c.get("score", 0))
            action = dict(top.get("action", {"type": "action.move", "direction": "forward", "speed": 0.4}))
        else:
            action = {"type": "action.move", "direction": "forward", "speed": 0.4}
        action["speed"] = round(min(action.get("speed", 0.4), 0.5) * max_speed, 2)
        action["gait_hint"] = gait
        # Prepend with speech to communicate intent
        action["speak_intent"] = f"I think we should go this way — {goal.reason}"
        return action

    if goal.goal_type == "cooperate":
        # Cooperate: use imagination candidates or default helpful action
        if imagination_candidates:
            top = max(imagination_candidates, key=lambda c: c.get("score", 0))
            action = dict(top.get("action", {"type": "action.look", "target": "player"}))
        else:
            action = {"type": "action.look", "target": "player"}
        if action.get("type") == "action.move":
            action["speed"] = round(action.get("speed", 0.4) * max_speed, 2)
            action["gait_hint"] = gait
        return action

    if goal.goal_type == "explore":
        action = {"type": "action.move", "direction": "forward", "speed": round(0.4 * max_speed, 2)}
        action["gait_hint"] = gait
        return action

    if goal.goal_type == "investigate":
        return {"type": "action.look", "target": goal.target or "novel_object"}

    if goal.goal_type == "social":
        action = {"type": "action.move", "direction": "companion", "speed": round(0.4 * max_speed, 2)}
        action["gait_hint"] = gait
        action["speak_intent"] = "Hey, how are you doing?"
        return action

    # Fallback
    return {"type": "action.look", "target": "forward"}


# ---------------------------------------------------------------------------
# Main_Module
# ---------------------------------------------------------------------------

class Main_Module(AgentModule):
    """Sovereign decision authority.  Uses GoalManager, CooperationEvaluator,
    and InitiativeEngine to make autonomous decisions each tick."""

    name = "Main_Module"

    def __init__(self) -> None:
        self.goal_manager = GoalManager()
        self.cooperation_evaluator = CooperationEvaluator()
        self.initiative_engine = InitiativeEngine()

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        # Main flow is orchestrated by runtime for strict protocol sequencing.
        return

    def publish_draft(self, blackboard: Blackboard, window_id: int) -> Dict[str, Any]:
        # --- Gather inputs ---
        imagination = blackboard.latest(window_id, "imagination.result")
        emotion = blackboard.latest(window_id, "emotion.state")
        value = blackboard.latest(window_id, "value.assessment")
        body_assessment = blackboard.get_state("body_assessment")
        world_state = blackboard.get_state("world_model")

        imagination_candidates = []
        if imagination and imagination.payload.get("candidates"):
            imagination_candidates = imagination.payload["candidates"]

        emotion_payload = emotion.payload if emotion else {}
        value_payload = value.payload if value else {}

        # --- Initiative evaluation ---
        initiative = self.initiative_engine.evaluate(world_state, imagination_candidates)
        initiative_score = initiative["score"]

        # --- Cooperation evaluation ---
        coop_eval = self.cooperation_evaluator.evaluate(
            body_assessment=body_assessment,
            emotion=emotion_payload if emotion_payload else None,
            world_state=world_state,
            initiative_score=initiative_score,
        )
        stance = coop_eval["stance"]
        cooperation_value = coop_eval["cooperation_value"]

        # --- Goal generation ---
        self.goal_manager.tick_maintenance(window_id)

        # Body-driven goals
        if body_assessment:
            self.goal_manager.generate_body_goals(body_assessment, window_id)
            social_need = float(body_assessment.get("social_need", 0.0))
            self.goal_manager.generate_social_goal(social_need, window_id)

        # Cooperation goal
        player_activity = None
        if world_state and isinstance(world_state.get("entities"), dict):
            player_data = world_state["entities"].get("player")
            if isinstance(player_data, dict):
                player_activity = player_data.get("activity")
        self.goal_manager.generate_cooperation_goal(cooperation_value, player_activity, window_id)

        # Lead goal
        if initiative_score > 0.5:
            self.goal_manager.generate_lead_goal(initiative_score, initiative["reason"], window_id)

        # Exploration goal (baseline curiosity)
        if world_state:
            self.goal_manager.generate_exploration_goal(world_state, window_id)

        # --- Select top goal and map to action ---
        top_goal = self.goal_manager.top_goal()

        if top_goal:
            action = _goal_to_action(top_goal, body_assessment, imagination_candidates)
            rationale = f"goal: {top_goal.goal_type} — {top_goal.reason} (priority {top_goal.priority:.2f}, stance: {stance})"
        else:
            # Fallback: use imagination or default
            if imagination_candidates:
                ranked = sorted(imagination_candidates, key=lambda x: x.get("score", 0.0), reverse=True)
                action = ranked[0]["action"]
                rationale = f"imagination fallback (stance: {stance})"
            else:
                action = {"type": "action.look", "target": "forward"}
                rationale = f"default orienting (stance: {stance})"

        # Emotion defensive override (safety always wins)
        if emotion_payload.get("risk_posture") == "defensive" and (
            not top_goal or top_goal.goal_type not in ("self_care",)
        ):
            action = {"type": "action.move", "direction": "backward", "speed": 0.2}
            rationale = f"emotion defensive override (stance: {stance})"

        # --- Publish goal.active ---
        goal_payload = {
            "goals": self.goal_manager.to_dict_list(),
            "active_goal": top_goal.to_dict() if top_goal else None,
            "stance": stance,
        }
        blackboard.publish(
            make_envelope(
                window_id=window_id,
                source=self.name,
                kind="goal.active",
                payload=goal_payload,
                confidence=0.8,
                priority=8,
            )
        )

        # --- Publish stance.update if changed ---
        if coop_eval["stance_changed"]:
            blackboard.publish(
                make_envelope(
                    window_id=window_id,
                    source=self.name,
                    kind="stance.update",
                    payload={
                        "previous_stance": coop_eval["previous_stance"],
                        "new_stance": stance,
                        "reason": rationale,
                        "trigger_goal": top_goal.goal_id if top_goal else None,
                    },
                    confidence=0.85,
                    priority=9,
                )
            )

        # Store cooperation eval for other modules
        blackboard.set_state("cooperation_eval", coop_eval)

        # --- Publish decision.draft ---
        draft = {
            "proposed_action": action,
            "rationale": rationale,
            "inputs": {
                "emotion": emotion_payload,
                "value": value_payload,
                "stance": stance,
                "initiative": initiative,
                "top_goal": top_goal.to_dict() if top_goal else None,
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
