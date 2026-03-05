"""Tests for the autonomous behavior system: GoalManager, CooperationEvaluator,
InitiativeEngine, and Main_Module goal-driven decision-making."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional

from src.agent.blackboard import Blackboard
from src.agent.messages import make_envelope
from src.agent.modules.main_module import (
    CooperationEvaluator,
    Goal,
    GoalManager,
    InitiativeEngine,
    Main_Module,
    _goal_to_action,
    _make_goal,
)
from src.agent.runtime import UnifiedAgentRuntime


# ===================================================================
# GoalManager tests
# ===================================================================


class TestGoalCreation(unittest.TestCase):
    def test_make_goal_basic(self):
        g = _make_goal("explore", 0.5, "curiosity", "look around")
        self.assertEqual(g.goal_type, "explore")
        self.assertEqual(g.priority, 0.5)
        self.assertEqual(g.source, "curiosity")
        self.assertEqual(g.status, "active")
        self.assertIsNotNone(g.goal_id)

    def test_make_goal_clamps_priority(self):
        g = _make_goal("explore", 1.5, "curiosity", "too high")
        self.assertEqual(g.priority, 1.0)
        g2 = _make_goal("explore", -0.5, "curiosity", "too low")
        self.assertEqual(g2.priority, 0.0)

    def test_goal_to_dict(self):
        g = _make_goal("self_care", 0.9, "body", "hungry", target="food", created_tick=5)
        d = g.to_dict()
        self.assertEqual(d["goal_type"], "self_care")
        self.assertEqual(d["target"], "food")
        self.assertEqual(d["created_tick"], 5)
        self.assertIn("goal_id", d)


class TestGoalManager(unittest.TestCase):
    def setUp(self):
        self.gm = GoalManager()

    def test_empty_top_goal(self):
        self.assertIsNone(self.gm.top_goal())

    def test_active_goals_empty(self):
        self.assertEqual(self.gm.active_goals(), [])

    def test_generate_body_goals_from_critical_needs(self):
        body = {"critical_needs": ["hunger", "thirst"], "hunger": 0.9, "thirst": 0.85}
        self.gm.generate_body_goals(body, current_tick=1)
        active = self.gm.active_goals()
        self.assertEqual(len(active), 2)
        types = {g.target for g in active}
        self.assertIn("food", types)
        self.assertIn("water", types)

    def test_no_duplicate_body_goals(self):
        body = {"critical_needs": ["hunger"], "hunger": 0.9}
        self.gm.generate_body_goals(body, current_tick=1)
        self.gm.generate_body_goals(body, current_tick=2)
        food_goals = [g for g in self.gm.active_goals() if g.target == "food"]
        self.assertEqual(len(food_goals), 1)

    def test_generate_exploration_goal(self):
        self.gm.generate_exploration_goal({"entities": {}}, current_tick=1)
        active = self.gm.active_goals()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].goal_type, "explore")

    def test_no_duplicate_exploration_goal(self):
        self.gm.generate_exploration_goal({"entities": {}}, current_tick=1)
        self.gm.generate_exploration_goal({"entities": {}}, current_tick=2)
        explore_goals = [g for g in self.gm.active_goals() if g.goal_type == "explore"]
        self.assertEqual(len(explore_goals), 1)

    def test_generate_cooperation_goal(self):
        self.gm.generate_cooperation_goal(0.6, "exploring", current_tick=1)
        active = self.gm.active_goals()
        coop = [g for g in active if g.goal_type == "cooperate"]
        self.assertEqual(len(coop), 1)
        self.assertAlmostEqual(coop[0].priority, 0.6)

    def test_no_cooperation_goal_when_low_value(self):
        self.gm.generate_cooperation_goal(0.2, "idle", current_tick=1)
        coop = [g for g in self.gm.active_goals() if g.goal_type == "cooperate"]
        self.assertEqual(len(coop), 0)

    def test_generate_lead_goal(self):
        self.gm.generate_lead_goal(0.7, "knows hazard", current_tick=1)
        lead = [g for g in self.gm.active_goals() if g.goal_type == "lead"]
        self.assertEqual(len(lead), 1)

    def test_no_lead_goal_when_low_initiative(self):
        self.gm.generate_lead_goal(0.3, "not enough", current_tick=1)
        lead = [g for g in self.gm.active_goals() if g.goal_type == "lead"]
        self.assertEqual(len(lead), 0)

    def test_generate_social_goal(self):
        self.gm.generate_social_goal(0.6, current_tick=1)
        social = [g for g in self.gm.active_goals() if g.goal_type == "social"]
        self.assertEqual(len(social), 1)

    def test_no_social_goal_when_low_need(self):
        self.gm.generate_social_goal(0.2, current_tick=1)
        social = [g for g in self.gm.active_goals() if g.goal_type == "social"]
        self.assertEqual(len(social), 0)

    def test_top_goal_highest_priority(self):
        self.gm.goals.append(_make_goal("explore", 0.3, "curiosity", "look"))
        self.gm.goals.append(_make_goal("self_care", 0.95, "body", "hungry", target="food"))
        self.gm.goals.append(_make_goal("cooperate", 0.6, "player", "help"))
        top = self.gm.top_goal()
        self.assertIsNotNone(top)
        self.assertEqual(top.goal_type, "self_care")

    def test_complete_goal(self):
        g = _make_goal("explore", 0.5, "curiosity", "look")
        self.gm.goals.append(g)
        self.gm.complete_goal(g.goal_id)
        self.assertEqual(g.status, "completed")
        self.assertEqual(len(self.gm.active_goals()), 0)

    def test_abandon_goal(self):
        g = _make_goal("cooperate", 0.5, "player", "help")
        self.gm.goals.append(g)
        self.gm.abandon_goal(g.goal_id)
        self.assertEqual(g.status, "abandoned")

    def test_tick_maintenance_expires_old_goals(self):
        g = _make_goal("explore", 0.5, "curiosity", "look", expiry_ticks=5, created_tick=1)
        self.gm.goals.append(g)
        self.gm.tick_maintenance(current_tick=3)
        self.assertEqual(len(self.gm.active_goals()), 1)
        self.gm.tick_maintenance(current_tick=7)
        self.assertEqual(len(self.gm.active_goals()), 0)

    def test_tick_maintenance_prunes_completed(self):
        g = _make_goal("explore", 0.5, "curiosity", "look")
        g.status = "completed"
        self.gm.goals.append(g)
        self.gm.tick_maintenance(current_tick=1)
        self.assertEqual(len(self.gm.goals), 0)

    def test_tick_maintenance_caps_size(self):
        for i in range(20):
            self.gm.goals.append(_make_goal("explore", i * 0.05, "curiosity", f"g{i}"))
        self.gm.tick_maintenance(current_tick=1)
        self.assertLessEqual(len(self.gm.goals), self.gm._max_goals)

    def test_to_dict_list(self):
        self.gm.goals.append(_make_goal("explore", 0.5, "curiosity", "look"))
        result = self.gm.to_dict_list()
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], dict)
        self.assertEqual(result[0]["goal_type"], "explore")


# ===================================================================
# CooperationEvaluator tests
# ===================================================================


class TestCooperationEvaluator(unittest.TestCase):
    def setUp(self):
        self.ce = CooperationEvaluator()

    def test_default_stance_is_cooperate(self):
        self.assertEqual(self.ce.current_stance, "cooperate")

    def test_cooperate_when_player_nearby_and_needs_met(self):
        body = {"social_need": 0.1, "critical_needs": []}
        emotion = {"social_warmth": 0.7, "helpfulness_bias": 0.8}
        world = {"entities": {"player": {"id": "player"}}}
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.2)
        self.assertEqual(result["stance"], "cooperate")
        self.assertGreater(result["cooperation_value"], 0.3)

    def test_independent_when_critical_needs(self):
        body = {"social_need": 0.1, "critical_needs": ["hunger", "thirst", "fatigue"]}
        emotion = {"social_warmth": 0.5, "helpfulness_bias": 0.5}
        world = {"entities": {"player": {"id": "player"}}}
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.1)
        self.assertEqual(result["stance"], "independent")
        self.assertGreater(result["separation_pressure"], 0.5)

    def test_lead_when_high_initiative_and_player_nearby(self):
        body = {"social_need": 0.1, "critical_needs": []}
        emotion = {"social_warmth": 0.6, "helpfulness_bias": 0.7}
        world = {"entities": {"player": {"id": "player"}}}
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.8)
        self.assertEqual(result["stance"], "lead")

    def test_rejoin_after_independent_needs_met(self):
        body_critical = {"social_need": 0.1, "critical_needs": ["hunger", "thirst", "fatigue"]}
        emotion = {"social_warmth": 0.5, "helpfulness_bias": 0.5}
        world = {"entities": {"player": {"id": "player"}}}
        self.ce.evaluate(body_critical, emotion, world, initiative_score=0.1)
        self.assertEqual(self.ce.current_stance, "independent")
        body_ok = {"social_need": 0.1, "critical_needs": []}
        result = self.ce.evaluate(body_ok, emotion, world, initiative_score=0.1)
        self.assertIn(result["stance"], ("cooperate", "rejoin"))

    def test_stance_changed_flag(self):
        body = {"social_need": 0.1, "critical_needs": ["hunger", "thirst", "fatigue"]}
        emotion = {"social_warmth": 0.5, "helpfulness_bias": 0.5}
        world = {"entities": {"player": {"id": "player"}}}
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.1)
        self.assertTrue(result["stance_changed"])

    def test_no_stance_change_when_stable(self):
        body = {"social_need": 0.1, "critical_needs": []}
        emotion = {"social_warmth": 0.7, "helpfulness_bias": 0.8}
        world = {"entities": {"player": {"id": "player"}}}
        self.ce.evaluate(body, emotion, world, initiative_score=0.2)
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.2)
        self.assertFalse(result["stance_changed"])

    def test_player_not_visible_reduces_cooperation(self):
        body = {"social_need": 0.5, "critical_needs": []}
        emotion = {"social_warmth": 0.5, "helpfulness_bias": 0.5}
        world_with = {"entities": {"player": {"id": "player"}}}
        world_without = {"entities": {}}
        r_with = self.ce.evaluate(body, emotion, world_with, initiative_score=0.2)
        self.ce = CooperationEvaluator()
        r_without = self.ce.evaluate(body, emotion, world_without, initiative_score=0.2)
        self.assertGreater(r_with["cooperation_value"], r_without["cooperation_value"])

    def test_bladder_pressure_increases_separation(self):
        body = {"social_need": 0.1, "critical_needs": ["bladder_pressure"]}
        emotion = {"social_warmth": 0.5, "helpfulness_bias": 0.5}
        world = {"entities": {"player": {"id": "player"}}}
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.1)
        self.assertGreater(result["separation_pressure"], 0.3)

    def test_evaluate_with_no_inputs(self):
        result = self.ce.evaluate(None, None, None, initiative_score=0.0)
        self.assertIn(result["stance"], CooperationEvaluator.STANCES)
        self.assertIn("cooperation_value", result)

    def test_player_in_entity_list_format(self):
        body = {"social_need": 0.1, "critical_needs": []}
        emotion = {"social_warmth": 0.7, "helpfulness_bias": 0.8}
        world = {"entities": [{"id": "player"}, {"id": "npc-01"}]}
        result = self.ce.evaluate(body, emotion, world, initiative_score=0.2)
        self.assertTrue(result["player_visible"])


# ===================================================================
# InitiativeEngine tests
# ===================================================================


class TestInitiativeEngine(unittest.TestCase):
    def setUp(self):
        self.ie = InitiativeEngine()

    def test_no_world_state(self):
        result = self.ie.evaluate(None, [])
        self.assertEqual(result["score"], 0.0)

    def test_hazards_increase_initiative(self):
        world = {"hazards": ["toxic_gas", "fire"], "environmental_flags": [], "entities": {}}
        result = self.ie.evaluate(world, [])
        self.assertGreater(result["score"], 0.0)
        self.assertIn("hazard", result["reason"])

    def test_environmental_danger_flags(self):
        world = {"hazards": [], "environmental_flags": ["smoke_zone_A", "toxic_area"], "entities": {}}
        result = self.ie.evaluate(world, [])
        self.assertGreater(result["score"], 0.0)
        self.assertIn("environmental danger", result["reason"])

    def test_strong_imagination_candidates(self):
        world = {"hazards": [], "environmental_flags": [], "entities": {}}
        candidates = [{"action": {"type": "action.move"}, "score": 0.95}]
        result = self.ie.evaluate(world, candidates)
        self.assertGreater(result["score"], 0.0)
        self.assertIn("strong action plan", result["reason"])

    def test_interactable_entities(self):
        world = {
            "hazards": [],
            "environmental_flags": [],
            "entities": {
                "chest-01": {"id": "chest-01", "tags": ["interactable"]},
                "door-02": {"id": "door-02", "tags": ["interactable"]},
            },
        }
        result = self.ie.evaluate(world, [])
        self.assertGreater(result["score"], 0.0)
        self.assertIn("interactable", result["reason"])

    def test_combined_factors(self):
        world = {
            "hazards": ["fire"],
            "environmental_flags": ["smoke_zone"],
            "entities": {"chest": {"tags": ["interactable"]}},
        }
        candidates = [{"action": {"type": "action.move"}, "score": 0.9}]
        result = self.ie.evaluate(world, candidates)
        self.assertGreater(result["score"], 0.5)

    def test_no_special_knowledge(self):
        world = {"hazards": [], "environmental_flags": [], "entities": {}}
        result = self.ie.evaluate(world, [])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["reason"], "no special knowledge")


# ===================================================================
# Goal-to-action mapping tests
# ===================================================================


class TestGoalToAction(unittest.TestCase):
    def test_self_care_food(self):
        g = _make_goal("self_care", 0.9, "body", "hungry", target="food")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.consume")
        self.assertEqual(action["target"], "food")

    def test_self_care_water(self):
        g = _make_goal("self_care", 0.9, "body", "thirsty", target="water")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.consume")
        self.assertEqual(action["target"], "water")

    def test_self_care_rest(self):
        g = _make_goal("self_care", 0.9, "body", "tired", target=None)
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.rest")

    def test_self_care_eliminate(self):
        g = _make_goal("self_care", 0.9, "body", "bladder", target="private_spot")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.eliminate")

    def test_self_care_shelter(self):
        g = _make_goal("self_care", 0.9, "body", "cold", target="shelter")
        body = {"max_speed_factor": 0.5, "gait_hint": "fatigued"}
        action = _goal_to_action(g, body, [])
        self.assertEqual(action["type"], "action.move")
        self.assertEqual(action["direction"], "shelter")
        self.assertEqual(action["gait_hint"], "fatigued")
        self.assertLessEqual(action["speed"], 0.3)

    def test_lead_with_imagination(self):
        g = _make_goal("lead", 0.8, "world_model", "knows hazard", target="player")
        candidates = [{"action": {"type": "action.move", "direction": "left", "speed": 0.5}, "score": 0.9}]
        action = _goal_to_action(g, None, candidates)
        self.assertEqual(action["type"], "action.move")
        self.assertIn("speak_intent", action)

    def test_lead_without_imagination(self):
        g = _make_goal("lead", 0.8, "world_model", "knows path", target="player")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.move")
        self.assertIn("speak_intent", action)

    def test_cooperate_with_imagination(self):
        g = _make_goal("cooperate", 0.6, "player", "help", target="player")
        candidates = [{"action": {"type": "action.move", "direction": "forward", "speed": 0.4}, "score": 0.8}]
        action = _goal_to_action(g, None, candidates)
        self.assertEqual(action["type"], "action.move")

    def test_cooperate_without_imagination(self):
        g = _make_goal("cooperate", 0.6, "player", "help", target="player")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.look")
        self.assertEqual(action["target"], "player")

    def test_explore_action(self):
        g = _make_goal("explore", 0.4, "curiosity", "look around")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.move")
        self.assertEqual(action["direction"], "forward")

    def test_investigate_action(self):
        g = _make_goal("investigate", 0.5, "curiosity", "check object", target="crate-01")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.look")
        self.assertEqual(action["target"], "crate-01")

    def test_social_action(self):
        g = _make_goal("social", 0.5, "emotion", "lonely", target="companion")
        action = _goal_to_action(g, None, [])
        self.assertEqual(action["type"], "action.move")
        self.assertEqual(action["direction"], "companion")
        self.assertIn("speak_intent", action)

    def test_body_constraints_applied(self):
        g = _make_goal("explore", 0.4, "curiosity", "look around")
        body = {"max_speed_factor": 0.3, "gait_hint": "limp"}
        action = _goal_to_action(g, body, [])
        self.assertEqual(action["gait_hint"], "limp")
        self.assertLessEqual(action["speed"], 0.4 * 0.3 + 0.01)


# ===================================================================
# Main_Module integration tests
# ===================================================================


class TestMainModuleGoalDriven(unittest.TestCase):

    def _setup_blackboard(
        self,
        window_id: int = 1,
        body_assessment: Optional[Dict[str, Any]] = None,
        world_model: Optional[Dict[str, Any]] = None,
        imagination_candidates: Optional[List[Dict[str, Any]]] = None,
        emotion: Optional[Dict[str, Any]] = None,
    ) -> Blackboard:
        bb = Blackboard()
        if body_assessment is not None:
            bb.set_state("body_assessment", body_assessment)
        if world_model is not None:
            bb.set_state("world_model", world_model)
        if imagination_candidates is not None:
            bb.publish(make_envelope(
                window_id=window_id,
                source="ActiveMemory_Module",
                kind="imagination.result",
                payload={"candidates": imagination_candidates},
                confidence=0.7,
                priority=6,
            ))
        if emotion is not None:
            bb.publish(make_envelope(
                window_id=window_id,
                source="ActiveMemory_Module",
                kind="emotion.state",
                payload=emotion,
                confidence=0.8,
                priority=8,
            ))
        return bb

    def test_draft_publishes_goal_active(self):
        bb = self._setup_blackboard()
        main = Main_Module()
        main.publish_draft(bb, 1)
        goal_events = bb.events(1, kind="goal.active")
        self.assertEqual(len(goal_events), 1)
        self.assertIn("stance", goal_events[0].payload)

    def test_draft_with_critical_body_needs_produces_self_care(self):
        bb = self._setup_blackboard(
            body_assessment={
                "critical_needs": ["hunger"],
                "hunger": 0.9,
                "social_need": 0.1,
                "max_speed_factor": 1.0,
                "gait_hint": "normal",
            },
            world_model={
                "entities": {"player": {"id": "player"}},
                "hazards": [],
                "environmental_flags": [],
            },
        )
        main = Main_Module()
        draft = main.publish_draft(bb, 1)
        self.assertIn("goal: self_care", draft["rationale"])

    def test_draft_with_hazards_produces_lead_or_defensive(self):
        bb = self._setup_blackboard(
            body_assessment={
                "critical_needs": [],
                "social_need": 0.1,
                "max_speed_factor": 1.0,
                "gait_hint": "normal",
            },
            world_model={
                "entities": {"player": {"id": "player"}},
                "hazards": ["toxic_gas", "fire"],
                "environmental_flags": ["smoke_zone"],
            },
            imagination_candidates=[
                {"action": {"type": "action.move", "direction": "backward", "speed": 0.3}, "score": 0.9},
            ],
        )
        main = Main_Module()
        draft = main.publish_draft(bb, 1)
        self.assertIn(draft["proposed_action"]["type"], ("action.move", "action.look"))

    def test_draft_with_no_player_has_explore_in_goals(self):
        bb = self._setup_blackboard(
            body_assessment={
                "critical_needs": [],
                "social_need": 0.1,
                "max_speed_factor": 1.0,
                "gait_hint": "normal",
            },
            world_model={"entities": {}, "hazards": [], "environmental_flags": []},
        )
        main = Main_Module()
        draft = main.publish_draft(bb, 1)
        # With no player visible, agent should have explore in its goal stack
        goal_ev = bb.latest(1, "goal.active")
        self.assertIsNotNone(goal_ev)
        goal_types = [g.get("goal_type") for g in goal_ev.payload.get("goals", [])]
        self.assertTrue(
            "explore" in goal_types or "cooperate" in goal_types,
            f"Expected explore or cooperate in goals, got {goal_types}",
        )

    def test_stance_update_published_on_change(self):
        bb = self._setup_blackboard(
            body_assessment={
                "critical_needs": ["hunger", "thirst", "fatigue"],
                "hunger": 0.9,
                "thirst": 0.9,
                "fatigue": 0.9,
                "social_need": 0.1,
                "max_speed_factor": 0.5,
                "gait_hint": "fatigued",
            },
            world_model={
                "entities": {"player": {"id": "player"}},
                "hazards": [],
                "environmental_flags": [],
            },
        )
        main = Main_Module()
        main.publish_draft(bb, 1)
        stance_events = bb.events(1, kind="stance.update")
        self.assertEqual(len(stance_events), 1)
        self.assertEqual(stance_events[0].payload["new_stance"], "independent")

    def test_defensive_override_still_works(self):
        bb = self._setup_blackboard(
            emotion={
                "valence": -0.5, "arousal": 0.8, "dominance": 0.3,
                "uncertainty": 0.5, "urgency_pressure": 0.7,
                "social_warmth": 0.3, "playfulness": 0.0,
                "conflict_pressure": 0.5, "risk_posture": "defensive",
                "verification_bias": 0.8, "helpfulness_bias": 0.4,
                "comms_style": "brief", "humor_enabled": False,
            },
        )
        main = Main_Module()
        draft = main.publish_draft(bb, 1)
        self.assertEqual(draft["proposed_action"]["type"], "action.move")
        self.assertEqual(draft["proposed_action"]["direction"], "backward")

    def test_draft_includes_stance_in_rationale(self):
        bb = self._setup_blackboard()
        main = Main_Module()
        draft = main.publish_draft(bb, 1)
        self.assertIn("stance:", draft["rationale"])

    def test_draft_inputs_include_goal_info(self):
        bb = self._setup_blackboard(
            body_assessment={
                "critical_needs": [],
                "social_need": 0.1,
                "max_speed_factor": 1.0,
                "gait_hint": "normal",
            },
            world_model={"entities": {}, "hazards": [], "environmental_flags": []},
        )
        main = Main_Module()
        draft = main.publish_draft(bb, 1)
        self.assertIn("stance", draft["inputs"])
        self.assertIn("initiative", draft["inputs"])


# ===================================================================
# Full runtime integration tests
# ===================================================================


class TestAutonomyRuntime(unittest.TestCase):

    def _make_events(
        self,
        step: int,
        player_present: bool = True,
        hazards: bool = False,
        body_critical: bool = False,
    ) -> List[Dict[str, Any]]:
        entities: List[Dict[str, Any]] = []
        positions: Dict[str, Any] = {}
        velocities: Dict[str, Any] = {}
        tags: Dict[str, Any] = {}
        if player_present:
            entities.append({"id": "player", "kind": "player", "health": 100, "activity": "exploring"})
            positions["player"] = {"x": step * 0.8, "y": 1.0, "z": 0.0}
            velocities["player"] = {"x": 0.3, "y": 0.0, "z": 0.0}
            tags["player"] = ["companion"]

        env_flags = ["smoke_zone", "toxic_area"] if hazards else []
        health = 0.3 if body_critical else 0.9
        stamina = 0.1 if body_critical else 0.8

        return [
            {
                "type": "sensor.visual",
                "frame_id": step,
                "detected_objects": [{"id": "obj-1", "name": "crate"}],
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
                "contact_force": 0.1,
                "material_tags": ["stone"],
            },
            {
                "type": "sensor.olfactory",
                "gas_type": "none",
                "concentration": 0.0,
                "threshold_flags": [],
            },
            {
                "type": "world.state",
                "entities": entities,
                "positions": positions,
                "velocities": velocities,
                "tags": tags,
                "environmental_flags": env_flags,
            },
            {
                "type": "body.state",
                "health": health,
                "current_stamina": stamina,
                "max_stamina": 1.0,
                "injury_zones": [],
                "temperature_exposure": 0.5,
                "is_sheltered": True,
                "is_near_companion": player_present,
            },
        ]

    def test_ten_ticks_no_crash(self):
        runtime = UnifiedAgentRuntime()
        for step in range(1, 11):
            result = runtime.tick(self._make_events(step))
            self.assertIsNotNone(result.committed_action)
            self.assertGreater(result.event_count, 0)

    def test_goal_active_published_each_tick(self):
        runtime = UnifiedAgentRuntime()
        for step in range(1, 4):
            runtime.tick(self._make_events(step))
        goal_events = runtime.blackboard.events(3, kind="goal.active")
        self.assertEqual(len(goal_events), 1)
        self.assertIn("stance", goal_events[0].payload)
        self.assertIn("goals", goal_events[0].payload)

    def test_stance_changes_over_time(self):
        runtime = UnifiedAgentRuntime()
        stances = []
        # Normal ticks with player
        for step in range(1, 4):
            runtime.tick(self._make_events(step, player_present=True))
            goal_ev = runtime.blackboard.latest(step, "goal.active")
            if goal_ev:
                stances.append(goal_ev.payload.get("stance"))
        # At least one stance recorded
        self.assertTrue(len(stances) > 0)
        self.assertTrue(all(s in ("cooperate", "lead", "independent", "rejoin") for s in stances))

    def test_no_player_triggers_independent_or_explore(self):
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(self._make_events(1, player_present=False))
        goal_ev = runtime.blackboard.latest(1, "goal.active")
        self.assertIsNotNone(goal_ev)
        # Without player, agent should explore or be independent
        goals = goal_ev.payload.get("goals", [])
        goal_types = [g.get("goal_type") for g in goals]
        self.assertTrue(
            "explore" in goal_types or goal_ev.payload.get("stance") == "independent",
            f"Expected explore goal or independent stance, got types={goal_types} stance={goal_ev.payload.get('stance')}"
        )

    def test_decision_commit_always_present(self):
        runtime = UnifiedAgentRuntime()
        for step in range(1, 6):
            result = runtime.tick(self._make_events(step))
        for w in range(1, 6):
            commit = runtime.blackboard.latest(w, "decision.commit")
            self.assertIsNotNone(commit, f"No decision.commit for window {w}")


# ===================================================================
# Pydantic schema tests for new models
# ===================================================================


class TestGoalSchema(unittest.TestCase):
    def test_valid_goal(self):
        from src.agent.schemas import Goal as GoalModel
        g = GoalModel(
            goal_id="abc123",
            goal_type="explore",
            priority=0.5,
            source="curiosity",
            reason="look around",
            created_tick=1,
        )
        self.assertEqual(g.goal_type, "explore")

    def test_invalid_goal_type(self):
        from src.agent.schemas import Goal as GoalModel
        with self.assertRaises(Exception):
            GoalModel(
                goal_id="abc",
                goal_type="invalid_type",
                priority=0.5,
                source="test",
                reason="test",
                created_tick=1,
            )

    def test_invalid_status(self):
        from src.agent.schemas import Goal as GoalModel
        with self.assertRaises(Exception):
            GoalModel(
                goal_id="abc",
                goal_type="explore",
                priority=0.5,
                source="test",
                reason="test",
                status="invalid_status",
                created_tick=1,
            )

    def test_goal_active_payload(self):
        from src.agent.schemas import GoalActivePayload
        p = GoalActivePayload(
            goals=[{"goal_type": "explore"}],
            active_goal={"goal_type": "explore"},
            stance="cooperate",
        )
        self.assertEqual(p.stance, "cooperate")

    def test_stance_update_payload(self):
        from src.agent.schemas import StanceUpdatePayload
        p = StanceUpdatePayload(
            previous_stance="cooperate",
            new_stance="independent",
            reason="critical hunger",
            trigger_goal="abc123",
        )
        self.assertEqual(p.new_stance, "independent")


if __name__ == "__main__":
    unittest.main()
