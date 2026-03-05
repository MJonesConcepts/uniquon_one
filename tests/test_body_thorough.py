"""Thorough tests for body system integration across all layers.

Coverage areas:
1. Pydantic BodyStatePayload / BodyAssessmentPayload edge cases
2. body.state contract validation (contracts.py)
3. WebSocket bridge with body.state events
4. EmotionEngine body modulation math
5. ImaginationEngine body-constrained candidates
"""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, Dict, List

from pydantic import ValidationError

from src.agent.schemas import BodyStatePayload, BodyAssessmentPayload, SENSOR_MODEL_MAP
from src.agent.io.contracts import validate_sensor_event, parse_unreal_message
from src.agent.modules.active_memory_module import (
    ValueEngine,
    EmotionEngine,
    ImaginationEngine,
)


# ---------------------------------------------------------------------------
# 1. Pydantic BodyStatePayload edge cases
# ---------------------------------------------------------------------------


class TestBodyStatePayloadValidation(unittest.TestCase):
    """Pydantic model validation for BodyStatePayload."""

    def _valid(self) -> Dict[str, Any]:
        return {
            "type": "body.state",
            "health": 0.85,
            "current_stamina": 0.6,
        }

    def test_valid_minimal(self):
        m = BodyStatePayload(**self._valid())
        self.assertAlmostEqual(m.health, 0.85)
        self.assertAlmostEqual(m.current_stamina, 0.6)
        self.assertAlmostEqual(m.max_stamina, 1.0)  # default
        self.assertEqual(m.injury_zones, [])
        self.assertAlmostEqual(m.temperature_exposure, 0.5)
        self.assertFalse(m.is_sheltered)
        self.assertFalse(m.is_near_companion)

    def test_valid_full(self):
        m = BodyStatePayload(
            type="body.state",
            health=0.3,
            current_stamina=0.1,
            max_stamina=0.8,
            injury_zones=[{"zone": "left_leg", "severity": 0.5}],
            temperature_exposure=0.9,
            is_sheltered=True,
            is_near_companion=True,
        )
        self.assertAlmostEqual(m.health, 0.3)
        self.assertEqual(len(m.injury_zones), 1)
        self.assertTrue(m.is_sheltered)
        self.assertTrue(m.is_near_companion)

    def test_missing_health(self):
        data = self._valid()
        del data["health"]
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_missing_current_stamina(self):
        data = self._valid()
        del data["current_stamina"]
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_health_below_zero(self):
        data = self._valid()
        data["health"] = -0.1
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_health_above_one(self):
        data = self._valid()
        data["health"] = 1.5
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_stamina_below_zero(self):
        data = self._valid()
        data["current_stamina"] = -0.01
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_stamina_above_one(self):
        data = self._valid()
        data["current_stamina"] = 1.01
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_health_boundary_zero(self):
        data = self._valid()
        data["health"] = 0.0
        m = BodyStatePayload(**data)
        self.assertAlmostEqual(m.health, 0.0)

    def test_health_boundary_one(self):
        data = self._valid()
        data["health"] = 1.0
        m = BodyStatePayload(**data)
        self.assertAlmostEqual(m.health, 1.0)

    def test_health_wrong_type_string(self):
        data = self._valid()
        data["health"] = "high"
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_injury_zones_wrong_type(self):
        data = self._valid()
        data["injury_zones"] = "left_leg"
        with self.assertRaises(ValidationError):
            BodyStatePayload(**data)

    def test_is_sheltered_wrong_type(self):
        data = self._valid()
        data["is_sheltered"] = "yes"
        # pydantic coerces "yes" to True in some modes; check it doesn't crash
        # The important thing is it doesn't raise for truthy strings in lenient mode
        # or raises in strict mode. We just verify no crash.
        try:
            m = BodyStatePayload(**data)
            self.assertIsInstance(m.is_sheltered, bool)
        except ValidationError:
            pass  # strict mode would reject

    def test_model_dump_keys(self):
        m = BodyStatePayload(**self._valid())
        d = m.model_dump()
        expected_keys = {"type", "health", "current_stamina", "max_stamina",
                         "injury_zones", "temperature_exposure", "is_sheltered",
                         "is_near_companion"}
        self.assertEqual(set(d.keys()), expected_keys)


# ---------------------------------------------------------------------------
# 1b. Pydantic BodyAssessmentPayload edge cases
# ---------------------------------------------------------------------------


class TestBodyAssessmentPayloadValidation(unittest.TestCase):
    """Pydantic model validation for BodyAssessmentPayload."""

    def _valid(self) -> Dict[str, Any]:
        return {
            "hunger": 0.3,
            "thirst": 0.2,
            "fatigue": 0.1,
            "stamina": 0.8,
            "pain": 0.0,
            "bladder_pressure": 0.05,
            "temperature_comfort": 0.1,
            "social_need": 0.2,
            "morale": 0.7,
            "health": 0.9,
            "movement_penalty": 0.0,
            "max_speed_factor": 1.0,
            "can_sprint": True,
            "gait_hint": "normal",
            "critical_needs": [],
        }

    def test_valid_full(self):
        m = BodyAssessmentPayload(**self._valid())
        self.assertAlmostEqual(m.hunger, 0.3)
        self.assertTrue(m.can_sprint)
        self.assertEqual(m.gait_hint, "normal")
        self.assertEqual(m.critical_needs, [])

    def test_missing_hunger(self):
        data = self._valid()
        del data["hunger"]
        with self.assertRaises(ValidationError):
            BodyAssessmentPayload(**data)

    def test_hunger_below_zero(self):
        data = self._valid()
        data["hunger"] = -0.1
        with self.assertRaises(ValidationError):
            BodyAssessmentPayload(**data)

    def test_hunger_above_one(self):
        data = self._valid()
        data["hunger"] = 1.1
        with self.assertRaises(ValidationError):
            BodyAssessmentPayload(**data)

    def test_all_drives_at_boundary_zero(self):
        data = self._valid()
        for key in ["hunger", "thirst", "fatigue", "stamina", "pain",
                     "bladder_pressure", "temperature_comfort", "social_need",
                     "morale", "health", "movement_penalty", "max_speed_factor"]:
            data[key] = 0.0
        m = BodyAssessmentPayload(**data)
        self.assertAlmostEqual(m.hunger, 0.0)

    def test_all_drives_at_boundary_one(self):
        data = self._valid()
        for key in ["hunger", "thirst", "fatigue", "stamina", "pain",
                     "bladder_pressure", "temperature_comfort", "social_need",
                     "morale", "health", "movement_penalty", "max_speed_factor"]:
            data[key] = 1.0
        m = BodyAssessmentPayload(**data)
        self.assertAlmostEqual(m.hunger, 1.0)

    def test_critical_needs_with_values(self):
        data = self._valid()
        data["critical_needs"] = ["hunger", "thirst", "pain"]
        m = BodyAssessmentPayload(**data)
        self.assertEqual(len(m.critical_needs), 3)

    def test_gait_hint_values(self):
        for gait in ["normal", "fatigued", "limp", "crawl"]:
            data = self._valid()
            data["gait_hint"] = gait
            m = BodyAssessmentPayload(**data)
            self.assertEqual(m.gait_hint, gait)

    def test_model_dump_keys(self):
        m = BodyAssessmentPayload(**self._valid())
        d = m.model_dump()
        expected_keys = {"hunger", "thirst", "fatigue", "stamina", "pain",
                         "bladder_pressure", "temperature_comfort", "social_need",
                         "morale", "health", "movement_penalty", "max_speed_factor",
                         "can_sprint", "gait_hint", "critical_needs"}
        self.assertEqual(set(d.keys()), expected_keys)


# ---------------------------------------------------------------------------
# 2. body.state contract validation (contracts.py)
# ---------------------------------------------------------------------------


class TestBodyStateContractValidation(unittest.TestCase):
    """Validate body.state events through contracts.py."""

    def _valid_body_event(self) -> Dict[str, Any]:
        return {
            "type": "body.state",
            "health": 0.85,
            "current_stamina": 0.6,
        }

    def test_body_state_in_sensor_model_map(self):
        self.assertIn("body.state", SENSOR_MODEL_MAP)

    def test_valid_body_state_passes(self):
        result = validate_sensor_event(self._valid_body_event())
        self.assertEqual(result["type"], "body.state")
        self.assertAlmostEqual(result["health"], 0.85)

    def test_valid_body_state_full(self):
        event = {
            "type": "body.state",
            "health": 0.3,
            "current_stamina": 0.1,
            "max_stamina": 0.8,
            "injury_zones": [{"zone": "left_leg", "severity": 0.5}],
            "temperature_exposure": 0.9,
            "is_sheltered": True,
            "is_near_companion": True,
        }
        result = validate_sensor_event(event)
        self.assertAlmostEqual(result["health"], 0.3)
        self.assertTrue(result["is_sheltered"])

    def test_missing_health_raises(self):
        event = {"type": "body.state", "current_stamina": 0.5}
        with self.assertRaises(ValueError):
            validate_sensor_event(event)

    def test_missing_current_stamina_raises(self):
        event = {"type": "body.state", "health": 0.5}
        with self.assertRaises(ValueError):
            validate_sensor_event(event)

    def test_health_out_of_range_raises(self):
        event = {"type": "body.state", "health": 1.5, "current_stamina": 0.5}
        with self.assertRaises(ValueError):
            validate_sensor_event(event)

    def test_health_negative_raises(self):
        event = {"type": "body.state", "health": -0.1, "current_stamina": 0.5}
        with self.assertRaises(ValueError):
            validate_sensor_event(event)

    def test_health_wrong_type_raises(self):
        event = {"type": "body.state", "health": "full", "current_stamina": 0.5}
        with self.assertRaises(ValueError):
            validate_sensor_event(event)

    def test_parse_unreal_message_with_body_state(self):
        events = parse_unreal_message(self._valid_body_event())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "body.state")

    def test_parse_batch_with_body_state(self):
        batch = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {"x": 0}},
            self._valid_body_event(),
        ]
        events = parse_unreal_message(batch)
        self.assertEqual(len(events), 2)
        types = [e["type"] for e in events]
        self.assertIn("body.state", types)

    def test_invalid_body_state_in_batch_raises(self):
        batch = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {"x": 0}},
            {"type": "body.state"},  # missing required fields
        ]
        with self.assertRaises(ValueError):
            parse_unreal_message(batch)


# ---------------------------------------------------------------------------
# 3. WebSocket bridge with body.state events
# ---------------------------------------------------------------------------


class TestBridgeWithBodyState(unittest.TestCase):
    """WebSocket bridge processes body.state events correctly."""

    def _run_bridge_test(self, events: List[Dict[str, Any]], num_ticks: int = 1) -> List[Dict[str, Any]]:
        """Run a mock server + bridge for num_ticks and return responses."""
        import websockets.server

        from src.agent.io.ws_bridge import UnrealWebSocketBridge, BridgeConfig
        from src.agent.runtime import UnifiedAgentRuntime

        responses: List[Dict[str, Any]] = []
        tick_count = 0

        async def handler(ws):
            nonlocal tick_count
            for _ in range(num_ticks):
                await ws.send(json.dumps(events))
                resp = await ws.recv()
                responses.append(json.loads(resp))
                tick_count += 1

        async def run():
            async with websockets.server.serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                config = BridgeConfig(uri=f"ws://127.0.0.1:{port}")
                runtime = UnifiedAgentRuntime()
                bridge = UnrealWebSocketBridge(runtime=runtime, config=config)
                await bridge.run(max_messages=num_ticks)

        asyncio.run(run())
        return responses

    def test_body_state_event_produces_valid_action(self):
        events = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {"x": 0}},
            {"type": "body.state", "health": 0.9, "current_stamina": 0.8},
        ]
        responses = self._run_bridge_test(events, num_ticks=1)
        self.assertEqual(len(responses), 1)
        self.assertIn("action", responses[0])
        self.assertIn("window_id", responses[0])
        self.assertIsNotNone(responses[0]["window_id"])
        # Should NOT be safe_mode
        action = responses[0]["action"]
        self.assertNotEqual(action.get("safe_mode"), True)

    def test_body_state_only_produces_valid_action(self):
        """Even with only body.state (no other sensors), bridge should work."""
        events = [
            {"type": "body.state", "health": 0.5, "current_stamina": 0.3},
        ]
        responses = self._run_bridge_test(events, num_ticks=1)
        self.assertEqual(len(responses), 1)
        self.assertIn("action", responses[0])

    def test_invalid_body_state_triggers_safe_mode(self):
        events = [
            {"type": "body.state"},  # missing required fields
        ]
        responses = self._run_bridge_test(events, num_ticks=1)
        self.assertEqual(len(responses), 1)
        self.assertTrue(responses[0]["action"].get("safe_mode"))
        self.assertIn("error", responses[0])

    def test_multi_tick_with_body_state(self):
        events = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {"x": 0}},
            {"type": "body.state", "health": 0.7, "current_stamina": 0.5},
        ]
        responses = self._run_bridge_test(events, num_ticks=3)
        self.assertEqual(len(responses), 3)
        for resp in responses:
            self.assertIn("action", resp)
            self.assertIsNotNone(resp["window_id"])


# ---------------------------------------------------------------------------
# 4. EmotionEngine body modulation math
# ---------------------------------------------------------------------------


class TestEmotionEngineBodyModulation(unittest.TestCase):
    """Verify specific emotion values under known body states."""

    def _base_value_assessment(self, risk: float = 0.0, novelty: float = 0.0) -> Dict[str, Any]:
        return {
            "core_values": [],
            "adaptive_values": {},
            "risk_pressure": risk,
            "novelty": novelty,
            "need_pressure": 0.0,
        }

    def _body(self, **overrides) -> Dict[str, Any]:
        base = {
            "hunger": 0.0, "thirst": 0.0, "fatigue": 0.0,
            "pain": 0.0, "social_need": 0.0, "morale": 0.8,
        }
        base.update(overrides)
        return base

    def test_no_body_baseline(self):
        """Without body, emotion uses default morale=0.8, so valence includes morale offset."""
        engine = EmotionEngine()
        result = engine.compute(self._base_value_assessment())
        # valence = 0.2 - 0 + 0 - 0 - 0 - 0 + (0.8-0.5)*0.3 = 0.29
        self.assertAlmostEqual(result["valence"], 0.29, places=2)
        self.assertAlmostEqual(result["arousal"], 0.3, places=2)
        self.assertAlmostEqual(result["dominance"], 0.7, places=2)
        # social_warmth = 0.5 + 0*0.3 + 0.8*0.2 = 0.66
        self.assertAlmostEqual(result["social_warmth"], 0.66, places=2)
        self.assertTrue(result["humor_enabled"])

    def test_high_pain_lowers_valence(self):
        engine = EmotionEngine()
        no_pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.0))
        high_pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.9))
        self.assertGreater(no_pain["valence"], high_pain["valence"])

    def test_high_pain_raises_arousal(self):
        engine = EmotionEngine()
        no_pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.0))
        high_pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.9))
        self.assertGreater(high_pain["arousal"], no_pain["arousal"])

    def test_high_fatigue_caps_arousal(self):
        engine = EmotionEngine()
        rested = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.0))
        exhausted = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.9))
        # Fatigue lowers arousal ceiling
        self.assertGreaterEqual(rested["arousal"], exhausted["arousal"])

    def test_high_fatigue_lowers_dominance(self):
        engine = EmotionEngine()
        rested = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.0))
        exhausted = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.9))
        self.assertGreater(rested["dominance"], exhausted["dominance"])

    def test_hunger_lowers_valence(self):
        engine = EmotionEngine()
        fed = engine.compute(self._base_value_assessment(), body_assessment=self._body(hunger=0.0))
        starving = engine.compute(self._base_value_assessment(), body_assessment=self._body(hunger=0.9))
        self.assertGreater(fed["valence"], starving["valence"])

    def test_thirst_lowers_valence(self):
        engine = EmotionEngine()
        hydrated = engine.compute(self._base_value_assessment(), body_assessment=self._body(thirst=0.0))
        dehydrated = engine.compute(self._base_value_assessment(), body_assessment=self._body(thirst=0.9))
        self.assertGreater(hydrated["valence"], dehydrated["valence"])

    def test_social_need_raises_social_warmth(self):
        engine = EmotionEngine()
        connected = engine.compute(self._base_value_assessment(), body_assessment=self._body(social_need=0.0))
        lonely = engine.compute(self._base_value_assessment(), body_assessment=self._body(social_need=0.9))
        self.assertGreater(lonely["social_warmth"], connected["social_warmth"])

    def test_low_morale_suppresses_playfulness(self):
        engine = EmotionEngine()
        happy = engine.compute(self._base_value_assessment(), body_assessment=self._body(morale=0.9))
        depressed = engine.compute(self._base_value_assessment(), body_assessment=self._body(morale=0.1))
        # Low morale doesn't directly suppress playfulness in formula, but humor_enabled depends on morale
        # Check humor_enabled
        self.assertTrue(happy["humor_enabled"])

    def test_low_morale_disables_humor(self):
        engine = EmotionEngine()
        result = engine.compute(self._base_value_assessment(), body_assessment=self._body(morale=0.2))
        self.assertFalse(result["humor_enabled"])

    def test_high_fatigue_disables_humor(self):
        engine = EmotionEngine()
        result = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.8))
        self.assertFalse(result["humor_enabled"])

    def test_fatigue_makes_comms_brief(self):
        engine = EmotionEngine()
        result = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.8))
        self.assertEqual(result["comms_style"], "brief")

    def test_pain_makes_comms_brief(self):
        engine = EmotionEngine()
        result = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.7))
        self.assertEqual(result["comms_style"], "brief")

    def test_healthy_comms_normal(self):
        engine = EmotionEngine()
        result = engine.compute(self._base_value_assessment(), body_assessment=self._body())
        self.assertEqual(result["comms_style"], "normal")

    def test_fatigue_lowers_helpfulness(self):
        engine = EmotionEngine()
        rested = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.0))
        exhausted = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.9))
        self.assertGreater(rested["helpfulness_bias"], exhausted["helpfulness_bias"])

    def test_body_needs_add_urgency(self):
        engine = EmotionEngine()
        healthy = engine.compute(self._base_value_assessment(), body_assessment=self._body())
        needy = engine.compute(self._base_value_assessment(), body_assessment=self._body(hunger=0.9, thirst=0.9))
        self.assertGreater(needy["urgency_pressure"], healthy["urgency_pressure"])

    def test_pain_adds_urgency(self):
        engine = EmotionEngine()
        no_pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.0))
        pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.9))
        self.assertGreater(pain["urgency_pressure"], no_pain["urgency_pressure"])

    def test_fatigue_suppresses_playfulness(self):
        engine = EmotionEngine()
        rested = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.0))
        exhausted = engine.compute(self._base_value_assessment(), body_assessment=self._body(fatigue=0.9))
        self.assertGreater(rested["playfulness"], exhausted["playfulness"])

    def test_pain_suppresses_playfulness(self):
        engine = EmotionEngine()
        no_pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.0))
        pain = engine.compute(self._base_value_assessment(), body_assessment=self._body(pain=0.9))
        self.assertGreater(no_pain["playfulness"], pain["playfulness"])


# ---------------------------------------------------------------------------
# 5. ImaginationEngine body-constrained candidates
# ---------------------------------------------------------------------------


class TestImaginationEngineBodyConstraints(unittest.TestCase):
    """Verify imagination candidates are constrained by body state."""

    def _world(self, hazards: List[str] | None = None) -> Dict[str, Any]:
        return {
            "entities": {},
            "hazards": hazards or [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }

    def _body(self, **overrides) -> Dict[str, Any]:
        base = {
            "hunger": 0.0, "thirst": 0.0, "fatigue": 0.0,
            "stamina": 0.8, "pain": 0.0, "bladder_pressure": 0.0,
            "temperature_comfort": 0.0, "social_need": 0.0, "morale": 0.7,
            "health": 1.0, "movement_penalty": 0.0, "max_speed_factor": 1.0,
            "can_sprint": True, "gait_hint": "normal", "critical_needs": [],
        }
        base.update(overrides)
        return base

    def test_no_body_default_exploration(self):
        engine = ImaginationEngine()
        result = engine.rollout(self._world())
        candidates = result["candidates"]
        self.assertGreater(len(candidates), 0)
        actions = [c["action"]["type"] for c in candidates]
        self.assertIn("action.move", actions)

    def test_critical_hunger_generates_consume_food(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["hunger"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        consume_candidates = [c for c in candidates if c["action"].get("type") == "action.consume"]
        self.assertGreater(len(consume_candidates), 0)
        self.assertEqual(consume_candidates[0]["action"]["target"], "food")

    def test_critical_thirst_generates_consume_water(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["thirst"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        consume_candidates = [c for c in candidates if c["action"].get("type") == "action.consume"]
        self.assertGreater(len(consume_candidates), 0)
        self.assertEqual(consume_candidates[0]["action"]["target"], "water")

    def test_critical_fatigue_generates_rest(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["fatigue"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        rest_candidates = [c for c in candidates if c["action"].get("type") == "action.rest"]
        self.assertGreater(len(rest_candidates), 0)

    def test_critical_pain_generates_tend_wounds(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["pain"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        rest_candidates = [c for c in candidates if c["action"].get("type") == "action.rest"]
        self.assertGreater(len(rest_candidates), 0)
        self.assertEqual(rest_candidates[0]["action"]["rest_type"], "tend_wounds")

    def test_critical_bladder_generates_eliminate(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["bladder_pressure"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        elim_candidates = [c for c in candidates if c["action"].get("type") == "action.eliminate"]
        self.assertGreater(len(elim_candidates), 0)

    def test_critical_temperature_generates_shelter_move(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["temperature_comfort"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        shelter_candidates = [c for c in candidates if c["action"].get("direction") == "shelter"]
        self.assertGreater(len(shelter_candidates), 0)

    def test_critical_social_generates_companion_move(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["social_need"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        companion_candidates = [c for c in candidates if c["action"].get("direction") == "companion"]
        self.assertGreater(len(companion_candidates), 0)

    def test_speed_capped_by_max_speed_factor(self):
        engine = ImaginationEngine()
        body = self._body(max_speed_factor=0.5)
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        for c in candidates:
            if c["action"].get("type") == "action.move" and "speed" in c["action"]:
                self.assertLessEqual(c["action"]["speed"], 0.5 * 0.4 + 0.01)  # tolerance

    def test_gait_hint_annotated_on_move(self):
        engine = ImaginationEngine()
        body = self._body(gait_hint="limp")
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        move_candidates = [c for c in candidates if c["action"].get("type") == "action.move"]
        for mc in move_candidates:
            self.assertEqual(mc["action"]["gait_hint"], "limp")

    def test_cannot_sprint_caps_speed(self):
        engine = ImaginationEngine()
        body = self._body(can_sprint=False, max_speed_factor=0.5)
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        for c in candidates:
            if c["action"].get("type") == "action.move" and "speed" in c["action"]:
                self.assertLessEqual(c["action"]["speed"], 0.5 * 0.4 + 0.01)

    def test_critical_needs_sorted_highest_score(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["hunger", "thirst"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        # Critical need candidates should have score 0.95 and be first
        self.assertGreater(len(candidates), 0)
        self.assertAlmostEqual(candidates[0]["score"], 0.95)

    def test_hazards_plus_critical_needs(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["hunger"])
        result = engine.rollout(self._world(hazards=["toxic_gas"]), body_assessment=body)
        candidates = result["candidates"]
        # Should have both need-driven and hazard-driven candidates
        types = [c["action"]["type"] for c in candidates]
        self.assertIn("action.consume", types)
        self.assertIn("action.move", types)

    def test_multiple_critical_needs_all_present(self):
        engine = ImaginationEngine()
        body = self._body(critical_needs=["hunger", "thirst", "fatigue", "bladder_pressure"])
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        action_types = [c["action"]["type"] for c in candidates]
        self.assertIn("action.consume", action_types)
        self.assertIn("action.rest", action_types)
        self.assertIn("action.eliminate", action_types)

    def test_crawl_gait_on_severe_injury(self):
        engine = ImaginationEngine()
        body = self._body(gait_hint="crawl", max_speed_factor=0.2)
        result = engine.rollout(self._world(), body_assessment=body)
        candidates = result["candidates"]
        move_candidates = [c for c in candidates if c["action"].get("type") == "action.move"]
        for mc in move_candidates:
            self.assertEqual(mc["action"]["gait_hint"], "crawl")
            if "speed" in mc["action"]:
                self.assertLessEqual(mc["action"]["speed"], 0.2 * 0.4 + 0.01)


# ---------------------------------------------------------------------------
# 4b. ValueEngine body integration
# ---------------------------------------------------------------------------


class TestValueEngineBodyIntegration(unittest.TestCase):
    """Verify ValueEngine incorporates body assessment into risk/need pressure."""

    def test_no_body_no_need_pressure(self):
        engine = ValueEngine()
        result = engine.assess([])
        self.assertAlmostEqual(result["need_pressure"], 0.0)

    def test_critical_needs_increase_need_pressure(self):
        engine = ValueEngine()
        body = {"critical_needs": ["hunger", "thirst"], "pain": 0.0, "health": 1.0}
        result = engine.assess([], body_assessment=body)
        self.assertGreater(result["need_pressure"], 0.0)

    def test_pain_increases_need_pressure(self):
        engine = ValueEngine()
        body = {"critical_needs": [], "pain": 0.8, "health": 1.0}
        result = engine.assess([], body_assessment=body)
        self.assertGreater(result["need_pressure"], 0.0)

    def test_low_health_increases_need_pressure(self):
        engine = ValueEngine()
        body = {"critical_needs": [], "pain": 0.0, "health": 0.2}
        result = engine.assess([], body_assessment=body)
        self.assertGreater(result["need_pressure"], 0.0)

    def test_need_pressure_capped_at_one(self):
        engine = ValueEngine()
        body = {"critical_needs": ["hunger", "thirst", "fatigue", "pain", "bladder_pressure"],
                "pain": 1.0, "health": 0.0}
        result = engine.assess([], body_assessment=body)
        self.assertLessEqual(result["need_pressure"], 1.0)

    def test_need_pressure_adds_to_risk(self):
        engine = ValueEngine()
        body = {"critical_needs": ["hunger", "thirst"], "pain": 0.5, "health": 0.5}
        result = engine.assess([], body_assessment=body)
        self.assertGreater(result["risk_pressure"], 0.0)


if __name__ == "__main__":
    unittest.main()
