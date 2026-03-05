"""Tests for Body_Module: homeostatic drives, body state, and pipeline integration."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List

from src.agent.blackboard import Blackboard
from src.agent.messages import make_envelope
from src.agent.modules.body_module import (
    Body_Module,
    BodyState,
    DriveConfig,
    HomeostaticDrives,
    CRITICAL_THRESHOLD,
)


class TestHomeostaticDrives(unittest.TestCase):
    """Unit tests for HomeostaticDrives tick logic."""

    def _default_tick_kwargs(self, **overrides) -> dict:
        defaults = dict(
            config=DriveConfig(),
            is_resting=False,
            is_sprinting=False,
            is_near_companion=False,
            is_sheltered=True,
            temperature_exposure=0.5,
            new_injury_count=0,
            ate_this_tick=False,
            drank_this_tick=False,
            eliminated_this_tick=False,
            rested_this_tick=False,
        )
        defaults.update(overrides)
        return defaults

    def test_hunger_increases_per_tick(self):
        drives = HomeostaticDrives()
        initial = drives.hunger
        drives.tick(**self._default_tick_kwargs())
        self.assertGreater(drives.hunger, initial)

    def test_thirst_increases_faster_than_hunger(self):
        d1 = HomeostaticDrives()
        d2 = HomeostaticDrives()
        d1.tick(**self._default_tick_kwargs())
        d2.tick(**self._default_tick_kwargs())
        self.assertGreater(d2.thirst, d1.hunger)

    def test_eating_reduces_hunger(self):
        drives = HomeostaticDrives(hunger=0.8)
        drives.tick(**self._default_tick_kwargs(ate_this_tick=True))
        self.assertLess(drives.hunger, 0.8)

    def test_drinking_reduces_thirst(self):
        drives = HomeostaticDrives(thirst=0.8)
        drives.tick(**self._default_tick_kwargs(drank_this_tick=True))
        self.assertLess(drives.thirst, 0.8)

    def test_fatigue_increases_when_active(self):
        drives = HomeostaticDrives()
        initial = drives.fatigue
        drives.tick(**self._default_tick_kwargs(is_resting=False))
        self.assertGreater(drives.fatigue, initial)

    def test_fatigue_decreases_when_resting(self):
        drives = HomeostaticDrives(fatigue=0.5)
        drives.tick(**self._default_tick_kwargs(is_resting=True))
        self.assertLess(drives.fatigue, 0.5)

    def test_stamina_depletes_when_sprinting(self):
        drives = HomeostaticDrives(stamina=0.8)
        drives.tick(**self._default_tick_kwargs(is_sprinting=True))
        self.assertLess(drives.stamina, 0.8)

    def test_stamina_recovers_when_idle(self):
        drives = HomeostaticDrives(stamina=0.5)
        drives.tick(**self._default_tick_kwargs(is_sprinting=False))
        self.assertGreater(drives.stamina, 0.5)

    def test_pain_spikes_on_injury(self):
        drives = HomeostaticDrives(pain=0.0)
        drives.tick(**self._default_tick_kwargs(new_injury_count=1))
        self.assertGreater(drives.pain, 0.2)

    def test_pain_decays_naturally(self):
        drives = HomeostaticDrives(pain=0.5)
        drives.tick(**self._default_tick_kwargs(new_injury_count=0))
        self.assertLess(drives.pain, 0.5)

    def test_bladder_increases_over_time(self):
        drives = HomeostaticDrives()
        initial = drives.bladder_pressure
        drives.tick(**self._default_tick_kwargs())
        self.assertGreater(drives.bladder_pressure, initial)

    def test_elimination_reduces_bladder(self):
        drives = HomeostaticDrives(bladder_pressure=0.8)
        drives.tick(**self._default_tick_kwargs(eliminated_this_tick=True))
        self.assertLess(drives.bladder_pressure, 0.8)

    def test_temperature_comfort_at_comfortable(self):
        drives = HomeostaticDrives()
        drives.tick(**self._default_tick_kwargs(temperature_exposure=0.5, is_sheltered=True))
        self.assertAlmostEqual(drives.temperature_comfort, 0.0, places=2)

    def test_temperature_discomfort_at_extreme(self):
        drives = HomeostaticDrives()
        drives.tick(**self._default_tick_kwargs(temperature_exposure=1.0, is_sheltered=False))
        self.assertGreater(drives.temperature_comfort, 0.2)

    def test_social_need_increases_when_alone(self):
        drives = HomeostaticDrives()
        initial = drives.social_need
        drives.tick(**self._default_tick_kwargs(is_near_companion=False))
        self.assertGreater(drives.social_need, initial)

    def test_social_need_decreases_near_companion(self):
        drives = HomeostaticDrives(social_need=0.5)
        drives.tick(**self._default_tick_kwargs(is_near_companion=True))
        self.assertLess(drives.social_need, 0.5)

    def test_morale_degrades_under_pressure(self):
        drives = HomeostaticDrives(hunger=0.9, thirst=0.9, pain=0.9, morale=0.8)
        drives.tick(**self._default_tick_kwargs())
        self.assertLess(drives.morale, 0.8)

    def test_all_drives_clamped_0_1(self):
        drives = HomeostaticDrives()
        # Run many ticks to push values
        for _ in range(200):
            drives.tick(**self._default_tick_kwargs(is_sprinting=True, new_injury_count=1))
        d = drives.to_dict()
        for k, v in d.items():
            self.assertGreaterEqual(v, 0.0, f"{k} below 0")
            self.assertLessEqual(v, 1.0, f"{k} above 1")

    def test_to_dict_keys(self):
        drives = HomeostaticDrives()
        d = drives.to_dict()
        expected = {"hunger", "thirst", "fatigue", "stamina", "pain",
                    "bladder_pressure", "temperature_comfort", "social_need", "morale"}
        self.assertEqual(set(d.keys()), expected)


class TestBodyState(unittest.TestCase):
    """Unit tests for BodyState from Unreal events."""

    def test_update_from_event(self):
        bs = BodyState()
        bs.update_from_event({
            "health": 0.7,
            "current_stamina": 0.4,
            "max_stamina": 1.0,
            "injury_zones": [{"zone": "left_leg", "severity": 0.5}],
            "temperature_exposure": 0.8,
            "is_sheltered": False,
            "is_near_companion": True,
        })
        self.assertAlmostEqual(bs.health, 0.7)
        self.assertAlmostEqual(bs.current_stamina, 0.4)
        self.assertEqual(len(bs.injury_zones), 1)
        self.assertFalse(bs.is_sheltered)
        self.assertTrue(bs.is_near_companion)

    def test_movement_penalty_no_injuries(self):
        bs = BodyState(injury_zones=[])
        self.assertAlmostEqual(bs.movement_penalty, 0.0)

    def test_movement_penalty_leg_injury(self):
        bs = BodyState(injury_zones=[{"zone": "left_leg", "severity": 0.8}])
        self.assertGreater(bs.movement_penalty, 0.5)

    def test_movement_penalty_arm_injury_less_impact(self):
        bs_leg = BodyState(injury_zones=[{"zone": "left_leg", "severity": 0.5}])
        bs_arm = BodyState(injury_zones=[{"zone": "left_arm", "severity": 0.5}])
        self.assertGreater(bs_leg.movement_penalty, bs_arm.movement_penalty)

    def test_max_speed_factor_healthy(self):
        bs = BodyState(health=1.0, current_stamina=1.0, max_stamina=1.0, injury_zones=[])
        self.assertAlmostEqual(bs.max_speed_factor, 1.0)

    def test_max_speed_factor_injured(self):
        bs = BodyState(health=0.5, current_stamina=0.3, max_stamina=1.0,
                       injury_zones=[{"zone": "left_leg", "severity": 0.6}])
        self.assertLess(bs.max_speed_factor, 0.5)

    def test_can_sprint_healthy(self):
        bs = BodyState(health=1.0, current_stamina=0.8, max_stamina=1.0, injury_zones=[])
        self.assertTrue(bs.can_sprint)

    def test_cannot_sprint_low_stamina(self):
        bs = BodyState(health=1.0, current_stamina=0.1, max_stamina=1.0, injury_zones=[])
        self.assertFalse(bs.can_sprint)

    def test_cannot_sprint_severe_injury(self):
        bs = BodyState(health=1.0, current_stamina=0.8, max_stamina=1.0,
                       injury_zones=[{"zone": "left_leg", "severity": 0.8}])
        self.assertFalse(bs.can_sprint)

    def test_gait_hint_normal(self):
        bs = BodyState(health=1.0, current_stamina=0.8, injury_zones=[])
        self.assertEqual(bs.gait_hint, "normal")

    def test_gait_hint_limp(self):
        bs = BodyState(health=0.5, current_stamina=0.5,
                       injury_zones=[{"zone": "left_leg", "severity": 0.8}])
        self.assertEqual(bs.gait_hint, "limp")

    def test_gait_hint_fatigued(self):
        bs = BodyState(health=0.5, current_stamina=0.1, injury_zones=[])
        self.assertEqual(bs.gait_hint, "fatigued")

    def test_gait_hint_crawl(self):
        bs = BodyState(health=0.1, current_stamina=0.1, injury_zones=[])
        self.assertEqual(bs.gait_hint, "crawl")


class TestBodyModuleProcess(unittest.TestCase):
    """Integration tests for Body_Module.process()."""

    def _make_body_event(self, **overrides) -> Dict[str, Any]:
        defaults = {
            "type": "body.state",
            "health": 0.9,
            "current_stamina": 0.7,
            "max_stamina": 1.0,
            "injury_zones": [],
            "temperature_exposure": 0.5,
            "is_sheltered": True,
            "is_near_companion": True,
        }
        defaults.update(overrides)
        return defaults

    def _publish_body_event(self, bb: Blackboard, w: int, event: Dict[str, Any]) -> None:
        bb.publish(make_envelope(
            window_id=w, source="IO_Module", kind="body.state",
            payload=event, confidence=1.0, priority=9,
        ))

    def test_publishes_body_assessment(self):
        bb = Blackboard()
        mod = Body_Module()
        w = 1
        self._publish_body_event(bb, w, self._make_body_event())
        mod.process(bb, w, [])
        assessment = bb.get_state("body_assessment")
        self.assertIsNotNone(assessment)
        self.assertIn("hunger", assessment)
        self.assertIn("health", assessment)
        self.assertIn("gait_hint", assessment)
        self.assertIn("critical_needs", assessment)

    def test_drives_accumulate_over_ticks(self):
        bb = Blackboard()
        mod = Body_Module()
        for i in range(20):
            w = i + 1
            self._publish_body_event(bb, w, self._make_body_event())
            mod.process(bb, w, [])
        assessment = bb.get_state("body_assessment")
        self.assertGreater(assessment["hunger"], 0.0)
        self.assertGreater(assessment["thirst"], 0.0)

    def test_critical_needs_detected(self):
        bb = Blackboard()
        mod = Body_Module()
        # Run many ticks to build up hunger
        for i in range(100):
            w = i + 1
            self._publish_body_event(bb, w, self._make_body_event(is_near_companion=False))
            mod.process(bb, w, [])
        assessment = bb.get_state("body_assessment")
        # At least hunger or thirst should be critical after 100 ticks
        self.assertTrue(len(assessment["critical_needs"]) > 0,
                        f"Expected critical needs after 100 ticks, got {assessment}")

    def test_injury_increases_pain(self):
        bb = Blackboard()
        mod = Body_Module()
        # Tick 1: no injuries
        w = 1
        self._publish_body_event(bb, w, self._make_body_event())
        mod.process(bb, w, [])
        pain_before = bb.get_state("body_assessment")["pain"]

        # Tick 2: new injury
        w = 2
        self._publish_body_event(bb, w, self._make_body_event(
            injury_zones=[{"zone": "left_leg", "severity": 0.5}]
        ))
        mod.process(bb, w, [])
        pain_after = bb.get_state("body_assessment")["pain"]
        self.assertGreater(pain_after, pain_before)

    def test_body_assessment_envelope_on_blackboard(self):
        bb = Blackboard()
        mod = Body_Module()
        w = 1
        self._publish_body_event(bb, w, self._make_body_event())
        mod.process(bb, w, [])
        envs = bb.events(w, kind="body.assessment")
        self.assertEqual(len(envs), 1)
        self.assertEqual(envs[0].source, "Body_Module")

    def test_eating_flag_reduces_hunger(self):
        bb = Blackboard()
        mod = Body_Module()
        # Build up hunger
        for i in range(50):
            w = i + 1
            self._publish_body_event(bb, w, self._make_body_event())
            mod.process(bb, w, [])
        hunger_before = bb.get_state("body_assessment")["hunger"]

        # Eat
        w = 51
        bb.set_state("ate_this_tick", True)
        self._publish_body_event(bb, w, self._make_body_event())
        mod.process(bb, w, [])
        hunger_after = bb.get_state("body_assessment")["hunger"]
        self.assertLess(hunger_after, hunger_before)


class TestBodyModuleChallenge(unittest.TestCase):
    """Tests for Body_Module.maybe_challenge()."""

    def test_no_challenge_when_healthy(self):
        bb = Blackboard()
        mod = Body_Module()
        w = 1
        # Publish body event and process
        bb.publish(make_envelope(
            window_id=w, source="IO_Module", kind="body.state",
            payload={"type": "body.state", "health": 1.0, "current_stamina": 1.0,
                     "max_stamina": 1.0, "injury_zones": [], "temperature_exposure": 0.5,
                     "is_sheltered": True, "is_near_companion": True},
            confidence=1.0, priority=9,
        ))
        mod.process(bb, w, [])
        # Publish a draft
        bb.publish(make_envelope(
            window_id=w, source="Main_Module", kind="decision.draft",
            payload={"proposed_action": {"type": "action.move"}, "rationale": "explore"},
            confidence=0.8, priority=7,
        ))
        mod.maybe_challenge(bb, w)
        challenges = bb.events(w, kind="decision.challenge")
        self.assertEqual(len(challenges), 0)

    def test_challenge_when_critical_need(self):
        bb = Blackboard()
        mod = Body_Module()
        # Run many ticks to build critical hunger
        for i in range(100):
            w = i + 1
            bb.publish(make_envelope(
                window_id=w, source="IO_Module", kind="body.state",
                payload={"type": "body.state", "health": 0.9, "current_stamina": 0.7,
                         "max_stamina": 1.0, "injury_zones": [], "temperature_exposure": 0.5,
                         "is_sheltered": True, "is_near_companion": False},
                confidence=1.0, priority=9,
            ))
            mod.process(bb, w, [])

        # Now on a new tick, publish draft and challenge
        w = 101
        bb.publish(make_envelope(
            window_id=w, source="IO_Module", kind="body.state",
            payload={"type": "body.state", "health": 0.9, "current_stamina": 0.7,
                     "max_stamina": 1.0, "injury_zones": [], "temperature_exposure": 0.5,
                     "is_sheltered": True, "is_near_companion": False},
            confidence=1.0, priority=9,
        ))
        mod.process(bb, w, [])

        assessment = bb.get_state("body_assessment")
        if assessment.get("critical_needs"):
            bb.publish(make_envelope(
                window_id=w, source="Main_Module", kind="decision.draft",
                payload={"proposed_action": {"type": "action.move"}, "rationale": "explore"},
                confidence=0.8, priority=7,
            ))
            mod.maybe_challenge(bb, w)
            challenges = bb.events(w, kind="decision.challenge")
            self.assertEqual(len(challenges), 1)
            self.assertIn("critical body need", challenges[0].payload["reason"])


if __name__ == "__main__":
    unittest.main()
