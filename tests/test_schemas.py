"""Tests for pydantic schema models."""

import unittest

from pydantic import ValidationError

from src.agent.schemas import (
    DecisionChallengePayload,
    DecisionCommitPayload,
    DecisionDraftPayload,
    EmotionStatePayload,
    EnvelopeModel,
    ImaginationResultPayload,
    SensorAudioPayload,
    SensorOlfactoryPayload,
    SensorTactilePayload,
    SensorVisualPayload,
    ValueAssessmentPayload,
    WorldStatePayload,
)


# ---------------------------------------------------------------------------
# Sensor payload models
# ---------------------------------------------------------------------------


class TestSensorVisualPayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = SensorVisualPayload(
            frame_id=1,
            detected_objects=[{"id": "a", "name": "crate"}],
            camera_pose={"x": 0, "y": 0, "z": 1.6},
        )
        self.assertEqual(p.frame_id, 1)

    def test_missing_frame_id(self) -> None:
        with self.assertRaises(ValidationError):
            SensorVisualPayload(
                detected_objects=[],
                camera_pose={},
            )

    def test_wrong_type_detected_objects(self) -> None:
        with self.assertRaises(ValidationError):
            SensorVisualPayload(
                frame_id=1,
                detected_objects="not_a_list",
                camera_pose={},
            )

    def test_optional_image(self) -> None:
        p = SensorVisualPayload(
            frame_id=1,
            detected_objects=[],
            camera_pose={},
            image=b"raw_bytes",
        )
        self.assertIsNotNone(p.image)


class TestSensorAudioPayload(unittest.TestCase):
    def test_valid_minimal(self) -> None:
        p = SensorAudioPayload(sound_events=["hum"])
        self.assertEqual(p.sound_events, ["hum"])
        self.assertIsNone(p.speech_text)

    def test_valid_with_speech(self) -> None:
        p = SensorAudioPayload(sound_events=[], speech_text="hello")
        self.assertEqual(p.speech_text, "hello")

    def test_missing_sound_events(self) -> None:
        with self.assertRaises(ValidationError):
            SensorAudioPayload()

    def test_wrong_type_speech_text(self) -> None:
        with self.assertRaises(ValidationError):
            SensorAudioPayload(sound_events=[], speech_text=123)


class TestSensorTactilePayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = SensorTactilePayload(
            collision_events=[],
            contact_force=0.5,
            material_tags=["wood"],
        )
        self.assertEqual(p.contact_force, 0.5)

    def test_int_contact_force(self) -> None:
        p = SensorTactilePayload(
            collision_events=[],
            contact_force=1,
            material_tags=[],
        )
        self.assertEqual(p.contact_force, 1)

    def test_missing_material_tags(self) -> None:
        with self.assertRaises(ValidationError):
            SensorTactilePayload(
                collision_events=[],
                contact_force=0.5,
            )


class TestSensorOlfactoryPayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = SensorOlfactoryPayload(
            gas_type="co2",
            concentration=0.3,
            threshold_flags=["warning"],
        )
        self.assertEqual(p.gas_type, "co2")

    def test_zero_concentration(self) -> None:
        p = SensorOlfactoryPayload(
            gas_type="none",
            concentration=0,
            threshold_flags=[],
        )
        self.assertEqual(p.concentration, 0)

    def test_missing_gas_type(self) -> None:
        with self.assertRaises(ValidationError):
            SensorOlfactoryPayload(
                concentration=0.1,
                threshold_flags=[],
            )


class TestWorldStatePayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = WorldStatePayload(
            entities=[{"id": "e1"}],
            positions={"e1": {"x": 0}},
            velocities={"e1": {"x": 1}},
            tags={"e1": ["npc"]},
            environmental_flags=["fog"],
        )
        self.assertEqual(len(p.entities), 1)

    def test_missing_entities(self) -> None:
        with self.assertRaises(ValidationError):
            WorldStatePayload(
                positions={},
                velocities={},
                tags={},
                environmental_flags=[],
            )

    def test_wrong_type_positions(self) -> None:
        with self.assertRaises(ValidationError):
            WorldStatePayload(
                entities=[],
                positions="not_a_dict",
                velocities={},
                tags={},
                environmental_flags=[],
            )


# ---------------------------------------------------------------------------
# Internal payload models
# ---------------------------------------------------------------------------


class TestDecisionDraftPayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = DecisionDraftPayload(
            proposed_action={"type": "action.move"},
            rationale="test",
        )
        self.assertEqual(p.rationale, "test")

    def test_missing_proposed_action(self) -> None:
        with self.assertRaises(ValidationError):
            DecisionDraftPayload(rationale="test")


class TestDecisionChallengePayload(unittest.TestCase):
    def test_valid_with_recommendation(self) -> None:
        p = DecisionChallengePayload(
            reason="danger",
            recommendation={"type": "action.move", "direction": "backward"},
        )
        self.assertIsNotNone(p.recommendation)

    def test_valid_without_recommendation(self) -> None:
        p = DecisionChallengePayload(reason="just a note")
        self.assertIsNone(p.recommendation)


class TestDecisionCommitPayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = DecisionCommitPayload(
            proposed_action={"type": "action.look"},
            rationale="final",
        )
        self.assertEqual(p.rationale, "final")


class TestEmotionStatePayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = EmotionStatePayload(
            valence=0.2,
            arousal=0.3,
            dominance=0.7,
            uncertainty=0.2,
            urgency_pressure=0.5,
            social_warmth=0.5,
            playfulness=0.6,
            conflict_pressure=0.0,
            risk_posture="balanced",
            verification_bias=0.2,
            helpfulness_bias=0.7,
            comms_style="brief",
            humor_enabled=True,
        )
        self.assertEqual(p.risk_posture, "balanced")

    def test_missing_field(self) -> None:
        with self.assertRaises(ValidationError):
            EmotionStatePayload(
                valence=0.2,
                arousal=0.3,
                # missing many required fields
            )


class TestValueAssessmentPayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = ValueAssessmentPayload(
            core_values=["Courage", "Curiosity"],
            risk_pressure=0.1,
            novelty=0.3,
        )
        self.assertEqual(p.risk_pressure, 0.1)

    def test_defaults(self) -> None:
        p = ValueAssessmentPayload(core_values=[])
        self.assertEqual(p.risk_pressure, 0.0)
        self.assertEqual(p.adaptive_values, {})


class TestImaginationResultPayload(unittest.TestCase):
    def test_valid(self) -> None:
        p = ImaginationResultPayload(
            candidates=[{"action": {"type": "action.move"}, "score": 0.9}]
        )
        self.assertEqual(len(p.candidates), 1)

    def test_empty_candidates(self) -> None:
        p = ImaginationResultPayload()
        self.assertEqual(p.candidates, [])


# ---------------------------------------------------------------------------
# Envelope model
# ---------------------------------------------------------------------------


class TestEnvelopeModel(unittest.TestCase):
    def _make_valid(self, **overrides) -> dict:
        base = {
            "msg_id": "abc-123",
            "ts": "2025-01-01T00:00:00Z",
            "window_id": 1,
            "source": "test",
            "kind": "sensor.raw",
            "payload": {"x": 1},
            "confidence": 0.9,
            "priority": 5,
        }
        base.update(overrides)
        return base

    def test_valid(self) -> None:
        e = EnvelopeModel(**self._make_valid())
        self.assertEqual(e.window_id, 1)

    def test_confidence_too_high(self) -> None:
        with self.assertRaises(ValidationError):
            EnvelopeModel(**self._make_valid(confidence=1.5))

    def test_confidence_too_low(self) -> None:
        with self.assertRaises(ValidationError):
            EnvelopeModel(**self._make_valid(confidence=-0.1))

    def test_unknown_kind(self) -> None:
        with self.assertRaises(ValidationError):
            EnvelopeModel(**self._make_valid(kind="unknown.kind"))

    def test_world_state_kind_accepted(self) -> None:
        e = EnvelopeModel(**self._make_valid(kind="world.state"))
        self.assertEqual(e.kind, "world.state")

    def test_all_standard_kinds_accepted(self) -> None:
        from src.agent.schemas import STANDARD_KINDS
        for kind in STANDARD_KINDS:
            e = EnvelopeModel(**self._make_valid(kind=kind))
            self.assertEqual(e.kind, kind)


if __name__ == "__main__":
    unittest.main()
