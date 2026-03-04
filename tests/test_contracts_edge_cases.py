"""Edge-case tests for contract validation per sensor type."""

from __future__ import annotations

import unittest

from src.agent.io.contracts import parse_unreal_message, validate_sensor_event


class TestVisualEdgeCases(unittest.TestCase):

    def test_valid_minimal_visual(self) -> None:
        event = {
            "type": "sensor.visual",
            "frame_id": 0,
            "detected_objects": [],
            "camera_pose": {},
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["frame_id"], 0)

    def test_visual_missing_frame_id(self) -> None:
        event = {
            "type": "sensor.visual",
            "detected_objects": [],
            "camera_pose": {},
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("frame_id", str(ctx.exception))

    def test_visual_missing_detected_objects(self) -> None:
        event = {
            "type": "sensor.visual",
            "frame_id": 1,
            "camera_pose": {},
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("detected_objects", str(ctx.exception))

    def test_visual_missing_camera_pose(self) -> None:
        event = {
            "type": "sensor.visual",
            "frame_id": 1,
            "detected_objects": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("camera_pose", str(ctx.exception))

    def test_visual_frame_id_wrong_type(self) -> None:
        event = {
            "type": "sensor.visual",
            "frame_id": "abc",
            "detected_objects": [],
            "camera_pose": {},
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("frame_id", str(ctx.exception))

    def test_visual_detected_objects_wrong_type(self) -> None:
        event = {
            "type": "sensor.visual",
            "frame_id": 1,
            "detected_objects": "not_a_list",
            "camera_pose": {},
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("detected_objects", str(ctx.exception))

    def test_visual_camera_pose_wrong_type(self) -> None:
        event = {
            "type": "sensor.visual",
            "frame_id": 1,
            "detected_objects": [],
            "camera_pose": "not_a_dict",
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("camera_pose", str(ctx.exception))


class TestAudioEdgeCases(unittest.TestCase):

    def test_valid_audio_without_speech_text(self) -> None:
        """speech_text is optional — omitting it should be valid (None in output)."""
        event = {
            "type": "sensor.audio",
            "sound_events": [],
        }
        result = validate_sensor_event(event)
        self.assertIsNone(result.get("speech_text"))

    def test_valid_audio_with_speech_text(self) -> None:
        event = {
            "type": "sensor.audio",
            "sound_events": ["footstep"],
            "speech_text": "hello",
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["speech_text"], "hello")

    def test_audio_empty_sound_events(self) -> None:
        event = {
            "type": "sensor.audio",
            "sound_events": [],
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["sound_events"], [])

    def test_audio_missing_sound_events(self) -> None:
        event = {
            "type": "sensor.audio",
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("sound_events", str(ctx.exception))

    def test_audio_sound_events_wrong_type(self) -> None:
        event = {
            "type": "sensor.audio",
            "sound_events": "not_a_list",
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("sound_events", str(ctx.exception))

    def test_audio_speech_text_wrong_type(self) -> None:
        event = {
            "type": "sensor.audio",
            "sound_events": [],
            "speech_text": 123,
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("speech_text", str(ctx.exception))


class TestTactileEdgeCases(unittest.TestCase):

    def test_valid_tactile_zero_force(self) -> None:
        event = {
            "type": "sensor.tactile",
            "collision_events": [],
            "contact_force": 0.0,
            "material_tags": [],
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["contact_force"], 0.0)

    def test_valid_tactile_int_force(self) -> None:
        """contact_force accepts int or float."""
        event = {
            "type": "sensor.tactile",
            "collision_events": [],
            "contact_force": 0,
            "material_tags": [],
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["contact_force"], 0)

    def test_tactile_missing_collision_events(self) -> None:
        event = {
            "type": "sensor.tactile",
            "contact_force": 0.5,
            "material_tags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("collision_events", str(ctx.exception))

    def test_tactile_missing_contact_force(self) -> None:
        event = {
            "type": "sensor.tactile",
            "collision_events": [],
            "material_tags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("contact_force", str(ctx.exception))

    def test_tactile_missing_material_tags(self) -> None:
        event = {
            "type": "sensor.tactile",
            "collision_events": [],
            "contact_force": 0.5,
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("material_tags", str(ctx.exception))

    def test_tactile_contact_force_wrong_type(self) -> None:
        event = {
            "type": "sensor.tactile",
            "collision_events": [],
            "contact_force": "strong",
            "material_tags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("contact_force", str(ctx.exception))


class TestOlfactoryEdgeCases(unittest.TestCase):

    def test_valid_olfactory_zero_concentration(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "gas_type": "none",
            "concentration": 0.0,
            "threshold_flags": [],
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["concentration"], 0.0)

    def test_valid_olfactory_int_concentration(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "gas_type": "co2",
            "concentration": 0,
            "threshold_flags": [],
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["concentration"], 0)

    def test_olfactory_missing_gas_type(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "concentration": 0.5,
            "threshold_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("gas_type", str(ctx.exception))

    def test_olfactory_missing_concentration(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "gas_type": "co2",
            "threshold_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("concentration", str(ctx.exception))

    def test_olfactory_missing_threshold_flags(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "gas_type": "co2",
            "concentration": 0.5,
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("threshold_flags", str(ctx.exception))

    def test_olfactory_concentration_wrong_type(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "gas_type": "co2",
            "concentration": "high",
            "threshold_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("concentration", str(ctx.exception))

    def test_olfactory_gas_type_wrong_type(self) -> None:
        event = {
            "type": "sensor.olfactory",
            "gas_type": 42,
            "concentration": 0.5,
            "threshold_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("gas_type", str(ctx.exception))


class TestWorldStateEdgeCases(unittest.TestCase):

    def test_valid_world_state_empty_collections(self) -> None:
        event = {
            "type": "world.state",
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        result = validate_sensor_event(event)
        self.assertEqual(result["entities"], [])

    def test_world_state_missing_entities(self) -> None:
        event = {
            "type": "world.state",
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("entities", str(ctx.exception))

    def test_world_state_missing_positions(self) -> None:
        event = {
            "type": "world.state",
            "entities": [],
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("positions", str(ctx.exception))

    def test_world_state_missing_environmental_flags(self) -> None:
        event = {
            "type": "world.state",
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("environmental_flags", str(ctx.exception))

    def test_world_state_entities_wrong_type(self) -> None:
        event = {
            "type": "world.state",
            "entities": "not_a_list",
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("entities", str(ctx.exception))

    def test_world_state_positions_wrong_type(self) -> None:
        event = {
            "type": "world.state",
            "entities": [],
            "positions": [],
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_sensor_event(event)
        self.assertIn("positions", str(ctx.exception))


class TestParseUnrealMessageEdgeCases(unittest.TestCase):

    def test_non_dict_non_list_input(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_unreal_message(42)
        self.assertIn("object or array", str(ctx.exception))

    def test_none_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_unreal_message(None)

    def test_empty_list_returns_empty(self) -> None:
        result = parse_unreal_message([])
        self.assertEqual(result, [])

    def test_missing_type_field(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_unreal_message({"no_type": True})
        self.assertIn("type", str(ctx.exception))

    def test_non_dict_event_in_list(self) -> None:
        """Event must be a dict."""
        with self.assertRaises(ValueError):
            parse_unreal_message(["not_a_dict"])


if __name__ == "__main__":
    unittest.main()
