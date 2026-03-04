import unittest

from src.agent.io.contracts import parse_unreal_message


class TestContracts(unittest.TestCase):
    def test_parse_valid_batch(self) -> None:
        payload = [
            {
                "type": "sensor.visual",
                "frame_id": 1,
                "detected_objects": [],
                "camera_pose": {},
            },
            {
                "type": "sensor.audio",
                "sound_events": [],
                "speech_text": "all clear",
            },
        ]
        events = parse_unreal_message(payload)
        self.assertEqual(len(events), 2)

    def test_parse_invalid_event_missing_required_field(self) -> None:
        payload = {
            "type": "sensor.olfactory",
            "gas_type": "co2",
            "concentration": 0.3,
        }
        with self.assertRaises(ValueError):
            parse_unreal_message(payload)

    def test_parse_invalid_type(self) -> None:
        payload = {"type": "sensor.unknown"}
        with self.assertRaises(ValueError):
            parse_unreal_message(payload)


if __name__ == "__main__":
    unittest.main()

