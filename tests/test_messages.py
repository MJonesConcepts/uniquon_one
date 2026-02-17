import unittest

from src.agent.messages import make_envelope


class TestMessages(unittest.TestCase):
    def test_make_envelope_accepts_valid_confidence(self) -> None:
        msg = make_envelope(
            window_id=1,
            source="test",
            kind="sensor.raw",
            payload={"x": 1},
            confidence=0.5,
            priority=1,
        )
        self.assertEqual(msg.window_id, 1)
        self.assertEqual(msg.confidence, 0.5)

    def test_make_envelope_rejects_invalid_confidence(self) -> None:
        with self.assertRaises(ValueError):
            make_envelope(
                window_id=1,
                source="test",
                kind="sensor.raw",
                payload={},
                confidence=1.1,
                priority=0,
            )


if __name__ == "__main__":
    unittest.main()

