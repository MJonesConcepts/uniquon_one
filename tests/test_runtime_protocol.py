import unittest

from src.agent.runtime import UnifiedAgentRuntime


class TestRuntimeProtocol(unittest.TestCase):
    def test_single_pass_has_one_draft_and_one_commit(self) -> None:
        runtime = UnifiedAgentRuntime()
        events = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}},
            {"type": "sensor.audio", "sound_events": [], "speech_text": "all clear"},
            {"type": "sensor.tactile", "collision_events": [], "contact_force": 0.2, "material_tags": []},
            {"type": "sensor.olfactory", "gas_type": "none", "concentration": 0.0, "threshold_flags": []},
        ]
        result = runtime.tick(events)
        board = runtime.blackboard

        drafts = board.events(result.window_id, kind="decision.draft")
        commits = board.events(result.window_id, kind="decision.commit")
        self.assertEqual(len(drafts), 1)
        self.assertEqual(len(commits), 1)

    def test_challenge_overrides_draft_when_high_priority(self) -> None:
        runtime = UnifiedAgentRuntime()
        events = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}},
            {"type": "sensor.audio", "sound_events": [], "speech_text": "all clear"},
            {"type": "sensor.tactile", "collision_events": ["bump"], "contact_force": 0.9, "material_tags": []},
            {"type": "sensor.olfactory", "gas_type": "none", "concentration": 0.0, "threshold_flags": []},
        ]
        result = runtime.tick(events)
        self.assertEqual(result.committed_action.get("type"), "action.move")
        self.assertEqual(result.committed_action.get("direction"), "backward")
        self.assertEqual(result.committed_action.get("speed"), 0.3)


if __name__ == "__main__":
    unittest.main()

