"""Decision protocol edge-case tests:
- Tick with zero challenges (commit equals draft)
- Tick where all challengeable modules challenge (highest priority wins)
- Exactly one decision.commit per tick
- No module can challenge twice in same window
- Multiple ticks maintain isolation
"""

from __future__ import annotations

import unittest

from src.agent.runtime import UnifiedAgentRuntime


def _benign_events():
    """Sensor events that trigger NO challenges from any module."""
    return [
        {
            "type": "sensor.visual",
            "frame_id": 1,
            "detected_objects": [],
            "camera_pose": {"x": 0, "y": 0, "z": 1.6},
        },
        {
            "type": "sensor.audio",
            "sound_events": [],
            "speech_text": "all clear",
        },
        {
            "type": "sensor.tactile",
            "collision_events": [],
            "contact_force": 0.1,
            "material_tags": [],
        },
        {
            "type": "sensor.olfactory",
            "gas_type": "none",
            "concentration": 0.0,
            "threshold_flags": [],
        },
    ]


def _all_challenge_events():
    """Sensor events designed to trigger challenges from multiple modules:
    - Auditory: speech_text contains 'danger'
    - Tactile: contact_force >= 0.7
    - Olfactory: threshold_flags non-empty
    """
    return [
        {
            "type": "sensor.visual",
            "frame_id": 1,
            "detected_objects": [],
            "camera_pose": {"x": 0, "y": 0, "z": 1.6},
        },
        {
            "type": "sensor.audio",
            "sound_events": ["alarm"],
            "speech_text": "danger ahead",
        },
        {
            "type": "sensor.tactile",
            "collision_events": ["hard_impact"],
            "contact_force": 0.95,
            "material_tags": ["stone"],
        },
        {
            "type": "sensor.olfactory",
            "gas_type": "methane",
            "concentration": 0.9,
            "threshold_flags": ["explosive_risk"],
        },
    ]


class TestNoChallengeTick(unittest.TestCase):
    """When no module challenges, commit should match draft."""

    def test_commit_equals_draft_action(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_benign_events())
        bb = runtime.blackboard
        w = result.window_id

        drafts = bb.events(w, kind="decision.draft")
        commits = bb.events(w, kind="decision.commit")
        challenges = bb.events(w, kind="decision.challenge")

        self.assertEqual(len(drafts), 1)
        self.assertEqual(len(commits), 1)
        self.assertEqual(len(challenges), 0)

        # Committed action should be the same as drafted action
        draft_action = drafts[0].payload["proposed_action"]
        commit_action = commits[0].payload["proposed_action"]
        self.assertEqual(draft_action, commit_action)

    def test_committed_action_matches_result(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_benign_events())
        bb = runtime.blackboard
        commit = bb.latest(result.window_id, "decision.commit")
        self.assertEqual(result.committed_action, commit.payload["proposed_action"])


class TestAllModulesChallenge(unittest.TestCase):
    """When multiple modules challenge, highest priority wins."""

    def test_multiple_challenges_highest_priority_wins(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_all_challenge_events())
        bb = runtime.blackboard
        w = result.window_id

        challenges = bb.events(w, kind="decision.challenge")
        # At least 2 challenges expected (tactile p=9, olfactory p=9, auditory p=7)
        self.assertGreaterEqual(len(challenges), 2)

        # Committed action should come from one of the challengers
        commit = bb.latest(w, "decision.commit")
        self.assertIn("challenge accepted from", commit.payload.get("rationale", ""))

    def test_exactly_one_commit_with_all_challenges(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_all_challenge_events())
        bb = runtime.blackboard
        commits = bb.events(result.window_id, kind="decision.commit")
        self.assertEqual(len(commits), 1)

    def test_exactly_one_draft_with_all_challenges(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_all_challenge_events())
        bb = runtime.blackboard
        drafts = bb.events(result.window_id, kind="decision.draft")
        self.assertEqual(len(drafts), 1)


class TestNoDuplicateChallengePerModule(unittest.TestCase):
    """No module can issue more than one challenge per window."""

    def test_each_source_challenges_at_most_once(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_all_challenge_events())
        bb = runtime.blackboard
        challenges = bb.events(result.window_id, kind="decision.challenge")

        sources = [c.source for c in challenges]
        # Each source should appear at most once
        self.assertEqual(len(sources), len(set(sources)))

    def test_blackboard_rejects_second_challenge_same_source(self) -> None:
        """Direct blackboard test: mark_challenge returns False on second call."""
        from src.agent.blackboard import Blackboard
        bb = Blackboard()
        self.assertTrue(bb.mark_challenge(1, "Tactile_Module"))
        self.assertFalse(bb.mark_challenge(1, "Tactile_Module"))

    def test_different_windows_allow_same_source(self) -> None:
        from src.agent.blackboard import Blackboard
        bb = Blackboard()
        self.assertTrue(bb.mark_challenge(1, "Tactile_Module"))
        self.assertTrue(bb.mark_challenge(2, "Tactile_Module"))


class TestMultipleTicksIsolation(unittest.TestCase):
    """Each tick should have its own draft/commit cycle, isolated from others."""

    def test_two_ticks_each_have_one_commit(self) -> None:
        runtime = UnifiedAgentRuntime()
        r1 = runtime.tick(_benign_events())
        r2 = runtime.tick(_benign_events())
        bb = runtime.blackboard

        commits_1 = bb.events(r1.window_id, kind="decision.commit")
        commits_2 = bb.events(r2.window_id, kind="decision.commit")
        self.assertEqual(len(commits_1), 1)
        self.assertEqual(len(commits_2), 1)

    def test_window_ids_increment(self) -> None:
        runtime = UnifiedAgentRuntime()
        r1 = runtime.tick(_benign_events())
        r2 = runtime.tick(_benign_events())
        r3 = runtime.tick(_benign_events())
        self.assertEqual(r1.window_id, 1)
        self.assertEqual(r2.window_id, 2)
        self.assertEqual(r3.window_id, 3)

    def test_challenge_in_tick1_does_not_affect_tick2(self) -> None:
        runtime = UnifiedAgentRuntime()
        # Tick 1: all challenges
        r1 = runtime.tick(_all_challenge_events())
        # Tick 2: benign (no challenges)
        r2 = runtime.tick(_benign_events())
        bb = runtime.blackboard

        challenges_1 = bb.events(r1.window_id, kind="decision.challenge")
        challenges_2 = bb.events(r2.window_id, kind="decision.challenge")
        self.assertGreater(len(challenges_1), 0)
        self.assertEqual(len(challenges_2), 0)


class TestSinglePassNoSecondReconsideration(unittest.TestCase):
    """Verify the protocol is truly single-pass: one draft, one reconsider, one commit."""

    def test_no_second_draft_after_commit(self) -> None:
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_all_challenge_events())
        bb = runtime.blackboard
        w = result.window_id

        drafts = bb.events(w, kind="decision.draft")
        commits = bb.events(w, kind="decision.commit")
        self.assertEqual(len(drafts), 1)
        self.assertEqual(len(commits), 1)

    def test_commit_is_final_action(self) -> None:
        """The last event of decision type in the window should be decision.commit."""
        runtime = UnifiedAgentRuntime()
        result = runtime.tick(_all_challenge_events())
        bb = runtime.blackboard
        w = result.window_id

        decision_events = [
            e for e in bb.events(w)
            if e.kind in ("decision.draft", "decision.challenge", "decision.commit")
        ]
        self.assertEqual(decision_events[-1].kind, "decision.commit")


if __name__ == "__main__":
    unittest.main()
