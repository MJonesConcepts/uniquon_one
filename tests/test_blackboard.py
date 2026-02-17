import unittest

from src.agent.blackboard import Blackboard


class TestBlackboard(unittest.TestCase):
    def test_one_challenge_per_source_per_window(self) -> None:
        board = Blackboard()
        self.assertTrue(board.mark_challenge(1, "Auditory_Module"))
        self.assertFalse(board.mark_challenge(1, "Auditory_Module"))
        self.assertTrue(board.mark_challenge(1, "Visual_Module"))
        self.assertTrue(board.mark_challenge(2, "Auditory_Module"))


if __name__ == "__main__":
    unittest.main()

