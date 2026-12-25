"""Tests that do not need ROS, torch, or Gazebo."""
import math
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ros2'))
from crowdnav_service import decode_policy_action, GOAL_TOLERANCE_M


class ActionTests(unittest.TestCase):
    def test_holonomic_forward(self):
        v, w, _ = decode_policy_action(1.0, 0.0, 'holonomic', 0., 0., 1.0)
        self.assertAlmostEqual(v, .28)
        self.assertAlmostEqual(w, 0.)

    def test_holonomic_sideways_requires_turn_in_place(self):
        v, w, _ = decode_policy_action(0., 1.0, 'holonomic', 0., 0., 1.0)
        self.assertEqual(v, 0.)
        self.assertAlmostEqual(w, 1.)

    def test_holonomic_does_not_accumulate_velocity(self):
        v1, w1, prev = decode_policy_action(.2, 0., 'holonomic', 0., 0., 1.0)
        v2, w2, _ = decode_policy_action(.2, 0., 'holonomic', 0., prev, 1.0)
        self.assertEqual((v1, w1), (v2, w2))

    def test_holonomic_reverse_heading_turns_without_forward_motion(self):
        v, w, _ = decode_policy_action(-1., 0., 'holonomic', 0., 0., 1.)
        self.assertEqual(v, 0.)
        self.assertLessEqual(abs(w), 1.)

    def test_unicycle_increment(self):
        v, w, prev = decode_policy_action(.2, .2, 'unicycle', 0., .1, 1.0)
        self.assertAlmostEqual(v, .187)
        self.assertAlmostEqual(w, .6)
        self.assertEqual(prev, v)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            decode_policy_action(float('nan'), 1., 'holonomic', 0., 0., 1.)

    def test_reject_unknown_kinematics(self):
        with self.assertRaises(ValueError):
            decode_policy_action(0., 0., 'other', 0., 0., 1.)
        self.assertAlmostEqual(GOAL_TOLERANCE_M, .35)


if __name__ == '__main__':
    unittest.main()
