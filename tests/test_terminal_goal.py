"""Pure-Python terminal diagnostic tests. No Gazebo, ROS or torch required."""
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ros2'))
from interface import TerminalGoalController, Observation, RobotState
from latency.events import Event


def obs(x,y,yaw=0.,goal=(4.,0.)):
    return Observation(1,RobotState(x,y,yaw,0.,0.),(),goal[0],goal[1])


class TerminalGoalTests(unittest.TestCase):
    def test_outside_activation_does_not_override_pretrained_policy(self):
        terminal=TerminalGoalController()
        self.assertEqual(terminal.step(obs(2.0,0.)),(None,False,False))
        self.assertFalse(terminal.active)

    def test_activates_and_drives_toward_goal(self):
        terminal=TerminalGoalController()
        cmd,switched,arrived=terminal.step(obs(3.0,0.))
        self.assertTrue(switched)
        self.assertFalse(arrived)
        self.assertGreater(cmd.linear,0.)
        self.assertEqual(cmd.angular,0.)
        self.assertLessEqual(cmd.linear,.28)

    def test_switch_is_only_logged_once(self):
        terminal=TerminalGoalController()
        terminal.step(obs(3.0,0.))
        _,switched,_=terminal.step(obs(3.1,0.))
        self.assertFalse(switched)

    def test_correct_signed_heading(self):
        terminal=TerminalGoalController()
        cmd,_,_=terminal.step(obs(3.1,-0.3,yaw=0.))
        self.assertGreater(cmd.angular,0.)
        self.assertGreaterEqual(cmd.linear,0.)
        self.assertLessEqual(cmd.angular,1.)

    def test_turn_in_place_for_large_heading_error(self):
        terminal=TerminalGoalController()
        cmd,_,_=terminal.step(obs(3.1,0.,yaw=math.pi))
        self.assertEqual(cmd.linear,0.)
        self.assertLessEqual(abs(cmd.angular),1.)

    def test_arrival_and_stop_latched(self):
        terminal=TerminalGoalController()
        terminal.step(obs(3.0,0.))
        cmd,switched,arrived=terminal.step(obs(3.7,0.))
        self.assertEqual((cmd.linear,cmd.angular),(0.,0.))
        self.assertFalse(switched)
        self.assertTrue(arrived)
        cmd,switched,arrived=terminal.step(obs(3.0,0.))
        self.assertEqual((cmd.linear,cmd.angular),(0.,0.))
        self.assertFalse(arrived)

    def test_does_not_return_to_pretrained_after_switch(self):
        terminal=TerminalGoalController()
        terminal.step(obs(3.1,0.))
        cmd,switched,_=terminal.step(obs(2.0,0.))
        self.assertIsNotNone(cmd)
        self.assertFalse(switched)

    def test_switch_and_arrival_are_valid_recorder_events(self):
        for name in ('controller_switch','goal_arrival'):
            event=Event(name,'frame-0000001',note='simulation diagnostic')
            self.assertEqual(Event.from_json(event.json()).event,name)

    def test_bad_parameters_rejected(self):
        with self.assertRaises(ValueError):
            TerminalGoalController(activation_distance=.25,goal_tolerance=.35)
        with self.assertRaises(ValueError):
            TerminalGoalController(max_angular=float('nan'))


if __name__=='__main__':
    unittest.main()
