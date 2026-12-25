"""Sensor-rate logging and recurrent-control cadence regression tests."""
import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ros2'))
from interface import control_tick_due, DEFAULT_CONTROL_PERIOD_S

class ControlCadenceTests(unittest.TestCase):
    def test_first_scan_is_allowed(self):
        self.assertTrue(control_tick_due(1_000_000_000,None,.25))

    def test_high_rate_scans_do_not_advance_policy(self):
        first=1_000_000_000
        self.assertFalse(control_tick_due(first+20_000_000,first,.25))
        self.assertFalse(control_tick_due(first+249_999_999,first,.25))
        self.assertTrue(control_tick_due(first+250_000_000,first,.25))

    def test_default_period_is_every_scan_including_crowdnav(self):
        self.assertEqual(DEFAULT_CONTROL_PERIOD_S, 0.0)
        stamps=[1_000_000_000+i*20_000_000 for i in range(50)]
        last=None
        accepted=0
        for stamp in stamps:
            if control_tick_due(stamp, last, DEFAULT_CONTROL_PERIOD_S):
                accepted+=1
                last=stamp
        self.assertEqual(accepted, len(stamps))

    def test_orca_default_all_scans(self):
        self.assertTrue(control_tick_due(1_020_000_000,1_000_000_000,0.))

    def test_sim_clock_reset_recovers(self):
        self.assertTrue(control_tick_due(100,2_000_000_000,.25))

    def test_negative_interval_rejected(self):
        with self.assertRaises(ValueError):
            control_tick_due(100,None,-.25)

if __name__=='__main__':
    unittest.main()
