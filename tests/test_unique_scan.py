"""Regression tests for 10Hz unique sensor scan handling."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ros2'))
from interface import ScanTimestampFilter, control_tick_due
from scenarios.run_all import summarize_evidence, build_scenario_command
from latency.events import Event

class SensorTimestampTests(unittest.TestCase):
    def test_four_callbacks_one_acquisition(self):
        gate=ScanTimestampFilter()
        results=[gate.classify(1_000_000_000,'laser') for _ in range(4)]
        self.assertEqual(results,['accepted','duplicate','duplicate','duplicate'])

    def test_280_sensor_frames_not_1120_recurrent_steps(self):
        gate=ScanTimestampFilter()
        accepted=[]
        for stamp in range(1_000_000_000, 1_000_000_000+280*100_000_000, 100_000_000):
            for _ in range(4):
                if gate.classify(stamp,'lidar')=='accepted':
                    accepted.append(stamp)
        self.assertEqual(len(accepted),280)
        self.assertTrue(all(control_tick_due(stamp,None,0.0) for stamp in accepted))

    def test_earlier_stamp_does_not_move_gate_backward(self):
        gate=ScanTimestampFilter()
        self.assertEqual(gate.classify(10_000_000_000,'laser'),'accepted')
        self.assertEqual(gate.classify(9_900_000_000,'laser'),'out_of_order')
        self.assertEqual(gate.classify(10_000_000_000,'laser'),'duplicate')
        self.assertEqual(gate.classify(10_100_000_000,'laser'),'accepted')

    def test_large_clock_rollback_resets_sensor_gate(self):
        gate=ScanTimestampFilter()
        gate.classify(12_000_000_000,'laser')
        self.assertEqual(gate.classify(2_000_000_000,'laser'),'clock_reset')
        self.assertEqual(gate.classify(2_000_000_000,'laser'),'duplicate')
        self.assertEqual(gate.classify(2_100_000_000,'laser'),'accepted')

    def test_different_frame_is_separate(self):
        gate=ScanTimestampFilter()
        self.assertEqual(gate.classify(1_000_000_000,'scan_A'),'accepted')
        self.assertEqual(gate.classify(1_000_000_000,'scan_B'),'accepted')

    def test_invalid_stamp_rejected(self):
        with self.assertRaises(ValueError):
            ScanTimestampFilter().classify(0,'scan')

    def test_event_contract_includes_repeated_callbacks(self):
        for event in ('scan_duplicate','scan_out_of_order','scan_clock_reset'):
            self.assertEqual(Event(event,'raw-frame').event,event)

    def test_summary_counts_unique_vs_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.csv'
            fields=['event','observation_id','command_id','controller','ros_ns','monotonic_ns','capture_ros_ns','value','note']
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields)
                w.writeheader()
                for i,name in enumerate(('scan_received','scan_duplicate','scan_duplicate','scan_duplicate',
                                          'tracking_ready','decision_start','decision_end','cmd_publish')):
                    w.writerow(dict(event=name,observation_id='f'+str(i) if name=='scan_duplicate' else 'f0',
                                    controller='orca',ros_ns=(i+1)*1000,monotonic_ns=(i+1)*1000,
                                    capture_ros_ns=1,value=0,note=''))
            result,_=summarize_evidence(p)
            self.assertEqual(result['scans'],1)
            self.assertEqual(result['duplicate_scans'],3)
            self.assertEqual(result['raw_scan_callbacks'],4)
            self.assertEqual(result['commands'],1)

    def test_batch_forwards_optional_legacy_flag(self):
        args=SimpleNamespace(ros_python='/usr/bin/python3',seconds=25,gui=False,
                             crowdnav_control_period_s=0,allow_duplicate_scans=True)
        cmd=build_scenario_command(args,'03','crowdnav',Path('/tmp/x'))
        self.assertIn('--allow-duplicate-scans',cmd)
        args.allow_duplicate_scans=False
        cmd=build_scenario_command(args,'03','crowdnav',Path('/tmp/x'))
        self.assertNotIn('--allow-duplicate-scans',cmd)

if __name__=='__main__':
    unittest.main()
