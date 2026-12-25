"""Batch-script behavior, offline. Never starts Gazebo or ROS."""
import csv
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from scenarios.run_all import matrix, summarize_evidence, validate_evidence, checkpoint_status, build_scenario_command, make_row


class BatchTests(unittest.TestCase):
    def test_twenty_jobs_in_order(self):
        jobs = matrix('all')
        self.assertEqual(len(jobs), 20)
        self.assertEqual(jobs[0], ('01', 'orca'))
        self.assertEqual(jobs[9], ('10', 'orca'))
        self.assertEqual(jobs[10], ('01', 'crowdnav'))
        self.assertEqual(jobs[-1], ('10', 'crowdnav'))

    def test_one_controller(self):
        self.assertEqual(len(matrix('orca')), 10)
        self.assertEqual(len(matrix('crowdnav')), 10)

    def test_gui_passed_to_case_runner(self):
        args = SimpleNamespace(ros_python='/usr/bin/python3', seconds=10, gui=True)
        cmd = build_scenario_command(args, '05', 'orca', Path('/tmp/trials'))
        self.assertIn('--gui', cmd)
        args.gui = False
        self.assertNotIn('--gui', build_scenario_command(args, '05', 'orca', Path('/tmp/trials')))

    def test_every_scan_crowdnav_period_propagates_only_to_crowdnav(self):
        args=SimpleNamespace(ros_python='/usr/bin/python3',seconds=10,gui=False,
                             crowdnav_control_period_s=0.0)
        cn=build_scenario_command(args,'03','crowdnav',Path('/tmp/trials'))
        self.assertEqual(cn[cn.index('--crowdnav-control-period-s')+1], '0.0')
        args.crowdnav_control_period_s=0.25
        cn=build_scenario_command(args,'03','crowdnav',Path('/tmp/trials'))
        self.assertEqual(cn[cn.index('--crowdnav-control-period-s')+1], '0.25')
        oc=build_scenario_command(args,'03','orca',Path('/tmp/trials'))
        self.assertNotIn('--crowdnav-control-period-s', oc)

    def test_row_generation_py38_compatible(self):
        row = make_row('01', 'orca', Path('/tmp/trials'))
        self.assertEqual(row['case'], '01')
        self.assertEqual(row['controller'], 'orca')
        self.assertEqual(row['status'], 'not_run')
        self.assertEqual(row['result_dir'], '/tmp/trials/case_01_orca')

    def test_missing_weights_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn('missing', checkpoint_status(folder, 'models', 'weights.pt'))

    def test_event_validation_detects_controller_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.csv'
            with path.open('w', newline='') as stream:
                w = csv.DictWriter(stream, ['event', 'observation_id', 'command_id',
                                            'ros_ns', 'monotonic_ns', 'capture_ros_ns', 'note'])
                w.writeheader()
                w.writerow({'event': 'scan_received', 'observation_id': 'f1', 'ros_ns': 10,
                            'monotonic_ns': 100, 'capture_ros_ns': 1})
                w.writerow({'event': 'controller_error', 'observation_id': 'f1',
                            'note': 'model unavailable'})
            summary, note = summarize_evidence(path)
            self.assertEqual(summary['scans'], 1)
            self.assertEqual(summary['controller_errors'], 1)
            self.assertIn('model unavailable', note)
            self.assertIn('no commands', validate_evidence(summary))

    def test_good_event_sequence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.csv'
            with path.open('w', newline='') as stream:
                w = csv.DictWriter(stream, ['event', 'observation_id', 'command_id',
                                            'ros_ns', 'monotonic_ns', 'capture_ros_ns', 'note'])
                w.writeheader()
                for i, stage in enumerate(['scan_received','tracking_ready','decision_start','decision_end','cmd_publish']):
                    w.writerow({'event': stage, 'observation_id': 'f1', 'command_id': 'cmd1',
                                'ros_ns': 100000+i*1000, 'monotonic_ns': 100000+i*1000,
                                'capture_ros_ns': 90000})
            summary, _ = summarize_evidence(path)
            self.assertEqual(summary['compute_mean_ms'], .001)
            self.assertEqual(summary['commands'], 1)
            self.assertFalse(validate_evidence(summary))


if __name__ == '__main__':
    unittest.main()
