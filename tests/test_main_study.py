"""Main study selection and offline reporting tests; no Gazebo or ROS required."""
import csv
from pathlib import Path
import tempfile
import unittest
from scenarios.run_all import parse_cases, matrix
from latency.main_study_report import build_rows


class MainStudyTests(unittest.TestCase):
    def test_main_suite_skips_isolated_case_01(self):
        jobs = matrix('all', parse_cases('02-10'))
        self.assertEqual(len(jobs), 18)
        self.assertEqual(jobs[0], ('02', 'orca'))
        self.assertEqual(jobs[8], ('10', 'orca'))
        self.assertEqual(jobs[9], ('02', 'crowdnav'))
        self.assertEqual(jobs[-1], ('10', 'crowdnav'))

    def test_case_selection(self):
        self.assertEqual(parse_cases('02,04-06,10'), ('02','04','05','06','10'))
        for value in ('', '02-01', '02,02', '00', '11', '02,,03', 'a-b'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_cases(value)

    def test_missing_evidence_remains_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch=Path(tmp)
            with (batch/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,['case','controller','status','scans','commands','controller_errors'])
                w.writeheader()
                w.writerow(dict(case='02',controller='crowdnav',status='failed',scans=0,commands=0,controller_errors=0))
            rows=build_rows(batch)
            self.assertEqual(rows[0]['status'], 'failed')
            self.assertEqual(rows[0]['receive_to_command_host_ms_mean'], '')

    def test_report_stage_metric_from_raw_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch=Path(tmp)
            with (batch/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,['case','controller','status','scans','commands','controller_errors'])
                w.writeheader()
                w.writerow(dict(case='02',controller='orca',status='recorded',scans=1,commands=1,controller_errors=0))
            base=batch/'case_02_orca'
            base.mkdir()
            with (base/'events.csv').open('w',newline='') as f:
                fields=['event','observation_id','command_id','controller','ros_ns','monotonic_ns','capture_ros_ns','value','note']
                w=csv.DictWriter(f,fieldnames=fields)
                w.writeheader()
                for kind,at in [('scan_received',1000000),('tracking_ready',1100000),('decision_start',1150000),('decision_end',1250000),('cmd_publish',1300000)]:
                    w.writerow(dict(event=kind,observation_id='f1',command_id='cmd1',controller='orca',
                                    ros_ns=at,monotonic_ns=at,capture_ros_ns=0,value=0,note=''))
            rows=build_rows(batch)
            self.assertEqual(rows[0]['receive_to_command_host_ms_mean'],.3)
            self.assertEqual(rows[0]['controller_compute_host_ms_mean'],.1)
            self.assertEqual(rows[0]['motion_samples'],0)
            self.assertEqual(rows[0]['status'],'recorded')


if __name__ == '__main__':
    unittest.main()
