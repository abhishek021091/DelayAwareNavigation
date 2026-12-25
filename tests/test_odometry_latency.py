"""Regression tests for post-command odometry stop evidence and mode-separated timing."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ros2'))
from interface import OdometryStopVerifier
from latency.events import Event
from latency.analyzer import analyze


class StopVerifierTests(unittest.TestCase):
    def test_require_stable_odometry_after_zero_command(self):
        v = OdometryStopVerifier()
        self.assertIsNone(v.observe(0, 0., 0.))
        v.start(1_000_000_000)
        self.assertIsNone(v.observe(1_100_000_000, .01, .02))
        self.assertIsNone(v.observe(1_200_000_000, .01, .02))
        self.assertEqual(v.observe(1_410_000_000, .01, .02), 'confirmed')
        self.assertIsNone(v.observe(1_600_000_000, .01, .02))
        self.assertEqual(v.stable_samples, 3)

    def test_drift_outside_goal_resets_stability(self):
        v=OdometryStopVerifier()
        v.start(0)
        v.observe(100_000_000, 0., 0., within_goal=True)
        v.observe(200_000_000, 0., 0., within_goal=False)
        self.assertIsNone(v.observe(300_000_000, 0., 0., within_goal=True))
        self.assertIsNone(v.observe(450_000_000, 0., 0., within_goal=True))
        self.assertEqual(v.observe(650_000_000, 0., 0., within_goal=True), 'confirmed')

    def test_movement_resets_stability_window(self):
        v = OdometryStopVerifier()
        v.start(0)
        v.observe(100_000_000, 0., 0.)
        v.observe(200_000_000, .08, .01)  # still moving
        self.assertIsNone(v.observe(300_000_000, .005, .01))
        self.assertIsNone(v.observe(450_000_000, .005, .01))
        self.assertEqual(v.observe(650_000_000, .005, .01), 'confirmed')

    def test_timeout_and_never_bypass_speed_threshold(self):
        v = OdometryStopVerifier()
        v.start(0)
        self.assertIsNone(v.observe(1_000_000_000, .08, .05))
        self.assertEqual(v.observe(4_010_000_000, .08, .05), 'timeout')
        self.assertIsNone(v.observe(4_200_000_000, 0., 0.))

    def test_parameter_validation_and_event_schema(self):
        with self.assertRaises(ValueError):
            OdometryStopVerifier(stable_seconds=4., timeout_seconds=3.)
        with self.assertRaises(ValueError):
            OdometryStopVerifier(angular_limit=-1.)
        for name in ('odom_stop_confirmed','odom_stop_timeout','gst_forward_ms','policy_forward_ms'):
            ev=Event(name, 'frame1', value=.3)
            self.assertEqual(Event.from_json(ev.json()).event, name)


def row(event, oid, time_ns, *, mode=None, cmd='', value=0., note='', controller='crowdnav', ros_ns=None, capture_ros_ns=None):
    if mode:
        note = f'control_mode={mode} ' + note
    return {'event':event,'observation_id':oid,'command_id':cmd,
            'monotonic_ns':time_ns,'ros_ns':ros_ns,
            'capture_ros_ns':capture_ros_ns,
            'value':value,'note':note,'controller':controller}


class SegmentedAnalyzerTests(unittest.TestCase):
    def sample_rows(self, with_confirmation=True):
        rows=[]
        for idx, mode in enumerate(('crowdnav_pretrained','terminal_goal')):
            oid=f'frame-{idx+1}'
            base_ns=(idx+1)*1_000_000_000
            command=f'cmd-{idx+1}'
            compute_ns = 80_000_000 if idx == 0 else 2_000_000
            rows.extend([
                row('scan_received',oid,base_ns,ros_ns=100_000_000+idx*1_000_000_000,
                    capture_ros_ns=99_000_000+idx*1_000_000_000),
                row('tracking_ready',oid,base_ns+100_000,ros_ns=101_000_000+idx*1_000_000_000),
                row('decision_start',oid,base_ns+200_000,mode=mode,
                    ros_ns=102_000_000+idx*1_000_000_000),
                row('decision_end',oid,base_ns+200_000+compute_ns,mode=mode,
                    ros_ns=103_000_000+idx*1_000_000_000),
                row('cmd_publish',oid,base_ns+300_000+compute_ns,
                    mode=mode,cmd=command,value=.0 if idx else .2,
                    note=('angular=0.00000 goal_reached=True' if idx else 'angular=0.5 goal_reached=False'),
                    ros_ns=104_000_000+idx*1_000_000_000),
            ])
            if idx == 0:
                rows.extend([
                    row('gst_forward_ms',oid,base_ns+400_000,value=4.5),
                    row('policy_forward_ms',oid,base_ns+450_000,value=9.5),
                ])
        oid='frame-2'
        rows.append(row('goal_arrival',oid,2_082_000_000,cmd='cmd-2',value=.34))
        if with_confirmation:
            rows.append(row('odom_stop_confirmed',oid,2_500_000_000,cmd='cmd-2',value=.002,
                note=('odom_linear=0.002 odom_angular=0.010 odom_stable_samples=5 '
                      'odom_stable_ms=320.000 elapsed_ms=420.000 goal_distance=0.342 goal_tolerance=0.35')))
        return rows

    def test_separate_pretrained_and_terminal_decision_times(self):
        result=analyze(self.sample_rows())
        self.assertEqual(result['command_counts_by_mode'],{'crowdnav_pretrained':1,'terminal_goal':1})
        self.assertEqual(result['metrics_by_mode']['crowdnav_pretrained']['controller_compute_host_ms']['mean_ms'],80.)
        self.assertEqual(result['metrics_by_mode']['terminal_goal']['controller_compute_host_ms']['mean_ms'],2.)
        self.assertEqual(result['metrics_by_mode']['crowdnav_pretrained']['gst_forward_ms']['mean_ms'],4.5)
        self.assertEqual(result['metrics_by_mode']['crowdnav_pretrained']['policy_forward_ms']['mean_ms'],9.5)
        self.assertNotIn('policy_forward_ms',result['metrics_by_mode']['terminal_goal'])
        self.assertEqual(result['stop_verification']['status'],'confirmed_by_odometry')
        self.assertEqual(result['stop_verification']['command_to_odom_stop_host_ms'],497.7)

    def test_zero_command_is_not_verified_stop(self):
        result=analyze(self.sample_rows(False))
        self.assertEqual(result['stop_verification']['status'],'stop_not_verifiable')
        self.assertIsNone(result['stop_verification']['command_to_odom_stop_host_ms'])
        self.assertEqual(result['stop_verification']['goal_zero_commands'],1)

    def test_invalid_linkage_or_speeds_are_rejected(self):
        rows=self.sample_rows()
        for r in rows:
            if r['event']=='odom_stop_confirmed':
                r['command_id']='cmd-wrong'
        self.assertEqual(analyze(rows)['stop_verification']['status'],'invalid_stop_evidence')
        rows=self.sample_rows()
        for r in rows:
            if r['event']=='odom_stop_confirmed':
                r['note']=r['note'].replace('odom_angular=0.010','odom_angular=0.100')
        self.assertEqual(analyze(rows)['stop_verification']['status'],'invalid_stop_evidence')

    def test_original_log_with_arrival_only_is_not_verified(self):
        rows=[row('goal_arrival','frame-1',1000,value=.34),
              row('cmd_publish','frame-1',1500,cmd='cmd-1',value=0.,
                  note='control_mode=terminal_goal angular=0.0 goal_reached=True')]
        self.assertEqual(analyze(rows)['stop_verification']['status'],'stop_not_verifiable')

    def test_inconsistent_mode_tags_flagged(self):
        rows=self.sample_rows(False)
        for r in rows:
            if r['event']=='decision_end' and r['observation_id']=='frame-1':
                r['note']='control_mode=terminal_goal'
        result=analyze(rows)
        self.assertTrue(result['mode_warnings'])
        self.assertNotIn('crowdnav_pretrained',result['metrics_by_mode'])


if __name__=='__main__':
    unittest.main()
