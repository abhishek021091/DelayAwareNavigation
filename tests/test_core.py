"""Standard-library tests run without ROS, Gazebo, rvo2, or pretrained weights."""

import csv
import json
import math
import sys
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2"))
from gazebo.world_builder import load_case, build_world
from latency.events import Event
from latency.analyzer import analyze, load_events
from perception import cluster_centres, PedestrianTracker
from interface import world_velocity_to_twist
from scenarios.runner import select_ros_python, count_event_stages


class SchemaTests(unittest.TestCase):
    def test_json_event(self):
        e = Event(
            "scan_received", "frame-1", ros_ns=123, monotonic_ns=456, capture_ros_ns=110
        )
        self.assertEqual(Event.from_json(e.json()), e)

    def test_aggregate_latency(self):
        rows = [
            {
                "event": "scan_received",
                "observation_id": "f",
                "command_id": "",
                "ros_ns": 105_000_000,
                "capture_ros_ns": 100_000_000,
                "monotonic_ns": 1_000_000_000,
            },
            {
                "event": "tracking_ready",
                "observation_id": "f",
                "command_id": "",
                "ros_ns": 111_000_000,
                "monotonic_ns": 1_006_000_000,
            },
            {
                "event": "decision_start",
                "observation_id": "f",
                "command_id": "",
                "ros_ns": 112_000_000,
                "monotonic_ns": 1_007_000_000,
            },
            {
                "event": "decision_end",
                "observation_id": "f",
                "command_id": "",
                "ros_ns": 114_000_000,
                "monotonic_ns": 1_009_000_000,
            },
            {
                "event": "cmd_publish",
                "observation_id": "f",
                "command_id": "cmd-1",
                "ros_ns": 116_000_000,
                "monotonic_ns": 1_011_000_000,
            },
            {
                "event": "motion_onset",
                "observation_id": "f",
                "command_id": "cmd-1",
                "ros_ns": 155_000_000,
                "monotonic_ns": 1_050_000_000,
            },
        ]
        got = analyze(rows)["metrics"]
        self.assertEqual(got["observation_age_ros_ms"]["mean_ms"], 12.0)
        self.assertEqual(got["capture_to_command_ros_ms"]["mean_ms"], 16.0)
        self.assertEqual(got["receive_to_tracking_host_ms"]["mean_ms"], 6.0)
        self.assertEqual(got["controller_compute_host_ms"]["mean_ms"], 2.0)
        self.assertEqual(got["command_to_motion_host_ms"]["mean_ms"], 39.0)

    def test_negative_clock_interval_rejected(self):
        rows = [
            {
                "event": "scan_received",
                "observation_id": "f",
                "capture_ros_ns": 200,
                "ros_ns": 210,
            },
            {"event": "decision_start", "observation_id": "f", "ros_ns": 190},
        ]
        r = analyze(rows)
        self.assertNotIn("observation_age_ros_ms", r["metrics"])
        self.assertTrue(r["traces"][0]["errors"])

    def test_ten_scenarios_sdf(self):
        for n in range(1, 11):
            c = load_case(n)
            world = ET.fromstring(build_world(c))
            self.assertEqual(world.tag, "sdf")
            self.assertIsNotNone(world.find('.//sensor[@name="lidar"]'))
            self.assertEqual(len(world.findall('.//model[@name="robot"]')), 1)
            self.assertEqual(
                len(
                    world.findall(
                        './/plugin[@name="gz::sim::systems::VelocityControl"]'
                    )
                ),
                len(c["people"]),
            )

    def test_clustering(self):
        v = [float("inf")] * 20
        v[8:13] = [2.0] * 5
        centers = cluster_centres(v, -0.4, 0.04, min_points=3)
        self.assertEqual(len(centers), 1)
        self.assertAlmostEqual(centers[0][0], 2.0, places=1)

    def test_tracker_id(self):
        tracker = PedestrianTracker()
        scan = [float("inf")] * 40
        scan[15:20] = [2.0] * 5
        a = tracker.update(1_000_000_000, 0, 0, 0, scan, -0.8, 0.04, 0.1, 8.0)
        b = tracker.update(1_100_000_000, 0, 0, 0, scan, -0.8, 0.04, 0.1, 8.0)
        self.assertEqual(a[0].identifier, b[0].identifier)

    def test_ros_python_override(self):
        # User-selected ROS interpreter is not replaced with the conda sys.executable.
        self.assertEqual(select_ros_python(sys.executable), sys.executable)

    def test_csv_event_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.csv"
            path.write_text(
                "event,observation_id\nscan_received,f1\ncmd_publish,f1\nscan_received,f2\n"
            )
            counts = count_event_stages(path)
            self.assertEqual(counts["scan_received"], 2)
            self.assertEqual(counts["cmd_publish"], 1)
            self.assertEqual(
                count_event_stages(Path(folder) / "missing.csv")["scan_received"], 0
            )

    def test_nonholonomic_limits(self):
        action = world_velocity_to_twist(0, 1, 0, 0.28, 1.0)
        self.assertEqual(action.linear, 0.0)
        self.assertLessEqual(abs(action.angular), 1.0)


if __name__ == "__main__":
    unittest.main()
