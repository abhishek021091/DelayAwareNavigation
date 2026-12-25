#!/usr/bin/env python3
"""Minimal latency instrumentation for ROS 2 Jazzy / Gazebo / TurtleBot4.

One Python file; each run produces only events.csv and run.json.

Record:   python3 latency.py record --run-dir results/latency/run_001 --clock ros_sim
Analyze:  python3 latency.py analyze --run-dir results/latency/run_001

Import LatencyProbe (and optional StationaryMotionDetector) in your existing
controller / tracking nodes. ROS 2 is needed only for recording and emitting;
analysis uses Python's standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import statistics
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

TOPIC = "/latency/events"
STAGES = (
    "scan_capture",
    "scan_receive",
    "tracking_ready",
    "decision_start",
    "decision_end",
    "cmd_publish",
    "motion_onset",
)
STATUS = ("trial_valid", "trial_excluded")
EVENTS = set(STAGES + STATUS)
FIELDS = (
    "trial_id",
    "obs_id",
    "scenario",
    "controller",
    "mode",
    "event",
    "clock",
    "ros_ns",
    "mono_ns",
    "host",
    "source",
    "note",
)


def stamp_ns(stamp):
    """Read builtin_interfaces/Time or a message header's stamp."""
    if hasattr(stamp, "header"):
        stamp = stamp.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class LatencyProbe:
    """Place one instance in each instrumented node; propagate obs_id unchanged."""

    def __init__(
        self,
        node,
        *,
        trial_id,
        scenario,
        controller,
        mode="navigation",
        clock="ros_sim",
    ):
        if clock not in ("ros_sim", "ros_system"):
            raise ValueError("clock must be ros_sim or ros_system")
        if mode not in ("navigation", "isolated_response"):
            raise ValueError("mode must be navigation or isolated_response")
        from std_msgs.msg import String

        self._message_type = String
        self.node = node
        self.publisher = node.create_publisher(String, TOPIC, 1000)
        self.trial_id = str(trial_id)
        self.scenario = str(scenario)
        self.controller = str(controller)
        self.mode = mode
        self.clock = clock
        self.host = socket.gethostname()

    def set_trial(self, trial_id, scenario=None, controller=None, mode=None):
        self.trial_id = str(trial_id)
        if scenario is not None:
            self.scenario = str(scenario)
        if controller is not None:
            self.controller = str(controller)
        if mode is not None:
            if mode not in ("navigation", "isolated_response"):
                raise ValueError("invalid mode")
            self.mode = mode

    def event(
        self, name, obs_id, *, ros_ns=None, mono_ns=None, source="callback", note=""
    ):
        if name not in EVENTS:
            raise ValueError("unknown event: " + name)
        # Sample monotonic immediately on entry. This is host/boot-local.
        captured_mono = time.monotonic_ns()
        captured_ros = int(self.node.get_clock().now().nanoseconds)
        row = dict(
            trial_id=self.trial_id,
            obs_id=str(obs_id),
            scenario=self.scenario,
            controller=self.controller,
            mode=self.mode,
            event=name,
            clock=self.clock,
            ros_ns=int(captured_ros if ros_ns is None else ros_ns),
            mono_ns=(captured_mono if mono_ns is None else mono_ns),
            host=self.host,
            source=source,
            note=note,
        )
        msg = self._message_type()
        msg.data = json.dumps(row, separators=(",", ":"))
        self.publisher.publish(msg)

    def scan(self, scan_msg):
        """Call FIRST in LiDAR callback. Returns stable ID for downstream work.

        ROS scan capture time comes from header, NOT from callback entry.
        There is no measured monotonic capture timestamp for a sim scan.
        """
        receive_mono = time.monotonic_ns()
        receive_ros = int(self.node.get_clock().now().nanoseconds)
        capture_ros = stamp_ns(scan_msg)
        if capture_ros <= 0:
            raise ValueError("scan header has missing/zero capture timestamp")
        frame = str(getattr(scan_msg.header, "frame_id", "scan"))
        obs_id = f"{capture_ros}:{frame}"
        self.event(
            "scan_capture",
            obs_id,
            ros_ns=capture_ros,
            mono_ns="",
            source="scan.header.stamp",
        )
        self.event(
            "scan_receive",
            obs_id,
            ros_ns=receive_ros,
            mono_ns=receive_mono,
            source="scan.callback_entry",
        )
        return obs_id

    def finish_trial(self, valid, reason=""):
        """Mark a trial exactly once, after outcome/trace verification."""
        if not valid and not reason:
            raise ValueError("Excluded trials require an exclusion reason")
        self.event(
            "trial_valid" if valid else "trial_excluded",
            "__trial__",
            source="trial_end",
            note=reason,
        )


class StationaryMotionDetector:
    """Optional odometry-based response detector for isolated, from-rest trials.

    Observe odometry before arming to establish rest. Detects a sustained
    velocity crossing, NOT the exact instant of physical motion. The onset
    estimate is stamped with the FIRST qualifying odometry sample.
    """

    def __init__(
        self,
        probe,
        *,
        speed_threshold=0.03,
        rest_threshold=0.01,
        consecutive=3,
        rest_samples=5,
    ):
        if probe.mode != "isolated_response":
            raise ValueError("Motion detector is for isolated_response mode only")
        self.probe = probe
        self.speed_threshold = float(speed_threshold)  # m/s
        self.rest_threshold = float(rest_threshold)  # m/s
        self.consecutive = int(consecutive)
        self.rest = deque(maxlen=int(rest_samples))
        self.armed = None
        self.first = None
        self.count = 0

    def observe(self, odom):
        """Call in /odom callback both before and after issuing a test command."""
        speed = float(odom.twist.twist.linear.x)
        sample_ros = stamp_ns(odom)
        recv_mono = time.monotonic_ns()
        if self.armed is None:
            self.rest.append(abs(speed))
            return
        obs_id, command_ros = self.armed
        if sample_ros <= command_ros:  # stale queued odometry cannot be a response
            return
        if abs(speed) >= self.speed_threshold:
            if self.count == 0:
                self.first = (sample_ros, recv_mono)
            self.count += 1
            if self.count >= self.consecutive:
                ros_ns, mono_ns = self.first
                self.probe.event(
                    "motion_onset",
                    obs_id,
                    ros_ns=ros_ns,
                    mono_ns=mono_ns,
                    source="odom.first_above_threshold",
                    note=(
                        f"linear_threshold={self.speed_threshold}m/s;"
                        f"consecutive={self.consecutive};"
                        "onset_is_odometry_detected"
                    ),
                )
                self.armed = None  # one response per trial
                self.first = None
                self.count = 0
        else:
            self.count = 0
            self.first = None

    def arm(self, obs_id):
        """Call immediately AFTER publishing one identifiable command from rest."""
        if len(self.rest) < self.rest.maxlen or max(self.rest) >= self.rest_threshold:
            raise RuntimeError("Robot not verified stationary; cannot arm trial")
        self.armed = (str(obs_id), int(self.probe.node.get_clock().now().nanoseconds))
        self.rest.clear()  # Require fresh stationary samples before another trial.
        self.first = None
        self.count = 0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def record(args):
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
    except ImportError as exc:
        raise SystemExit("Source ROS 2 Jazzy and install rclpy + std_msgs") from exc

    folder = Path(args.run_dir)
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit("Run directory is not empty; use a new run ID")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(args.meta)
    if not isinstance(metadata, dict):
        raise SystemExit("--meta must be a JSON object")
    run = dict(
        run_id=folder.name,
        started_utc=utc_now(),
        clock=args.clock,
        topic=TOPIC,
        ros_distro=os.getenv("ROS_DISTRO", "unknown"),
        operating_system=platform.platform(),
        host=socket.gethostname(),
        python_version=platform.python_version(),
        experiment=metadata,
    )
    json_path = folder / "run.json"
    csv_path = folder / "events.csv"
    json_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    rclpy.init()
    counts = Counter()
    try:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            f.flush()

            class Recorder(Node):
                def __init__(self):
                    super().__init__("latency_event_recorder")
                    self.sub = self.create_subscription(
                        String, TOPIC, self.callback, 1000
                    )

                def callback(self, msg):
                    try:
                        obj = json.loads(msg.data)
                        if obj.get("event") not in EVENTS:
                            raise ValueError("unknown event")
                        if obj.get("clock") != args.clock:
                            raise ValueError("mixed clock domains")
                        if not all(
                            obj.get(k)
                            for k in (
                                "trial_id",
                                "obs_id",
                                "scenario",
                                "controller",
                                "mode",
                                "host",
                            )
                        ):
                            raise ValueError("missing identifiers")
                        if int(obj.get("ros_ns", 0)) <= 0:
                            raise ValueError("missing/zero ROS timestamp")
                        writer.writerow({k: obj.get(k, "") for k in FIELDS})
                        f.flush()
                        counts[obj["event"]] += 1
                    except (ValueError, TypeError, KeyError) as exc:
                        counts["invalid_event"] += 1
                        self.get_logger().warning(f"Event rejected: {exc}")

            node = Recorder()
            print(f"Recording {TOPIC} to {csv_path} (Ctrl+C stops)", flush=True)
            try:
                rclpy.spin(node)
            except KeyboardInterrupt:
                pass
            finally:
                node.destroy_node()
    finally:
        rclpy.shutdown()
        run["finished_utc"] = utc_now()
        run["event_counts"] = dict(counts)
        json_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {sum(counts.values()) - counts['invalid_event']} valid events")


def stats(nums):
    nums = sorted(nums)
    if not nums:
        return "n=0"
    idx = 0.95 * (len(nums) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(nums) - 1)
    p95 = nums[lo] + (nums[hi] - nums[lo]) * (idx - lo)
    return (
        f"n={len(nums)} mean={statistics.mean(nums):.2f} "
        f"median={statistics.median(nums):.2f} p95={p95:.2f} ms"
    )


def analyze(args):
    folder = Path(args.run_dir)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    with (folder / "events.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("No events found")

    traces = defaultdict(dict)
    status = {}
    problems = Counter()
    for row in rows:
        trial = row["trial_id"]
        ev = row["event"]
        if ev in STATUS:
            if trial in status:
                problems["duplicate_trial_status"] += 1
                status[trial] = ("ambiguous", "duplicate status markers")
            else:
                status[trial] = (ev, row["note"])
            continue
        key = (trial, row["obs_id"])
        if ev in traces[key]:
            problems["duplicate_observation_stage"] += 1
            traces[key][ev] = None  # ambiguous; reject entire observation later
        else:
            traces[key][ev] = row

    group_metrics = defaultdict(lambda: defaultdict(list))
    accepted = []
    for (trial, obs), stages in traces.items():
        if status.get(trial, (None,))[0] != "trial_valid":
            problems["unvalidated_observation"] += 1
            continue
        if any(v is None for v in stages.values()):
            problems["ambiguous_observation"] += 1
            continue
        values = list(stages.values())
        if (
            len(
                {
                    (r["scenario"], r["controller"], r["mode"], r["clock"])
                    for r in values
                }
            )
            != 1
        ):
            problems["inconsistent_metadata"] += 1
            continue
        first = values[0]
        if first["clock"] != run["clock"]:
            problems["clock_mismatch"] += 1
            continue
        group = (first["scenario"], first["controller"], first["mode"])

        def interval(end, start, basis="ros_ns"):
            a, b = stages.get(start), stages.get(end)
            if (
                not a
                or not b
                or a.get(basis, "") in ("", None)
                or b.get(basis, "") in ("", None)
            ):
                return None
            if basis == "mono_ns" and a["host"] != b["host"]:
                return None  # monotonic clocks cannot cross machines
            delta = (int(b[basis]) - int(a[basis])) / 1e6
            if delta < 0:
                problems["negative_interval"] += 1
                return None
            return delta

        results = {
            "observation_age_ros_ms": interval("decision_start", "scan_capture"),
            "capture_to_command_ros_ms": interval("cmd_publish", "scan_capture"),
            "scan_receive_to_command_wall_ms": interval(
                "cmd_publish", "scan_receive", "mono_ns"
            ),
            "policy_compute_wall_ms": interval(
                "decision_end", "decision_start", "mono_ns"
            ),
            "policy_compute_ros_ms": interval("decision_end", "decision_start"),
        }
        if first["mode"] == "isolated_response":
            results.update(
                {
                    "capture_to_motion_ros_ms": interval(
                        "motion_onset", "scan_capture"
                    ),
                    "cmd_to_odom_detection_ros_ms": interval(
                        "motion_onset", "cmd_publish"
                    ),
                    "cmd_to_odom_detection_wall_ms": interval(
                        "motion_onset", "cmd_publish", "mono_ns"
                    ),
                }
            )
        for metric, value in results.items():
            if value is not None:
                group_metrics[group][metric].append(value)
        accepted.append(((trial, obs), stages))

    observed_trials = {r["trial_id"] for r in rows}
    valids = {t for t, v in status.items() if v[0] == "trial_valid"}
    exclusions = {
        t: reason for t, (state, reason) in status.items() if state == "trial_excluded"
    }
    print(f"RUN: {run['run_id']} | CLOCK: {run['clock']}")
    print(
        f"EVENTS: {len(rows)} | TRIALS: {len(observed_trials)} | "
        f"VALID: {len(valids)} | EXCLUDED: {len(exclusions)} | "
        f"UNMARKED/AMBIGUOUS: {len(observed_trials - valids - set(exclusions))}"
    )
    print(f"ANALYZABLE OBSERVATIONS: {len(accepted)}")
    for trial, reason in sorted(exclusions.items()):
        print(f"EXCLUDED {trial}: {reason}")
    for k, n in problems.items():
        print(f"WARNING: {k}: {n}")
    for group, metrics in sorted(group_metrics.items()):
        print("\nSCENARIO / CONTROLLER / MODE:", " / ".join(group))
        for name in sorted(metrics):
            print(f"  {name}: {stats(metrics[name])}")
    chosen = (
        next((x for x in accepted if args.trace_id in x[0]), None)
        if args.trace_id
        else None
    )
    if not chosen and accepted:
        chosen = max(accepted, key=lambda x: len(x[1]))
    if chosen:
        (trial, obs), stages = chosen
        capture = stages.get("scan_capture")
        capture_ns = int(capture["ros_ns"]) if capture else None
        print(f"\nANNOTATED TRACE | trial={trial} | observation={obs}")
        for name in STAGES:
            row = stages.get(name)
            if row:
                elapsed = (
                    (int(row["ros_ns"]) - capture_ns) / 1e6
                    if capture_ns is not None
                    else None
                )
                suffix = (
                    f" (capture +{elapsed:.2f} ROS ms)" if elapsed is not None else ""
                )
                print(f"  {name:17s} {row['ros_ns']} ns{suffix} [{row['source']}]")
    print("\nInterpretation:")
    print(
        "- *_ros_ms uses the ROS clock: simulation time in ros_sim; system time in ros_system."
    )
    print(
        "- *_wall_ms uses monotonic event timestamps from the SAME host, not LiDAR capture."
    )
    print(
        "- Motion onset means first sustained odometry threshold crossing, not exact motor actuation."
    )
    print(
        "- Only trials explicitly marked valid are included; each observation contributes one sample."
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cmd = parser.add_subparsers(dest="command", required=True)
    p = cmd.add_parser("record", help="ROS 2 recorder")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--clock", choices=("ros_sim", "ros_system"), required=True)
    p.add_argument(
        "--meta", default="{}", help='JSON metadata, e.g. \'{"cpu":"...","rtf":1.0}\''
    )
    p = cmd.add_parser("analyze", help="offline analysis; no ROS packages required")
    p.add_argument("--run-dir", required=True)
    p.add_argument(
        "--trace-id", default="", help="trial ID or observation ID for trace"
    )
    args = parser.parse_args()
    if args.command == "record":
        record(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
