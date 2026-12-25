"""A recorder receiving protocol JSON on /latency/events; knows no scenario or policy code."""

import argparse
import csv
import json
import platform
import signal
from pathlib import Path
from datetime import datetime, timezone

from events import Event

COLUMNS = list(Event.__dataclass_fields__)


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--metadata", default="{}", help="JSON metadata")
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.metadata)
    meta.update(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "schema_version": 1,
            "time_definitions": {
                "ros_ns": "ROS clock domain; sim time in Gazebo",
                "capture_ros_ns": "timestamp in LaserScan.header",
                "monotonic_ns": "host monotonic clock at event recording; not comparable to ROS clock",
            },
        }
    )
    (output / "run.json").write_text(json.dumps(meta, indent=2))
    fp = (output / "events.csv").open("w", newline="", buffering=1)
    writer = csv.DictWriter(fp, fieldnames=COLUMNS)
    writer.writeheader()

    # Own SIGINT/SIGTERM so pending file writes are flushed before shutdown.
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    class Recorder(Node):
        def __init__(self):
            super().__init__("latency_recorder")
            self.seen = 0
            self.create_subscription(String, "/latency/events", self.on_event, 1000)

        def on_event(self, message):
            try:
                record = Event.from_json(message.data)
                writer.writerow(record.__dict__)
                self.seen += 1
            except (ValueError, TypeError, json.JSONDecodeError) as ex:
                self.get_logger().error(f"Rejected invalid event: {ex}")

    node = None
    try:
        node = Recorder()
        while rclpy.ok() and not stop_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        seen = node.seen if node is not None else 0
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        fp.flush()
        fp.close()
        print(f"Logged {seen} events to {output}", flush=True)


if __name__ == "__main__":
    main()
