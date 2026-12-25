"""Transport-neutral latency event contract (only standard-library dependencies)."""
from dataclasses import dataclass, asdict
import json
import time
from typing import Optional

EVENTS = frozenset({
    'scan_received', 'tracking_ready', 'decision_start', 'decision_end',
    'cmd_publish', 'motion_onset', 'speed_reached', 'scan_stale', 'controller_error',
    'controller_switch', 'goal_arrival', 'odom_stop_confirmed',
    'odom_stop_timeout', 'gst_forward_ms', 'policy_forward_ms',
    'scan_duplicate', 'scan_out_of_order', 'scan_clock_reset',
})

@dataclass
class Event:
    event: str
    observation_id: str
    command_id: str = ''
    ros_ns: Optional[int] = None
    monotonic_ns: Optional[int] = None
    capture_ros_ns: Optional[int] = None
    controller: str = ''
    value: float = 0.0
    note: str = ''

    def __post_init__(self):
        if self.event not in EVENTS:
            raise ValueError(f'Unsupported event: {self.event}')

    def json(self):
        return json.dumps(asdict(self), separators=(',', ':'))

    @classmethod
    def from_json(cls, message):
        data = json.loads(message)
        return cls(**{key: data[key] for key in cls.__dataclass_fields__ if key in data})


def clock_event(event, observation_id, *, ros_ns=None, capture_ros_ns=None, **kwargs):
    return Event(event, observation_id, ros_ns=ros_ns,
                 capture_ros_ns=capture_ros_ns,
                 monotonic_ns=time.monotonic_ns(), **kwargs)
