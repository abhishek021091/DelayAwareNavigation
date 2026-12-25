"""Pure Python observation and command types; no Gazebo/scenario imports."""
from dataclasses import dataclass
from typing import Tuple
import math

@dataclass(frozen=True)
class RobotState:
    x: float
    y: float
    yaw: float
    linear: float
    angular: float

@dataclass(frozen=True)
class Pedestrian:
    identifier: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.23

@dataclass(frozen=True)
class Observation:
    stamp_ns: int
    robot: RobotState
    people: Tuple[Pedestrian, ...]
    goal_x: float
    goal_y: float

@dataclass(frozen=True)
class Velocity:
    linear: float
    angular: float


def clamp(v, low, high):
    return max(low, min(high, v))


def angle_wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


@dataclass
class ScanTimestampFilter:
    """Classify one incoming scan by sensor identity and capture timestamp.

    Sensor stamp repeats are retransmissions of the same observation, not new
    recurrent-policy timesteps. A large backwards jump indicates a Gazebo
    simulation-clock reset. A small backwards jump is an out-of-order scan.
    No ROS imports, so both the gate and its reset semantics are unit-testable.
    """
    last_stamp_ns: int = None
    last_frame_id: str = ''
    reset_threshold_ns: int = 5_000_000_000

    def classify(self, stamp_ns, frame_id=''):
        stamp_ns = int(stamp_ns)
        frame_id = str(frame_id or '')
        if stamp_ns <= 0:
            raise ValueError('Scan capture timestamp must be positive')
        if self.last_stamp_ns is not None and frame_id == self.last_frame_id:
            if stamp_ns == self.last_stamp_ns:
                return 'duplicate'
            if stamp_ns < self.last_stamp_ns:
                if self.last_stamp_ns - stamp_ns < self.reset_threshold_ns:
                    return 'out_of_order'
                self.last_stamp_ns = stamp_ns
                return 'clock_reset'
        self.last_stamp_ns = stamp_ns
        self.last_frame_id = frame_id
        return 'accepted'


# Experimental per-received-scan scheduling. The official pretrained recurrent
# model uses a 0.25 s training step; set control_period_s=0.25 to restore it.
DEFAULT_CONTROL_PERIOD_S = 0.0


def control_tick_due(scan_stamp_ns, last_decision_stamp_ns, interval_seconds):
    """Gate recurrent-policy decisions by sensor/ROS time, not wall time.

    A zero interval runs the policy for every received LiDAR frame. Positive
    intervals throttle policy updates using ROS/sensor time. No artificial
    observation delay is inserted.
    """
    if interval_seconds < 0:
        raise ValueError('Control interval must be nonnegative')
    if interval_seconds == 0 or last_decision_stamp_ns is None:
        return True
    if scan_stamp_ns < last_decision_stamp_ns:
        # Simulation clock reset: do not freeze the controller forever.
        return True
    return scan_stamp_ns - last_decision_stamp_ns >= int(round(interval_seconds * 1e9))


def world_velocity_to_twist(vx, vy, yaw, max_linear=.28, max_angular=1.0):
    """Documented holonomic->differential conversion (not native policy output)."""
    speed = math.hypot(vx, vy)
    if speed < 1e-5:
        return Velocity(0., 0.)
    heading = math.atan2(vy, vx)
    error = angle_wrap(heading - yaw)
    # Avoid driving sideways at large heading errors.
    angular = clamp(2.0 * error, -max_angular, max_angular)
    linear = clamp(speed * max(0., math.cos(error)), 0., max_linear)
    if abs(error) > math.pi / 3:
        linear = 0.
    return Velocity(linear, angular)


@dataclass
class TerminalGoalController:
    """Simulation-only, opt-in terminal approach; NOT original CrowdNav++.

    Once entered, this controller remains active until the end of the run.
    It uses only robot odometry and the goal and does not avoid pedestrians.
    Caller must label its commands separately from pretrained policy actions.
    """
    activation_distance: float = 1.20
    goal_tolerance: float = 0.35
    max_linear: float = 0.28
    max_angular: float = 1.0
    active: bool = False
    arrived: bool = False

    def __post_init__(self):
        vals=(self.activation_distance,self.goal_tolerance,self.max_linear,self.max_angular)
        if not all(math.isfinite(x) and x > 0 for x in vals):
            raise ValueError('Terminal controller distances and limits must be finite and positive')
        if self.activation_distance <= self.goal_tolerance:
            raise ValueError('Activation distance must exceed goal tolerance')

    def step(self, observation):
        """Return (optional twist, just_activated, just_arrived).

        A None command means original CrowdNav++ retains control. An arrival
        latches zero velocity; it never reactivates the pretrained controller.
        """
        r=observation.robot
        dx=observation.goal_x-r.x
        dy=observation.goal_y-r.y
        distance=math.hypot(dx,dy)
        if not self.active and distance > self.activation_distance:
            return None,False,False
        switched=not self.active
        self.active=True
        arrived_now=not self.arrived and distance <= self.goal_tolerance
        self.arrived=self.arrived or arrived_now
        if self.arrived:
            return Velocity(0.,0.),switched,arrived_now
        # Turn toward the actual goal instead of the pretrained holonomic
        # velocity direction. Stop translation during large heading errors.
        heading_error=angle_wrap(math.atan2(dy,dx)-r.yaw)
        angular=clamp(2.0*heading_error,-self.max_angular,self.max_angular)
        if abs(heading_error)>0.70:
            linear=0.
        else:
            # Reduce speed near the target; a small floor avoids stalling just
            # outside the tolerance due to finite friction/simulation steps.
            remaining=distance-self.goal_tolerance
            linear=min(self.max_linear,max(0.06,0.65*remaining))
            linear*=max(0.0,math.cos(heading_error))
        return Velocity(linear,angular),switched,False


@dataclass
class OdometryStopVerifier:
    """Confirm a commanded stop from repeated low-velocity odometry samples.

    This is simulator/odometry evidence, not a hardware motor-state sensor.
    Timing uses a single host monotonic clock; no ROS/sim-clock mixing.
    """
    stable_seconds: float = 0.30
    timeout_seconds: float = 4.0
    linear_limit: float = 0.015
    angular_limit: float = 0.04
    min_samples: int = 3
    started_ns: int = None
    stable_since_ns: int = None
    stable_samples: int = 0
    finished: bool = False

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.stable_seconds, self.timeout_seconds,
                    self.linear_limit, self.angular_limit)):
            raise ValueError('Odometry stop-verification limits must be positive and finite')
        if self.timeout_seconds <= self.stable_seconds or self.min_samples < 2:
            raise ValueError('Stop timeout must exceed stable window; require multiple samples')

    def start(self, now_ns):
        if self.started_ns is None and not self.finished:
            self.started_ns = int(now_ns)

    def observe(self, now_ns, linear, angular, within_goal=True):
        """Return 'confirmed', 'timeout', or None after stop command publication.

        The robot must also remain inside the goal tolerance during this
        stable interval. A drift outside the goal resets the evidence window.
        """
        if self.started_ns is None or self.finished:
            return None
        now_ns = int(now_ns)
        if now_ns < self.started_ns:
            return None
        if (within_goal and abs(linear) <= self.linear_limit and
            abs(angular) <= self.angular_limit):
            if self.stable_since_ns is None:
                self.stable_since_ns = now_ns
                self.stable_samples = 0
            self.stable_samples += 1
            if (self.stable_samples >= self.min_samples and
                now_ns - self.stable_since_ns >= int(self.stable_seconds * 1e9)):
                self.finished = True
                return 'confirmed'
        else:
            self.stable_since_ns = None
            self.stable_samples = 0
        if now_ns - self.started_ns >= int(self.timeout_seconds * 1e9):
            self.finished = True
            return 'timeout'
        return None
