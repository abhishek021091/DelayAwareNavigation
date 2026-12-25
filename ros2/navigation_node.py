"""Environment-agnostic ROS 2 node: only /scan /odom /cmd_vel and /latency/events."""
import json
import math
import signal
import time
import traceback

from interface import (Observation, RobotState, Velocity, TerminalGoalController,
                       OdometryStopVerifier, ScanTimestampFilter, control_tick_due, DEFAULT_CONTROL_PERIOD_S)
from perception import PedestrianTracker
from orca_policy import ORCAPolicy
from crowdnav_adapter import CrowdNavPolicy


def stamp_ns(stamp):
    return int(stamp.sec)*1_000_000_000+int(stamp.nanosec)


def yaw_of(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y),
                      1-2*(q.y*q.y+q.z*q.z))


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import Twist
    from std_msgs.msg import String

    class Navigator(Node):
        def __init__(self):
            super().__init__('delay_aware_navigator')
            self.declare_parameter('controller','orca')
            self.declare_parameter('goal_x',4.0)
            self.declare_parameter('goal_y',0.0)
            self.declare_parameter('max_linear',.28)
            self.declare_parameter('max_angular',1.0)
            self.declare_parameter('crowdnav_endpoint','127.0.0.1:57910')
            self.declare_parameter('scan_timeout',.7)
            self.declare_parameter('laser_offset_x',0.)
            self.declare_parameter('laser_offset_y',0.)
            self.declare_parameter('deduplicate_scan_stamps', True)
            policy=self.get_parameter('controller').value.lower()
            vmax=float(self.get_parameter('max_linear').value)
            wmax=float(self.get_parameter('max_angular').value)
            if policy=='orca':
                self.policy=ORCAPolicy(vmax,wmax)
            elif policy=='crowdnav':
                self.policy=CrowdNavPolicy(str(self.get_parameter('crowdnav_endpoint').value),vmax,wmax)
            else:
                raise ValueError(f'Unsupported controller: {policy}')
            # Experimental high-rate variant: run CrowdNav++ on EVERY received
            # LiDAR scan (same scheduling trigger as ORCA), instead of its
            # originally trained 0.25 s recurrent/GST update interval.
            # NOTE: this changes policy temporal dynamics and may affect
            # navigation quality; use control_period_s:=0.25 for 4 Hz mode.
            self.declare_parameter('control_period_s', DEFAULT_CONTROL_PERIOD_S)
            # Explicit experimental variant: disabled by default and intended
            # only for the no-pedestrian Case 01 diagnostic in Gazebo.
            self.declare_parameter('terminal_controller_enabled',False)
            self.declare_parameter('terminal_start_distance',1.2)
            self.declare_parameter('terminal_goal_tolerance',0.35)
            enabled=bool(self.get_parameter('terminal_controller_enabled').value)
            if enabled and policy != 'crowdnav':
                raise ValueError('Terminal diagnostic is only supported for CrowdNav++')
            self.terminal_controller=(TerminalGoalController(
                activation_distance=float(self.get_parameter('terminal_start_distance').value),
                goal_tolerance=float(self.get_parameter('terminal_goal_tolerance').value),
                max_linear=vmax,max_angular=wmax) if enabled else None)
            if enabled:
                self.get_logger().warning(
                    'EXPERIMENTAL terminal-goal diagnostic ENABLED: not the original '
                    'CrowdNav++ policy and no pedestrian collision avoidance in this phase')
            self.control_period_s=float(self.get_parameter('control_period_s').value)
            if not math.isfinite(self.control_period_s) or self.control_period_s < 0:
                raise ValueError('control_period_s must be finite and nonnegative')
            if policy == 'crowdnav' and self.control_period_s == 0:
                self.get_logger().warning(
                    'EXPERIMENTAL CrowdNav++ every-scan policy scheduling ENABLED; '
                    'pretrained GST/RNN state was trained at 0.25 s steps. '
                    'This is NOT a validated 4 Hz reference-policy evaluation.')
            self.deduplicate_scan_stamps = bool(self.get_parameter('deduplicate_scan_stamps').value)
            self.scan_stamp_filter = ScanTimestampFilter()
            if self.deduplicate_scan_stamps:
                self.get_logger().info(
                    'Scan timestamp deduplication ENABLED: one inference per UNIQUE sensor stamp; '
                    'duplicate ROS callbacks are logged but not processed')
            else:
                self.get_logger().warning(
                    'Scan timestamp deduplication DISABLED: legacy diagnostics; '
                    'repeated sensor stamps advance policy state')
            self.last_policy_stamp_ns=None
            self.get_logger().info(
                f'{policy} decision cadence: '
                + ('every LiDAR frame' if self.control_period_s == 0 else f'{self.control_period_s:.3f} simulation seconds')
            )
            self.policy_name=policy
            self.tracker=PedestrianTracker()
            self.latest_odom=None
            self.counter=0
            self.last_scan_monotonic=None
            self.pending_motion=None
            self.motion_count=0
            self.speed_count=0
            self.stop_verifier=OdometryStopVerifier() if enabled else None
            self.stop_context=None
            self.cmd_pub=self.create_publisher(Twist, '/cmd_vel', 10)
            self.event_pub=self.create_publisher(String,'/latency/events',100)
            self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
            self.create_subscription(LaserScan,'/scan',self.on_scan,qos_profile_sensor_data)
            self.create_timer(.1,self.watchdog)

        def event(self, name, obs_id, cmd_id='', capture=None, value=0.,note=''):
            # Both timestamps are sampled at the event site. ROS clock may be
            # simulation clock; host monotonic samples are NOT capture timestamps.
            sample={'event':name,'observation_id':obs_id,'command_id':cmd_id,
                    'ros_ns':self.get_clock().now().nanoseconds,
                    'monotonic_ns':time.monotonic_ns(),
                    'capture_ros_ns':capture,'controller':self.policy_name,
                    'value':float(value),'note':str(note)}
            msg=String()
            msg.data=json.dumps(sample,separators=(',',':'))
            self.event_pub.publish(msg)

        def on_odom(self,msg):
            p=msg.pose.pose.position
            self.latest_odom=RobotState(float(p.x),float(p.y),yaw_of(msg.pose.pose.orientation),
                                         float(msg.twist.twist.linear.x),float(msg.twist.twist.angular.z))
            now=time.monotonic_ns()
            v=abs(self.latest_odom.linear)
            w=abs(self.latest_odom.angular)
            trial=self.pending_motion
            if trial is not None:
                if now-trial['start_ns']>3_000_000_000:
                    self.pending_motion=None
                else:
                    if v>.025 or w>.08:
                        self.motion_count+=1
                    else:
                        self.motion_count=0
                    if not trial['onset'] and self.motion_count>=2:
                        self.event('motion_onset',trial['obs'],trial['cmd'],trial['capture'],
                                   v,'odom threshold crossed twice; event timestamp at second observation')
                        trial['onset']=True
                    v_ok=abs(v-trial['v'])<.04
                    w_ok=abs(w-trial['w'])<.10
                    self.speed_count=self.speed_count+1 if (v_ok and w_ok) else 0
                    if self.speed_count>=2:
                        self.event('speed_reached',trial['obs'],trial['cmd'],trial['capture'],
                                   v,'linear ±0.04 m/s and angular ±0.10 rad/s for two odom samples')
                        self.pending_motion=None

            # A zero Twist is not proof of stopping. Observe odometry AFTER
            # the first arrival-associated zero command for a stable interval.
            if self.stop_verifier is not None and self.stop_context is not None:
                ctx=self.stop_context
                goal_dist=math.hypot(ctx['goal_x']-self.latest_odom.x,
                                     ctx['goal_y']-self.latest_odom.y)
                in_goal=goal_dist <= self.terminal_controller.goal_tolerance
                verdict=self.stop_verifier.observe(now, v, w, within_goal=in_goal)
                if verdict is not None:
                    stable_ms=(0.0 if self.stop_verifier.stable_since_ns is None
                               else (now-self.stop_verifier.stable_since_ns)/1e6)
                    elapsed_ms=(now-self.stop_verifier.started_ns)/1e6
                    goal_distance=goal_dist
                    note=(f'odom_linear={self.latest_odom.linear:.6f} '
                          f'odom_angular={self.latest_odom.angular:.6f} '
                          f'odom_stable_samples={self.stop_verifier.stable_samples} '
                          f'odom_stable_ms={stable_ms:.3f} '
                          f'elapsed_ms={elapsed_ms:.3f} '
                          f'robot_x={self.latest_odom.x:.6f} '
                          f'robot_y={self.latest_odom.y:.6f} '
                          f'goal_distance={goal_distance:.6f} '
                          f'goal_tolerance={self.terminal_controller.goal_tolerance:.6f} '
                          f'odom_header_ros_ns={stamp_ns(msg.header.stamp)}; '
                          'odometry-based check, not a motor/encoder measurement')
                    kind=('odom_stop_confirmed' if verdict=='confirmed'
                          else 'odom_stop_timeout')
                    self.event(kind,ctx['obs'],ctx['cmd'],ctx['capture'],
                               value=v,note=note)
                    self.stop_context=None

        def on_scan(self,msg):
            if self.latest_odom is None:
                return
            self.counter+=1
            obs_id=f'frame-{self.counter:08d}'
            capture=stamp_ns(msg.header.stamp)
            if capture<=0:
                self.get_logger().warning('Invalid scan header timestamp; skipping frame')
                return
            if self.deduplicate_scan_stamps:
                verdict=self.scan_stamp_filter.classify(capture, msg.header.frame_id)
                if verdict in ('duplicate', 'out_of_order'):
                    kind = ('scan_duplicate' if verdict == 'duplicate'
                            else 'scan_out_of_order')
                    self.event(kind,obs_id,capture=capture,
                               note=f'sensor_frame={msg.header.frame_id}; '
                                    'raw callback rejected before tracking or inference')
                    return
                if verdict == 'clock_reset':
                    self.last_policy_stamp_ns = None
                    self.tracker = PedestrianTracker()
                    self.event('scan_clock_reset',obs_id,capture=capture,
                               note='Gazebo sensor timestamp reset; tracker and cadence reset')
            # A duplicate does not count as fresh sensor input for the watchdog.
            self.last_scan_monotonic=time.monotonic()
            self.event('scan_received',obs_id,capture=capture,
                       note='unique sensor observation; header stamp is ROS sensor timestamp')
            try:
                r=self.latest_odom
                laser_x=float(self.get_parameter('laser_offset_x').value)
                laser_y=float(self.get_parameter('laser_offset_y').value)
                origin_x=r.x+math.cos(r.yaw)*laser_x-math.sin(r.yaw)*laser_y
                origin_y=r.y+math.sin(r.yaw)*laser_x+math.cos(r.yaw)*laser_y
                people=self.tracker.update(capture,origin_x,origin_y,r.yaw,
                     msg.ranges,msg.angle_min,msg.angle_increment,msg.range_min,msg.range_max)
                self.event('tracking_ready',obs_id,capture=capture,value=len(people),
                           note='LiDAR cluster-centre tracker; no ground truth')
                goal_x=float(self.get_parameter('goal_x').value)
                goal_y=float(self.get_parameter('goal_y').value)
                obs=Observation(capture,r,people,goal_x,goal_y)
                # Log/track each unique LiDAR acquisition; with zero control
                # period infer once per unique scan, never once per duplicate
                # transport callback. Positive period selects slower cadence.
                if not control_tick_due(capture,self.last_policy_stamp_ns,self.control_period_s):
                    return
                self.last_policy_stamp_ns=capture
                # Include terminal computation in the measured decision window.
                # Decide the mode from odometry and latched state BEFORE step().
                mode='crowdnav_pretrained' if self.policy_name=='crowdnav' else 'orca'
                terminal_action=None
                switched=False
                arrived_now=False
                distance=math.hypot(goal_x-r.x,goal_y-r.y)
                if (self.terminal_controller is not None and
                    (self.terminal_controller.active or
                     distance<=self.terminal_controller.activation_distance)):
                    mode='terminal_goal'
                self.event('decision_start',obs_id,capture=capture,
                           note=f'control_mode={mode}')
                if self.terminal_controller is not None:
                    terminal_action,switched,arrived_now=self.terminal_controller.step(obs)
                action=terminal_action if terminal_action is not None else self.policy.act(obs)
                self.event('decision_end',obs_id,capture=capture,
                           note=f'control_mode={mode}')
                if switched:
                    self.event('controller_switch',obs_id,capture=capture,
                               value=distance,
                               note='from=crowdnav_pretrained to=terminal_goal; '
                                    'simulation diagnostic, not native CrowdNav++')
                if mode=='crowdnav_pretrained':
                    for name in ('gst_forward_ms','policy_forward_ms'):
                        timing=getattr(self.policy,'last_timings',{}).get(name)
                        if timing is not None:
                            self.event(name,obs_id,capture=capture,value=timing,
                                       note='CPU service-side forward duration in ms; '
                                            'excludes IPC, network and serialization')
                cmd_id=f'cmd-{self.counter:08d}'
                cmd=Twist()
                cmd.linear.x=action.linear
                cmd.angular.z=action.angular
                # Motion onset from rest is attributable only when no trial is pending.
                if (self.pending_motion is None and
                    abs(r.linear)<.01 and abs(r.angular)<.03 and
                    (action.linear>.06 or abs(action.angular)>.12)):
                    self.pending_motion={'obs':obs_id,'cmd':cmd_id,'capture':capture,
                                         'v':abs(action.linear),'w':abs(action.angular),
                                         'start_ns':time.monotonic_ns(),'onset':False}
                    self.motion_count=0
                    self.speed_count=0
                self.cmd_pub.publish(cmd)
                # A terminal-controller command must never inherit stale raw
                # pretrained diagnostics or be interpreted as a policy action.
                if mode == 'terminal_goal':
                    distance=math.hypot(goal_x-r.x,goal_y-r.y)
                    diagnostics=(f'goal_distance={distance:.6f} '
                                 f'goal_reached={self.terminal_controller.arrived} '
                                 'command_source=terminal_goal_controller')
                else:
                    diagnostics=getattr(self.policy, 'last_diagnostic', '')
                cmd_note=(f'control_mode={mode} angular={action.angular:.5f} rad/s; '
                          f'robot_x={r.x:.6f} robot_y={r.y:.6f} '
                          f'robot_yaw={r.yaw:.6f} '
                          f'goal_x={goal_x:.6f} goal_y={goal_y:.6f}')
                if diagnostics:
                    cmd_note += '; ' + diagnostics
                self.event('cmd_publish',obs_id,cmd_id,capture=capture,
                           value=action.linear,note=cmd_note)
                if arrived_now:
                    # Cancel pre-arrival response matching. The stop trial
                    # belongs to this specific arrival zero command.
                    self.pending_motion=None
                    self.event('goal_arrival',obs_id,cmd_id,capture=capture,
                               value=distance,
                               note='terminal goal region entered; zero velocity published')
                    if self.stop_verifier is not None:
                        self.stop_verifier.start(time.monotonic_ns())
                        self.stop_context={'obs':obs_id,'cmd':cmd_id,
                                           'capture':capture,'goal_x':goal_x,
                                           'goal_y':goal_y}
            except Exception as exc:
                self.event('controller_error',obs_id,capture=capture,note=str(exc))
                self.get_logger().error('Navigation failure: '+traceback.format_exc())
                self.cmd_pub.publish(Twist())

        def watchdog(self):
            if (self.last_scan_monotonic is not None and
                time.monotonic()-self.last_scan_monotonic>
                float(self.get_parameter('scan_timeout').value)):
                self.cmd_pub.publish(Twist())
                self.event('scan_stale','watchdog',note='zero Twist on stale scan')
                self.last_scan_monotonic=None

    # Handle SIGINT ourselves: rclpy's default handler invalidates the
    # context before we can publish the final zero-velocity command.
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    node = None
    try:
        node = Navigator()
        while rclpy.ok() and not stop_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                # The robot should stop BEFORE the ROS context is destroyed.
                # This is a best-effort stop, not a physical e-stop.
                try:
                    node.cmd_pub.publish(Twist())
                    time.sleep(0.15)  # allow DDS to dispatch the outgoing sample
                except Exception as exc:
                    node.get_logger().warning(f'Stop publish failed: {exc}')
            node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':
    main()
