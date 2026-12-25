"""Gazebo-only short-case orchestration; no navigation/logger imports.

Requires a sourced ROS 2 Jazzy shell and Gazebo Harmonic. Each case starts a
fresh world for repeatability, but measured ROS/navigation code stays unchanged.
"""
import argparse
import csv
from collections import Counter
import hashlib
import tempfile
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gazebo'))
from world_builder import build_world,load_case


def require(program):
    import shutil
    if not shutil.which(program):
        raise RuntimeError(f'Missing executable {program}. Source ROS 2 Jazzy / install Gazebo Harmonic.')


def select_ros_python(override=None):
    """Choose Ubuntu's ROS ABI-compatible Python, never the caller's Conda Python."""
    import shutil
    if override:
        candidate = override
    elif os.environ.get('DAN_ROS_PYTHON'):
        candidate = os.environ['DAN_ROS_PYTHON']
    elif os.environ.get('ROS_DISTRO') == 'jazzy' and Path('/usr/bin/python3.12').is_file():
        candidate = '/usr/bin/python3.12'
    else:
        candidate = '/usr/bin/python3'
    resolved = shutil.which(candidate) if '/' not in candidate else candidate
    if not resolved or not Path(resolved).is_file():
        raise RuntimeError(f'Cannot find ROS Python interpreter: {candidate}')
    return resolved


def preflight_ros_python(python, controller):
    """Check dependencies before starting Gazebo or creating any result files."""
    required = ['rclpy', 'yaml', 'std_msgs', 'geometry_msgs', 'sensor_msgs', 'nav_msgs']
    if controller == 'orca':
        required.append('rvo2')
    script = ("import sys, importlib\n"
              "failed=[]\n"
              f"for name in {required!r}:\n"
              "    try:\n"
              "        importlib.import_module(name)\n"
              "    except Exception as ex:\n"
              "        failed.append(f'{name}: {ex}')\n"
              "print(sys.version.split()[0], 'dependencies OK' if not failed else '; '.join(failed))\n"
              "sys.exit(bool(failed))\n")
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env['PYTHONNOUSERSITE'] = '1'
    result = subprocess.run([python, '-c', script], text=True, capture_output=True, env=env)
    if result.returncode:
        message = (result.stdout + result.stderr).strip()
        raise RuntimeError(
            f'ROS Python preflight failed for {python}: {message}\n'
            'Run: sudo apt install python3-yaml python3-numpy\n'
            'Verify: /usr/bin/python3.12 -c "import rclpy, yaml, rvo2"\n'
            'RVO2 must be installed for the system Python 3.12, not only in Conda.'
        )
    print(f'ROS Python: {python} ({result.stdout.strip()})', flush=True)
    return env


def count_event_stages(path):
    """Inspect evidence via its CSV protocol, without importing the logger."""
    if not Path(path).is_file():
        return Counter()
    with open(path, newline='', encoding='utf-8') as fp:
        return Counter(row['event'] for row in csv.DictReader(fp))


def stop_process(proc, label, timeout=5):
    """Stop one process group before stopping upstream providers."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        code = proc.wait()
    if code not in (0, -signal.SIGINT, -signal.SIGTERM):
        print(f'WARNING: {label} exited with code {code}', flush=True)
    return code


def main():
    p=argparse.ArgumentParser(description='Run one short Gazebo latency test')
    p.add_argument('--case',default='01')
    p.add_argument('--controller',choices=['orca','crowdnav'],default='orca')
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--out',default=str(ROOT/'results'))
    p.add_argument('--gui',action='store_true')
    p.add_argument('--allow-duplicate-scans',action='store_true',
                   help='Legacy debugging only: advance controller on repeated sensor timestamps')
    p.add_argument('--crowdnav-control-period-s',type=float,default=0.0,
                   help='CrowdNav++ policy scheduling: 0 = every received scan (default); 0.25 = 4 Hz reference cadence')
    p.add_argument('--terminal-controller',action='store_true',
                   help='Opt-in terminal goal diagnostic for CrowdNav++ Case 01 only; NOT native pretrained policy')
    p.add_argument('--terminal-start-distance',type=float,default=1.2)
    p.add_argument('--terminal-goal-tolerance',type=float,default=0.35)
    p.add_argument('--ros-python',default=None,help='Python executable compatible with ROS 2 Jazzy (default: /usr/bin/python3.12)')
    args=p.parse_args()
    if args.seconds<=1:raise ValueError('seconds must exceed 1')
    import math
    if not math.isfinite(args.crowdnav_control_period_s) or args.crowdnav_control_period_s < 0:
        p.error('--crowdnav-control-period-s must be finite and nonnegative')
    if args.terminal_controller:
        if args.controller != 'crowdnav' or args.case != '01':
            p.error('--terminal-controller is a simulation diagnostic restricted to CrowdNav++ Case 01')
        if not (0 < args.terminal_goal_tolerance < args.terminal_start_distance):
            p.error('terminal distances must satisfy 0 < tolerance < activation distance')
    require('gz');require('ros2')
    ros_python = select_ros_python(args.ros_python)
    ros_env = preflight_ros_python(ros_python, args.controller)
    case=load_case(args.case)
    out=Path(args.out)/f'case_{case["id"]}_{args.controller}'
    if (out/'events.csv').exists():
        raise FileExistsError(f'Existing timing evidence at {out}; use a different --out to preserve it')
    out.mkdir(parents=True,exist_ok=True)
    tmp_world=tempfile.TemporaryDirectory(prefix='dan-gazebo-world-')
    world=Path(tmp_world.name)/'world.sdf'
    world.write_text(build_world(case))
    metadata={'case_id':case['id'],'case_name':case['name'],
              'controller':args.controller,'goal':case['goal'],
              'people_initial_conditions':case['people'],
              'delay_injection':False,'simulator':'Gazebo Harmonic',
              'robot_model':'small diff-drive proxy (not official TurtleBot4)',
              'duration_requested_s':args.seconds,
              'deduplicate_scan_stamps': not args.allow_duplicate_scans,
              'scan_frame_semantics': ('unique_capture_stamp' if not args.allow_duplicate_scans
                                       else 'every_ros_callback_legacy'),
              'control_period_s':(args.crowdnav_control_period_s if args.controller == 'crowdnav' else 0.0),
              'policy_cadence':('every_received_scan' if args.controller == 'orca' or
                                args.crowdnav_control_period_s == 0 else
                                f'period_{args.crowdnav_control_period_s:g}_sim_s'),
              'control_variant':('crowdnav_terminal_goal_diagnostic' if args.terminal_controller
                                 else 'crowdnav_every_scan_experimental' if args.controller == 'crowdnav' and
                                      args.crowdnav_control_period_s == 0
                                 else 'crowdnav_periodic_recurrent' if args.controller == 'crowdnav'
                                 else 'orca_every_scan'),
              'terminal_controller_enabled':args.terminal_controller,
              'terminal_start_distance_m':(args.terminal_start_distance if args.terminal_controller else None),
              'terminal_goal_tolerance_m':(args.terminal_goal_tolerance if args.terminal_controller else None),
              'world_sdf_sha256':hashlib.sha256(world.read_bytes()).hexdigest(),
              'status':'unverified_until_logs_checked'}
    cmds=[
      ['gz','sim','-r','-v','2']+([] if args.gui else ['-s'])+[str(world)],
      ['ros2','launch','ros_gz_bridge','ros_gz_bridge.launch.py',
       'bridge_name:=latency_bridge',f'config_file:={ROOT/"gazebo/bridge.yaml"}'],
      [ros_python,str(ROOT/'latency/recorder.py'),'--out',str(out),
       '--metadata',json.dumps(metadata)],
      [ros_python,str(ROOT/'ros2/navigation_node.py'),
       '--ros-args','-p','use_sim_time:=true',
       '-p',f'controller:={args.controller}',
       '-p',f'goal_x:={case["goal"][0]}',
       '-p',f'goal_y:={case["goal"][1]}',
       '-p',f'control_period_s:={args.crowdnav_control_period_s if args.controller == "crowdnav" else 0.0}',
       '-p',f'deduplicate_scan_stamps:={str(not args.allow_duplicate_scans).lower()}',
       '-p',f'terminal_controller_enabled:={str(args.terminal_controller).lower()}',
       '-p',f'terminal_start_distance:={args.terminal_start_distance}',
       '-p',f'terminal_goal_tolerance:={args.terminal_goal_tolerance}'],
    ]
    processes=[]
    process_names=['Gazebo', 'ROS bridge', 'latency recorder', 'navigator']
    try:
        for i, cmd in enumerate(cmds):
            print(f'Launching {i+1}/{len(cmds)}: {cmd[0]}',flush=True)
            # Process groups allow cleanup of child processes spawned by ros2 launch.
            proc=subprocess.Popen(cmd,cwd=ROOT,start_new_session=True,
                                  stdout=None,stderr=None,
                                  env=ros_env if i in (2,3) else None)
            processes.append(proc)
            time.sleep(1.5 if i==0 else .5)
            if proc.poll() is not None:
                raise RuntimeError(f'Process exited early: {cmd}')
        time.sleep(2)
        for i, person in enumerate(case['people'],1):
            vx,vy=person['vx'],person['vy']
            # VelocityControl uses model-frame linear command; model yaw = 0.
            message=f'linear: {{x: {vx}, y: {vy}, z: 0}}'
            subprocess.run(['gz','topic','-t',f'/model/ped_{i}/cmd_vel',
                            '-m','gz.msgs.Twist','-p',message],check=True,timeout=5)
        print(f'Running case {case["id"]}: {case["name"]} for {args.seconds:g} seconds',flush=True)
        time.sleep(args.seconds)
    finally:
        # Stop the navigator while /cmd_vel transport is still alive so it can
        # publish a final zero Twist. Flush recorder before stopping the bridge.
        for idx in reversed(range(len(processes))):
            stop_process(processes[idx], process_names[idx])
        tmp_world.cleanup()
        evidence=out/'events.csv'
        counts=count_event_stages(evidence)
        print('Stopped processes. Raw events:', evidence if evidence.exists() else 'NONE', flush=True)
        print('Recorded stages:', dict(sorted(counts.items())), flush=True)
    if not counts['scan_received']:
        raise RuntimeError(
            'Case completed but no LiDAR scan events were recorded. '
            'Check Gazebo gpu_lidar/OGRE2 rendering, /scan, /odom, and bridge topic flow. '
            'The run is NOT valid timing evidence.'
        )
    if not counts['cmd_publish']:
        raise RuntimeError(
            'LiDAR events were recorded but no velocity commands were measured. '
            'Inspect controller_error events, odometry, and policy startup.'
        )
    raw_callbacks=(counts['scan_received']+counts['scan_duplicate']+
                   counts['scan_out_of_order'])
    print(f'Case {case["id"]} completed with {raw_callbacks} raw callbacks, '
          f'{counts["scan_received"]} unique scans, '
          f'{counts["scan_duplicate"]} duplicates, '
          f'{counts["cmd_publish"]} commands; review analyzer metrics before citing results.',
          flush=True)


if __name__=='__main__':
    main()
