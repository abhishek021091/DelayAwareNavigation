"""Analyze only recorded evidence. No ROS, Gazebo, or policy imports."""
import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

STAGES = ('scan_received', 'tracking_ready', 'decision_start', 'decision_end',
          'cmd_publish', 'motion_onset', 'speed_reached')


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values)-1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(values):
    if not values:
        return {'count': 0, 'mean_ms': None, 'median_ms': None, 'p95_ms': None}
    return {'count': len(values), 'mean_ms': round(statistics.mean(values), 3),
            'median_ms': round(statistics.median(values), 3),
            'p95_ms': round(percentile(values, .95), 3)}


def load_events(csv_path):
    with open(csv_path, newline='', encoding='utf-8') as fp:
        rows = list(csv.DictReader(fp))
    for r in rows:
        for field in ('ros_ns', 'monotonic_ns', 'capture_ros_ns'):
            if r.get(field):
                r[field] = int(r[field])
    return rows


def _analyze_observations(rows):
    """Return auditable per-observation and per-metric summaries.

    Capture->decision/command uses ROS clock. Processing and post-command
    latency use monotonic host clock. Never mix columns in a subtraction.
    """
    obs = defaultdict(dict)
    commands = defaultdict(dict)
    invalid = []
    for r in rows:
        oid, kind = r.get('observation_id', ''), r.get('event', '')
        if not oid or kind not in STAGES:
            continue
        if kind in obs[oid]:
            # Repeated movement events or duplicate scan events are ambiguous.
            invalid.append({'observation_id': oid, 'reason': f'duplicate {kind}'})
            continue
        obs[oid][kind] = r
        cid = r.get('command_id') or ''
        if cid and kind in ('cmd_publish', 'motion_onset', 'speed_reached'):
            commands[cid][kind] = r

    measurements = defaultdict(list)
    traces = []
    for oid, stages in obs.items():
        errors = []
        metrics = {}
        def span(label, first, second, time_key):
            a = stages.get(first)
            b = stages.get(second)
            if a is None or b is None:
                return
            v0 = a.get(time_key)
            v1 = b.get(time_key)
            if v0 is None or v1 is None:
                return
            dt_ms = (v1 - v0) / 1e6
            if dt_ms < -0.001:
                errors.append(f'negative {label}: incompatible timestamps or event ordering')
            else:
                metrics[label] = round(dt_ms, 6)
                measurements[label].append(dt_ms)
        recv = stages.get('scan_received')
        dec = stages.get('decision_start')
        cmd = stages.get('cmd_publish')
        if recv and recv.get('capture_ros_ns') is not None:
            if dec and dec.get('ros_ns') is not None:
                v = (dec['ros_ns'] - recv['capture_ros_ns']) / 1e6
                if v >= 0:
                    metrics['observation_age_ros_ms'] = round(v, 6)
                    measurements['observation_age_ros_ms'].append(v)
                else:
                    errors.append('negative observation age (check clock configuration)')
            if cmd and cmd.get('ros_ns') is not None:
                v = (cmd['ros_ns'] - recv['capture_ros_ns']) / 1e6
                if v >= 0:
                    metrics['capture_to_command_ros_ms'] = round(v, 6)
                    measurements['capture_to_command_ros_ms'].append(v)
                else:
                    errors.append('negative capture-to-command')
        span('receive_to_tracking_host_ms', 'scan_received', 'tracking_ready', 'monotonic_ns')
        span('controller_compute_host_ms', 'decision_start', 'decision_end', 'monotonic_ns')
        span('receive_to_command_host_ms', 'scan_received', 'cmd_publish', 'monotonic_ns')
        span('command_to_motion_host_ms', 'cmd_publish', 'motion_onset', 'monotonic_ns')
        span('command_to_speed_host_ms', 'cmd_publish', 'speed_reached', 'monotonic_ns')
        traces.append({'observation_id': oid, 'command_id': (cmd or {}).get('command_id', ''),
                       'metrics': metrics, 'errors': errors,
                       'events': [{k: v.get(k) for k in ('event','ros_ns','monotonic_ns',
                                                     'capture_ros_ns','note')} for v in
                                  (stages[s] for s in STAGES if s in stages)]})
    return {'total_events': len(rows), 'observations': len(obs),
            'metrics': {k: summarize(v) for k, v in sorted(measurements.items())},
            'invalid_events': invalid, 'traces': traces}



MODE_PATTERN = re.compile(r'\bcontrol_mode=([a-z_]+)')
FIELD_PATTERN = r'\b{}=(-?[0-9]+(?:\.[0-9]+)?)'
SERVER_DURATION_EVENTS = {'gst_forward_ms', 'policy_forward_ms'}


def note_number(note, field):
    match = re.search(FIELD_PATTERN.format(re.escape(field)), note or '')
    return float(match.group(1)) if match else None


def control_mode(row):
    match = MODE_PATTERN.search(row.get('note') or '')
    if match:
        return match.group(1)
    # Earlier pure-policy runs did not mark the per-decision control mode.
    controller = row.get('controller') or ''
    return 'crowdnav_pretrained' if controller == 'crowdnav' else (controller or None)


def check_stop_evidence(rows):
    """Require linked odometry evidence; a published zero Twist alone is insufficient."""
    arrivals = [r for r in rows if r.get('event') == 'goal_arrival']
    confirms = [r for r in rows if r.get('event') == 'odom_stop_confirmed']
    timeouts = [r for r in rows if r.get('event') == 'odom_stop_timeout']
    commands = {r.get('command_id'):r for r in rows
                if r.get('event')=='cmd_publish' and r.get('command_id')}
    zeros = [r for r in commands.values() if
             abs(float(r.get('value') or 0.)) < 1e-6 and
             note_number(r.get('note'), 'angular') is not None and
             abs(note_number(r.get('note'), 'angular')) < 1e-6 and
             'goal_reached=True' in (r.get('note') or '')]
    result = {
        'status': 'no_goal_arrival',
        'goal_arrival_events': len(arrivals),
        'odom_stop_confirmations': len(confirms),
        'odom_stop_timeouts': len(timeouts),
        'goal_zero_commands': len(zeros),
        'command_to_odom_stop_host_ms': None,
        'last_odom_linear_mps': None,
        'last_odom_angular_radps': None,
        'odom_stable_samples': None,
        'odom_stable_ms': None,
        'note': 'A zero velocity command is not proof of an odometry-confirmed stop.',
    }
    if not arrivals and not confirms:
        return result
    if timeouts and not confirms:
        result['status'] = 'stop_timeout'
        result['note'] = 'Odometry did not meet the stop thresholds within the verification window.'
        return result
    if not confirms:
        result['status'] = 'stop_not_verifiable'
        result['note'] = 'Goal arrival and/or zero command logged; no post-command stable odometry evidence.'
        return result
    if len(confirms) != 1 or len(arrivals) != 1:
        result['status'] = 'invalid_stop_evidence'
        result['note'] = 'Expected exactly one matching goal arrival and one odometry stop confirmation.'
        return result
    arrival = arrivals[0]
    conf = confirms[0]
    cid = conf.get('command_id')
    cmd = commands.get(cid)
    lv = note_number(conf.get('note'), 'odom_linear')
    av = note_number(conf.get('note'), 'odom_angular')
    samples = note_number(conf.get('note'), 'odom_stable_samples')
    stable_ms = note_number(conf.get('note'), 'odom_stable_ms')
    stopped_distance=note_number(conf.get('note'),'goal_distance')
    goal_tolerance=note_number(conf.get('note'),'goal_tolerance')
    result.update({
        'last_odom_goal_distance_m': stopped_distance,
        'goal_tolerance_m': goal_tolerance,
        'last_odom_linear_mps': lv,
        'last_odom_angular_radps': av,
        'odom_stable_samples': int(samples) if samples is not None else None,
        'odom_stable_ms': stable_ms,
    })
    if (cmd is None or cid != arrival.get('command_id') or
        not any(z.get('command_id') == cid for z in zeros) or
        lv is None or av is None or samples is None or stable_ms is None or
        abs(lv) > 0.0150005 or abs(av) > 0.0400005 or
        stopped_distance is None or goal_tolerance is None or
        goal_tolerance <= 0 or stopped_distance > goal_tolerance + 1e-5 or
        samples < 3 or stable_ms < 299.5):
        result['status'] = 'invalid_stop_evidence'
        result['note'] = 'Missing command linkage or insufficient stable low-speed odometry samples.'
        return result
    t_cmd = cmd.get('monotonic_ns')
    t_conf = conf.get('monotonic_ns')
    if t_cmd is None or t_conf is None or t_conf < t_cmd:
        result['status'] = 'invalid_stop_evidence'
        result['note'] = 'Missing/inverted host monotonic timestamps for the stop confirmation.'
        return result
    result['status'] = 'confirmed_by_odometry'
    result['command_to_odom_stop_host_ms'] = round((t_conf-t_cmd)/1e6, 3)
    result['note'] = ('Confirmed using sustained low-speed /odom samples after zero Twist; '
                      'not independent actuator/motor sensor verification.')
    return result


def analyze(rows):
    """Return overall, controller-mode-segmented and odometry-stop evidence."""
    result = _analyze_observations(rows)
    modes = defaultdict(set)
    counts = defaultdict(int)
    warnings = []
    for r in rows:
        if r.get('event') in ('decision_start','decision_end','cmd_publish'):
            oid = r.get('observation_id')
            if oid:
                mode = control_mode(r)
                if mode:
                    modes[oid].add(mode)
            if r.get('event') == 'cmd_publish' and oid:
                counts[control_mode(r) or 'unlabeled'] += 1
    accepted = {}
    for oid, values in modes.items():
        if len(values) == 1:
            accepted[oid] = next(iter(values))
        else:
            warnings.append(f'{oid}: inconsistent control_mode tags: {sorted(values)}')
    by_mode = {}
    for mode in sorted(set(accepted.values())):
        subset = [r for r in rows if accepted.get(r.get('observation_id')) == mode]
        # Recompute only the marked observations, never pool pretrained and
        # local-goal-controller timing samples into a single controller claim.
        by_mode[mode] = _analyze_observations(subset)['metrics']
        for evt in sorted(SERVER_DURATION_EVENTS):
            durations = []
            for r in subset:
                if r.get('event') != evt:
                    continue
                try:
                    duration = float(r.get('value'))
                    if not math.isfinite(duration) or duration < 0:
                        raise ValueError('duration must be finite/nonnegative')
                    durations.append(duration)
                except (ValueError, TypeError):
                    warnings.append(f'{r.get("observation_id")}: invalid {evt} value')
            if durations:
                by_mode[mode][evt] = summarize(durations)
    result['metrics_by_mode'] = by_mode
    result['command_counts_by_mode'] = dict(sorted(counts.items()))
    result['mode_warnings'] = warnings
    result['stop_verification'] = check_stop_evidence(rows)
    return result

def main():
    p = argparse.ArgumentParser(description='Summarize the raw timestamp evidence')
    p.add_argument('events_csv')
    p.add_argument('--out', help='Optional analysis JSON path')
    p.add_argument('--summary-only', action='store_true',
                   help='Print summary, modes and stop evidence without annotated full trace')
    args = p.parse_args()
    result = analyze(load_events(args.events_csv))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"Events: {result['total_events']}   Observation frames: {result['observations']}")
    if len(result['command_counts_by_mode']) > 1:
        print('WARNING: overall controller_compute_host_ms combines modes; use the by-mode figures below.')
    print('Overall pipeline timing (not an attribution to one model when modes are mixed):')
    for name, value in result['metrics'].items():
        print(f"{name}: n={value['count']} mean={value['mean_ms']} ms "
              f"median={value['median_ms']} ms p95={value['p95_ms']} ms")
    if result['metrics_by_mode']:
        print('\nLatency by command-producing controller mode (never pooled):')
        for mode, metrics in result['metrics_by_mode'].items():
            print(f'  {mode}: commands={result["command_counts_by_mode"].get(mode, 0)}')
            for name, value in metrics.items():
                print(f'    {name}: n={value["count"]} mean={value["mean_ms"]} ms '
                      f'median={value["median_ms"]} ms p95={value["p95_ms"]} ms')
    print('\nOdometry stop verification:')
    print(json.dumps(result['stop_verification'], indent=2))
    if result['mode_warnings']:
        print(f'Control-mode warnings: {result["mode_warnings"][:5]}')
    if not args.summary_only:
        for trace in result['traces'][:1]:
            print('\nAnnotated example trace:')
            print(json.dumps(trace, indent=2))
    if result['invalid_events']:
        print(f"Warnings: {len(result['invalid_events'])} duplicate-event records")


if __name__ == '__main__':
    main()
