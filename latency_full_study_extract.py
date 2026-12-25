#!/usr/bin/env python3
"""Extract all available measured timing results from the 18-run main study.

Run from DelayAwareNavigation repo root:
  python ~/Downloads/latency_full_study_extract.py results/main_study_combined

Works only on previously recorded events; never invokes ROS/Gazebo/controllers.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS = [
    ('receive_to_tracking_host_ms', 'ROS scan reception -> tracking ready', 'host'),
    ('controller_compute_host_ms', 'Decision start -> decision end (includes IPC)', 'host'),
    ('receive_to_command_host_ms', 'ROS scan reception -> command publication', 'host'),
    ('command_to_motion_host_ms', 'Command -> odometry-detected motion', 'host'),
    ('command_to_speed_host_ms', 'Command -> odometry-detected requested speed', 'host'),
    ('gst_forward_ms', 'GST predictor forward call', 'host'),
    ('policy_forward_ms', 'CrowdNav++ policy forward call', 'host'),
    ('observation_age_ros_ms', 'Sensor stamp -> decision start', 'ROS sim'),
    ('capture_to_command_ros_ms', 'Sensor stamp -> command publication', 'ROS sim'),
    ('capture_to_motion_detection_ros_ms', 'Sensor stamp -> motion-detection event (exploratory)', 'ROS sim'),
]


def describe(values):
    if not values:
        return {'n': 0, 'mean_ms': '', 'median_ms': '', 'p95_ms': ''}
    values = sorted(values)
    pos = (len(values) - 1) * 0.95
    lower = int(pos)
    upper = min(lower + 1, len(values)-1)
    p95 = values[lower] + (values[upper] - values[lower]) * (pos - lower)
    return {'n': len(values), 'mean_ms': round(statistics.mean(values), 3),
            'median_ms': round(statistics.median(values), 3), 'p95_ms': round(p95, 3)}


def fmt(stats):
    return ('— (n=0)' if not stats['n'] else
            f"{stats['mean_ms']:.3f} (n={stats['n']}; median={stats['median_ms']:.3f}; p95={stats['p95_ms']:.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_dir', type=Path)
    a = parser.parse_args()
    batch = a.batch_dir.resolve()
    # Import the exact analyzer used by the project, not a second interpretation.
    sys.path.insert(0, str(Path.cwd()))
    from latency.analyzer import analyze, load_events

    summary = batch / 'summary.csv'
    if not summary.is_file():
        parser.error(f'Missing {summary}')
    with summary.open(newline='', encoding='utf-8') as f:
        runs = list(csv.DictReader(f))
    expected = {(f'{c:02d}', policy) for c in range(2, 11)
                for policy in ('orca', 'crowdnav')}
    actual = {(r['case'].zfill(2), r['controller']) for r in runs}
    if len(runs) != 18 or actual != expected:
        parser.error(f'Expected exactly 18 unique case/controller runs; got {len(runs)}, unique={len(actual)}')

    raw = defaultdict(list)
    case_rows = []
    totals = defaultdict(lambda: {'commands': 0, 'scans': 0,
                                  'mode_warnings': 0, 'invalid_events': 0})
    problems = []
    for run in sorted(runs, key=lambda r: (r['controller'], r['case'])):
        case, ctrl = run['case'].zfill(2), run['controller']
        if run['status'] != 'recorded':
            problems.append(f'{case}/{ctrl}: status={run["status"]}')
            continue
        path = batch / f'case_{case}_{ctrl}' / 'events.csv'
        if not path.is_file():
            problems.append(f'{case}/{ctrl}: missing events.csv')
            continue
        events = load_events(path)
        result = analyze(events)
        expected_mode = 'orca' if ctrl == 'orca' else 'crowdnav_pretrained'
        modes = set(result.get('command_counts_by_mode', {}))
        if modes != {expected_mode}:
            problems.append(f'{case}/{ctrl}: unexpected control modes {sorted(modes)}')
            continue
        per = defaultdict(list)
        for trace in result['traces']:
            for key, value in trace['metrics'].items():
                if key in {m[0] for m in METRICS} and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                    per[key].append(value)
        for e in events:
            kind = e['event']
            if kind in ('gst_forward_ms', 'policy_forward_ms'):
                try:
                    value = float(e['value'])
                    if math.isfinite(value) and value >= 0:
                        per[kind].append(value)
                except (KeyError, ValueError, TypeError):
                    problems.append(f'{case}/{ctrl}: invalid {kind} duration')
            # This additional metric is calculated from same-observation ROS stamps
            # for sparse motion onset detections; NOT the isolated T0->T12 protocol.
            if kind == 'motion_onset':
                try:
                    capture, event_stamp = int(e['capture_ros_ns']), int(e['ros_ns'])
                    if event_stamp >= capture > 0:
                        per['capture_to_motion_detection_ros_ms'].append((event_stamp - capture) / 1e6)
                except (TypeError, ValueError, KeyError):
                    problems.append(f'{case}/{ctrl}: incomplete motion ROS timestamps')
        counts = result['command_counts_by_mode']
        totals[ctrl]['commands'] += sum(counts.values())
        totals[ctrl]['scans'] += sum(x['event'] == 'scan_received' for x in events)
        totals[ctrl]['mode_warnings'] += len(result['mode_warnings'])
        totals[ctrl]['invalid_events'] += len(result['invalid_events'])
        for metric, _, domain in METRICS:
            vals = per[metric]
            raw[(ctrl, metric)].extend(vals)
            case_rows.append({'case': case, 'controller': ctrl, 'metric': metric, 'clock_domain': domain,
                             **describe(vals)})

    summary_rows = []
    for ctrl in ('orca', 'crowdnav'):
        for metric, name, domain in METRICS:
            summary_rows.append({'controller': ctrl, 'metric': metric,
                                 'description': name, 'clock_domain': domain,
                                 **describe(raw[(ctrl, metric)])})
    if problems:
        print('DATA ISSUES (review before reporting):')
        for problem in problems: print('  -', problem)
        print()

    out_cases = batch / 'all_latency_per_case.csv'
    out_summary = batch / 'all_latency_summary.csv'
    for path, rows in ((out_cases, case_rows), (out_summary, summary_rows)):
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    lines = []
    lines.append('# New study: complete available latency breakdown (Cases 02-10)')
    lines.append('')
    lines.append('Values: mean in ms; (sample count; median; p95). Values pooled across raw **events**, not independent trials.')
    lines.append('')
    lines.append('| Measurement | Clock | ORCA | CrowdNav++ |')
    lines.append('|---|---|---:|---:|')
    for metric, name, domain in METRICS:
        lines.append(f'| {name} | {domain} | {fmt(describe(raw[("orca", metric)]))} | '
                     f'{fmt(describe(raw[("crowdnav", metric)]))} |')
    lines.append('')
    lines.append('**Scope:** direct host monotonic durations and ROS simulation durations MUST NOT be added.')
    lines.append('The sparse capture->motion detection figure is exploratory and NOT comparable with')
    lines.append('the earlier isolated detection-conditioned 20-trial T0->T12 response protocol.')
    lines.append('No physical actuator timing, LiDAR ray-flight time, or original TurtleBot 4 hardware timing is measured.')
    lines.append('')
    for ctrl in ('orca', 'crowdnav'):
        t=totals[ctrl]
        lines.append(f'- {ctrl}: scans={t["scans"]}, commands={t["commands"]}, '
                     f'mode_warnings={t["mode_warnings"]}, invalid_events={t["invalid_events"]}')
    lines.append('')
    lines.append('## Per-case stage measurements')
    lines.append('')
    lines.append('See `all_latency_per_case.csv` for **each stage per scenario**, with n/mean/median/p95 and clock domains.')
    if problems:
        lines.append('')
        lines.append('## Data issues')
        lines.extend('- '+p for p in problems)
    md = '\n'.join(lines) + '\n'
    report = batch / 'all_latency_report.md'
    report.write_text(md, encoding='utf-8')
    print(md)
    print('Saved:', out_summary)
    print('Saved:', out_cases)
    print('Saved:', report)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
