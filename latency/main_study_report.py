"""Offline report for main perception-to-action experiments.

Uses raw CSVs only, never replays controllers, and never mixes simulated ROS time
with host monotonic time.  Per-case means/p95s are descriptive (no independent
trial distribution is implied). Missing motion-response stages stay unavailable.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from latency.analyzer import analyze, load_events

METRICS = (
    'receive_to_tracking_host_ms',
    'controller_compute_host_ms',
    'receive_to_command_host_ms',
    'command_to_motion_host_ms',
    'command_to_speed_host_ms',
    'observation_age_ros_ms',
    'capture_to_command_ros_ms',
    'gst_forward_ms',
    'policy_forward_ms',
)
FIELDS = ('case', 'controller', 'status', 'mode', 'scans', 'commands',
          'raw_scan_callbacks', 'duplicate_scans', 'out_of_order_scans',
          'controller_errors', 'mode_warnings', 'invalid_events',
          'motion_samples', 'speed_samples') + tuple(
    part for key in METRICS for part in (key+'_n', key+'_mean', key+'_p95'))


def build_rows(batch):
    summary = batch / 'summary.csv'
    if not summary.is_file():
        raise FileNotFoundError(f'Missing batch summary: {summary}')
    with summary.open(newline='', encoding='utf-8') as f:
        trials = list(csv.DictReader(f))
    if not trials:
        raise ValueError('No trial records in summary.csv')
    output = []
    for trial in trials:
        case, controller = trial['case'], trial['controller']
        row = dict.fromkeys(FIELDS, '')
        row.update(case=case, controller=controller, status=trial['status'],
                   mode={'orca':'orca','crowdnav':'crowdnav_pretrained'}[controller],
                   scans=trial.get('scans',''), commands=trial.get('commands',''),
                   raw_scan_callbacks=trial.get('raw_scan_callbacks',''),
                   duplicate_scans=trial.get('duplicate_scans',''),
                   out_of_order_scans=trial.get('out_of_order_scans',''),
                   controller_errors=trial.get('controller_errors',''))
        events = batch / f'case_{case}_{controller}' / 'events.csv'
        if not events.is_file():
            output.append(row)
            continue
        result = analyze(load_events(events))
        row['mode_warnings'] = len(result['mode_warnings'])
        row['invalid_events'] = len(result['invalid_events'])
        # Main study excludes the hybrid terminal-goal controller. If it was
        # accidentally enabled, refuse to attribute its decisions to CrowdNav++.
        mode_keys = set(result['command_counts_by_mode'])
        if mode_keys and mode_keys != {row['mode']}:
            row['status'] = 'invalid_mode_mix'
            output.append(row)
            continue
        # The local tracker can update on every incoming scan. Other metrics
        # are conditional on command-producing observations.
        all_metrics = result['metrics']
        mode_metrics = result['metrics_by_mode'].get(row['mode'], {})
        for metric in METRICS:
            data = (all_metrics if metric=='receive_to_tracking_host_ms'
                    else mode_metrics).get(metric, {})
            row[metric+'_n'] = data.get('count',0)
            row[metric+'_mean'] = data.get('mean_ms', '') if data.get('mean_ms') is not None else ''
            row[metric+'_p95'] = data.get('p95_ms', '') if data.get('p95_ms') is not None else ''
        row['motion_samples'] = row['command_to_motion_host_ms_n']
        row['speed_samples'] = row['command_to_speed_host_ms_n']
        output.append(row)
    return output


def write_csv(rows, destination):
    with destination.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description='Generate main latency study metrics from saved evidence')
    p.add_argument('batch_dir', type=Path)
    args=p.parse_args()
    batch=args.batch_dir.resolve()
    rows=build_rows(batch)
    destination=batch/'main_perception_to_action.csv'
    write_csv(rows,destination)
    print('Cases analyzed:', len(rows), '\nReport:', destination)
    for r in rows:
        print(f"case {r['case']} / {r['controller']}: {r['status']} "
              f"unique_scans={r['scans']} duplicates={r['duplicate_scans']} "
              f"commands={r['commands']} "
              f"host receive-to-command mean={r['receive_to_command_host_ms_mean']} ms "
              f"p95={r['receive_to_command_host_ms_p95']} ms "
              f"motion_n={r['motion_samples']}")
    print('IMPORTANT: Host and ROS simulated clock durations are separate, ' 
          'and missing response samples are not zeros.')

if __name__ == '__main__':
    main()
