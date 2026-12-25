"""Run the ten Gazebo scenarios against ORCA and pretrained CrowdNav++.

Orchestration only. Does not import Gazebo, ROS nodes, or the logging recorder.
The official CrowdNav++ inference service is restarted for each case so its
recurrent state and GST trajectory buffers cannot leak between scenarios.
"""

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scenarios" / "runner.py"
SCENARIOS = tuple(f"{i:02d}" for i in range(1, 11))
CONTROLLERS = ("orca", "crowdnav")
REPORT_FIELDS = (
    "case",
    "controller",
    "status",
    "scans",
    "decisions",
    "commands",
    "controller_errors",
    "tracking_mean_ms",
    "compute_mean_ms",
    "receive_to_command_mean_ms",
    "motion_n",
    "command_to_motion_mean_ms",
    "speed_n",
    "command_to_speed_mean_ms",
    "bridge_exit_minus_11",
    "result_dir",
    "details",
    "raw_scan_callbacks",
    "duplicate_scans",
    "out_of_order_scans",
)


def parse_cases(spec):
    """Parse a comma-separated set of two-digit case numbers and inclusive ranges.

    Examples: '02-10', '02,05,07', '01-03,07,10'.  Retain user order and reject
    duplicates; do not silently fall back to a different scenario matrix.
    """
    if not spec or not spec.strip():
        raise ValueError("Empty --cases selection")
    selected = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not re.fullmatch(r"\d{1,2}(?:\s*-\s*\d{1,2})?", chunk):
            raise ValueError("Invalid --cases entry: " + repr(chunk))
        pieces = re.split(r"\s*-\s*", chunk)
        first = int(pieces[0])
        last = int(pieces[1]) if len(pieces) == 2 else first
        if first > last:
            raise ValueError("Invalid decreasing case range: " + chunk)
        for n in range(first, last + 1):
            case = f"{n:02d}"
            if case not in SCENARIOS:
                raise ValueError("Unsupported scenario: " + case)
            if case in selected:
                raise ValueError("Duplicate scenario: " + case)
            selected.append(case)
    return tuple(selected)


def matrix(selected="all", cases=SCENARIOS):
    controllers = CONTROLLERS if selected == "all" else (selected,)
    if selected not in CONTROLLERS and selected != "all":
        raise ValueError("Invalid controller: " + str(selected))
    if not cases or any(case not in SCENARIOS for case in cases):
        raise ValueError("Invalid scenario selection")
    return [(case, controller) for controller in controllers for case in cases]


def summarize_evidence(events_csv):
    """Inspect *recorded* events. Does not infer success from process exit alone."""
    summary = {
        "scans": 0,
        "raw_scan_callbacks": 0,
        "duplicate_scans": 0,
        "out_of_order_scans": 0,
        "decisions": 0,
        "commands": 0,
        "controller_errors": 0,
        "tracking_mean_ms": "",
        "compute_mean_ms": "",
        "receive_to_command_mean_ms": "",
        "motion_n": 0,
        "command_to_motion_mean_ms": "",
        "speed_n": 0,
        "command_to_speed_mean_ms": "",
    }
    if not events_csv.is_file():
        return summary, "missing events.csv"
    sys.path.insert(0, str(ROOT))
    from latency.analyzer import load_events, analyze
    from collections import Counter

    rows = load_events(events_csv)
    counts = Counter(row.get("event") for row in rows)
    summary.update(
        scans=counts["scan_received"],
        raw_scan_callbacks=counts["scan_received"]
        + counts["scan_duplicate"]
        + counts["scan_out_of_order"],
        duplicate_scans=counts["scan_duplicate"],
        out_of_order_scans=counts["scan_out_of_order"],
        decisions=counts["decision_end"],
        commands=counts["cmd_publish"],
        controller_errors=counts["controller_error"],
    )
    analyzed = analyze(rows)
    specs = (
        ("receive_to_tracking_host_ms", "tracking_mean_ms", None),
        ("controller_compute_host_ms", "compute_mean_ms", None),
        ("receive_to_command_host_ms", "receive_to_command_mean_ms", None),
        ("command_to_motion_host_ms", "command_to_motion_mean_ms", "motion_n"),
        ("command_to_speed_host_ms", "command_to_speed_mean_ms", "speed_n"),
    )
    for key, mean_key, n_key in specs:
        value = analyzed["metrics"].get(key, {})
        if value.get("mean_ms") is not None:
            summary[mean_key] = value["mean_ms"]
        if n_key:
            summary[n_key] = value.get("count", 0)
    notes = []
    if analyzed["invalid_events"]:
        notes.append(f"{len(analyzed['invalid_events'])} duplicate events")
    if counts["controller_error"]:
        examples = [
            str(r.get("note", ""))[:180]
            for r in rows
            if r.get("event") == "controller_error"
        ]
        notes.append("controller_error: " + (examples[0] if examples else "unknown"))
    return summary, "; ".join(notes)


def validate_evidence(summary):
    reasons = []
    for key in ("scans", "decisions", "commands"):
        if summary[key] == 0:
            reasons.append(f"no {key}")
    if summary["controller_errors"]:
        reasons.append(f"{summary['controller_errors']} controller errors")
    if summary["compute_mean_ms"] == "":
        reasons.append("no matched controller computation intervals")
    return reasons


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def checkpoint_status(repo, model_dir, checkpoint):
    repo = Path(repo).expanduser().resolve()
    if not repo.is_dir():
        return f"official CrowdNav++ repository missing: {repo}"
    model_path = repo / model_dir / "checkpoints" / checkpoint
    if not model_path.is_file():
        return f"pretrained policy weights missing: {model_path}"
    if not (repo / model_dir / "arguments.py").is_file():
        return (
            f"original model configuration missing: {repo / model_dir / 'arguments.py'}"
        )
    # GST predictor paths are resolved by the service from the official config.
    return None


def start_crowdnav_service(args):
    if port_open("127.0.0.1", args.crowdnav_port):
        raise RuntimeError(
            f"Port {args.crowdnav_port} is occupied. Stop the old CrowdNav++ server; "
            "the batch requires a fresh recurrent state for each case."
        )
    cmd = [
        args.crowdnav_python,
        str(ROOT / "ros2" / "crowdnav_service.py"),
        "--repo",
        str(Path(args.crowdnav_repo).resolve()),
        "--model-dir",
        args.model_dir,
        "--checkpoint",
        args.checkpoint,
        "--port",
        str(args.crowdnav_port),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + args.service_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, _ = proc.communicate(timeout=2)
            raise RuntimeError("CrowdNav++ inference service failed: " + stdout[-1200:])
        if port_open("127.0.0.1", args.crowdnav_port):
            return proc
        time.sleep(0.3)
    stop_crowdnav_service(proc)
    raise RuntimeError("CrowdNav++ inference service did not become ready in time")


def stop_crowdnav_service(proc):
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()


def make_row(case, controller, output):
    """Create an empty report row (compatible with Python 3.8+)."""
    row = dict.fromkeys(REPORT_FIELDS, "")
    row.update(
        {
            "case": case,
            "controller": controller,
            "status": "not_run",
            "result_dir": str(output / f"case_{case}_{controller}"),
            "bridge_exit_minus_11": "no",
        }
    )
    return row


def invoke_case(cmd, args):
    """On timeout/interruption, request graceful cleanup from scenario runner."""
    process = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        log, _ = process.communicate(timeout=args.seconds + args.run_timeout)
        return process.returncode, log
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        # SIGINT triggers runner.py's finally block: stop navigator, recorder,
        # bridge and Gazebo in order. Killing only the parent would orphan them.
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        try:
            log, _ = process.communicate(timeout=35)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            log, _ = process.communicate()
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise RuntimeError(
            "Scenario runner timed out; cleanup was requested. "
            "Check for remaining Gazebo/ROS processes. "
            "Output tail: " + log[-600:]
        ) from exc


def build_scenario_command(args, case, controller, output):
    """Build one scenario command without coupling navigation to GUI selection."""
    cmd = [
        args.ros_python,
        str(RUNNER),
        "--case",
        case,
        "--controller",
        controller,
        "--seconds",
        str(args.seconds),
        "--ros-python",
        args.ros_python,
        "--out",
        str(output),
    ]
    if controller == "crowdnav":
        cmd += [
            "--crowdnav-control-period-s",
            str(getattr(args, "crowdnav_control_period_s", 0.0)),
        ]
    if getattr(args, "allow_duplicate_scans", False):
        cmd.append("--allow-duplicate-scans")
    if getattr(args, "gui", False):
        cmd.append("--gui")
    return cmd


def run_case(args, case, controller, output):
    row = make_row(case, controller, output)
    run_dir = Path(row["result_dir"])
    server = None
    try:
        if controller == "crowdnav":
            server = start_crowdnav_service(args)
        cmd = build_scenario_command(args, case, controller, output)
        returncode, log = invoke_case(cmd, args)
        if args.verbose:
            print(log.rstrip(), flush=True)
        row["bridge_exit_minus_11"] = (
            "yes"
            if re.search(
                r"(ROS bridge exited with code -11|bridge_node.*exit code -11)",
                log,
                re.I | re.S,
            )
            else "no"
        )
        metrics, notes = summarize_evidence(run_dir / "events.csv")
        row.update(metrics)
        failures = validate_evidence(metrics)
        if returncode:
            failures.append(f"runner exit code {returncode}")
        if server is not None and server.poll() is not None:
            failures.append("CrowdNav++ server exited during trial")
        row["status"] = "failed" if failures else "recorded"
        row["details"] = "; ".join(failures + ([notes] if notes else []))
        if row["bridge_exit_minus_11"] == "yes":
            row["details"] += (
                "; ROS bridge segmentation fault detected during run/teardown"
            )
        if failures and not args.verbose:
            row["details"] += "; " + log[-450:].strip().replace("\n", " | ")
    except (subprocess.TimeoutExpired, RuntimeError, OSError, ValueError) as exc:
        row["status"] = "failed"
        row["details"] = f"{type(exc).__name__}: {str(exc)[-1100:]}"
        try:
            metrics, notes = summarize_evidence(run_dir / "events.csv")
            row.update(metrics)
        except (ValueError, OSError):
            pass
    finally:
        stop_crowdnav_service(server)
    return row


def write_summary(rows, output):
    dest = output / "summary.csv"
    with dest.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return dest


def main():
    p = argparse.ArgumentParser(
        description="Run all 10 cases with ORCA and pretrained CrowdNav++"
    )
    p.add_argument("--controller", choices=("all",) + CONTROLLERS, default="all")
    p.add_argument(
        "--cases",
        default="01-10",
        help="Main scenario selection, e.g. 02-10 to skip isolated Case 01",
    )
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument(
        "--allow-duplicate-scans",
        action="store_true",
        help="Legacy diagnostics only: do not filter repeated LiDAR timestamp callbacks",
    )
    p.add_argument(
        "--crowdnav-control-period-s",
        type=float,
        default=0.0,
        help="CrowdNav++: 0=every received scan (default), 0.25=original 4 Hz cadence",
    )
    p.add_argument(
        "--ros-python",
        default=sys.executable,
        help="ROS-compatible Python; defaults to interpreter invoking this script",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT
        / "results"
        / ("batch_" + datetime.now().strftime("%Y%m%d_%H%M%S")),
    )
    p.add_argument(
        "--crowdnav-repo",
        default=str(ROOT / "external" / "CrowdNav_Prediction_AttnGraph"),
    )
    p.add_argument(
        "--crowdnav-python",
        default=sys.executable,
        help="Python with official pretrained CrowdNav++ dependencies; may differ from ROS Python",
    )
    p.add_argument("--model-dir", default="trained_models/GST_predictor_rand")
    p.add_argument("--checkpoint", default="41665.pt")
    p.add_argument("--crowdnav-port", type=int, default=57910)
    p.add_argument("--service-timeout", type=float, default=90.0)
    p.add_argument("--run-timeout", type=float, default=120.0)
    p.add_argument(
        "--gui",
        action="store_true",
        help="Show Gazebo GUI for each case (slower; requires working graphics)",
    )
    p.add_argument(
        "--verbose", action="store_true", help="Print full logs for each run"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show full run matrix without running anything",
    )
    args = p.parse_args()
    if args.seconds <= 1:
        p.error("--seconds must exceed 1")
    if (
        not math.isfinite(args.crowdnav_control_period_s)
        or args.crowdnav_control_period_s < 0
    ):
        p.error("--crowdnav-control-period-s must be finite and nonnegative")
    try:
        jobs = matrix(args.controller, parse_cases(args.cases))
    except ValueError as exc:
        p.error(str(exc))
    if args.dry_run:
        for n, (case, policy) in enumerate(jobs, 1):
            print(
                f"{n:02d}/{len(jobs):02d}  case={case} controller={policy} seconds={args.seconds:g}"
            )
        return
    args.out = args.out.resolve()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(
            f"Output folder is not empty: {args.out}; use another --out to preserve evidence"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    preflight_error = None
    if args.controller in ("all", "crowdnav"):
        preflight_error = checkpoint_status(
            args.crowdnav_repo, args.model_dir, args.checkpoint
        )
        if preflight_error:
            print("CrowdNav++ blocked before execution: " + preflight_error, flush=True)
            print(
                "ORCA trials will still run; blocked CrowdNav++ cases will be marked explicitly.",
                flush=True,
            )
    results = []
    try:
        for i, (case, controller) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] Case {case} / {controller}", flush=True)
            if controller == "crowdnav" and preflight_error:
                row = make_row(case, controller, args.out)
                row.update(status="blocked", details=preflight_error)
            else:
                row = run_case(args, case, controller, args.out)
            results.append(row)
            write_summary(results, args.out)  # preserve partial report if interrupted
            print(
                f"    {row['status']}  unique_scans={row['scans']} "
                f"raw_callbacks={row['raw_scan_callbacks']} "
                f"duplicates={row['duplicate_scans']} commands={row['commands']} "
                f"errors={row['controller_errors']} ",
                flush=True,
            )
    except KeyboardInterrupt:
        print("Interrupted: writing partial results.", flush=True)
    finally:
        report = write_summary(results, args.out)
        from collections import Counter

        counts = Counter(row["status"] for row in results)
        print(f"Batch summary: {dict(counts)} / {len(jobs)} planned runs", flush=True)
        print(f"Summary: {report}", flush=True)
        print(
            "Note: recorded means events exist; it does not validate CrowdNav++ equivalence, "
            "motion timing, or scientific comparability.",
            flush=True,
        )
    if len(results) != len(jobs) or any(row["status"] != "recorded" for row in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
