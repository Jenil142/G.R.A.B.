#!/usr/bin/env python3
"""Arena pre-flight diagnostic CLI for GRAB-ROBOT Raspberry Pi deployment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import shutil
import subprocess
import sys
from typing import Iterable


ROS_REQUIRED_TOPICS: tuple[str, ...] = (
    '/scan',
    '/camera/image_raw',
)
ROS_REQUIRED_INTERFACES: tuple[str, ...] = (
    '/grab/vacuum/set',
    '/grab/pick_box',
    '/grab/place_box',
)

THROTTLE_BITS: tuple[tuple[int, str, bool], ...] = (
    (0x00001, 'under-voltage now', True),
    (0x00002, 'ARM frequency capped now', True),
    (0x00004, 'currently throttled', True),
    (0x00008, 'soft temperature limit active', True),
    (0x10000, 'under-voltage occurred', False),
    (0x20000, 'ARM frequency capping occurred', False),
    (0x40000, 'throttling occurred', False),
    (0x80000, 'soft temperature limit occurred', False),
)


@dataclass(frozen=True)
class CheckResult:
    """Single pre-flight check outcome."""

    status: str  # PASS, WARN, FAIL
    name: str
    detail: str


def check_device(path: str, label: str) -> CheckResult:
    """Verify udev symlink / serial device exists and is accessible."""
    if not os.path.exists(path):
        return CheckResult('FAIL', label, f'{path} not found')
    resolved = os.path.realpath(path)
    if not os.access(path, os.R_OK | os.W_OK):
        return CheckResult(
            'WARN',
            label,
            f'{path} -> {resolved} exists but lacks R/W permission (check dialout group)',
        )
    return CheckResult('PASS', label, f'{path} -> {resolved} (R/W ok)')


def check_pi_throttling() -> CheckResult:
    """Check Raspberry Pi power/thermal throttling via vcgencmd if available."""
    vcgencmd = shutil.which('vcgencmd')
    if vcgencmd is None:
        return CheckResult('WARN', 'Pi Throttling', 'vcgencmd not found (non-Pi host)')

    try:
        proc = subprocess.run(
            [vcgencmd, 'get_throttled'],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult('WARN', 'Pi Throttling', f'vcgencmd failed: {exc}')

    raw = proc.stdout.strip()
    if proc.returncode != 0 or '=' not in raw:
        return CheckResult('WARN', 'Pi Throttling', f'unexpected output: {raw or proc.stderr.strip()}')

    try:
        mask = int(raw.split('=', 1)[1].strip(), 16)
    except ValueError:
        return CheckResult('WARN', 'Pi Throttling', f'could not parse {raw!r}')

    if mask == 0:
        return CheckResult('PASS', 'Pi Throttling', 'throttled=0x0 (clean power & thermals)')

    active_flags = [desc for bit, desc, is_active in THROTTLE_BITS if is_active and (mask & bit)]
    past_flags = [desc for bit, desc, is_active in THROTTLE_BITS if not is_active and (mask & bit)]
    if active_flags:
        return CheckResult(
            'FAIL',
            'Pi Throttling',
            f'{raw} ACTIVE: {", ".join(active_flags)}',
        )
    return CheckResult(
        'WARN',
        'Pi Throttling',
        f'{raw} historical: {", ".join(past_flags) or "unknown flags"}',
    )


def _run_ros2_list(subcommand: str, timeout_s: float) -> tuple[bool, set[str], str]:
    ros2 = shutil.which('ros2')
    if ros2 is None:
        return False, set(), 'ros2 CLI not found in PATH (source /opt/ros/.../setup.bash)'
    try:
        proc = subprocess.run(
            [ros2, subcommand, 'list'],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, set(), f'ros2 {subcommand} list timed out after {timeout_s:.1f}s'
    except OSError as exc:
        return False, set(), f'ros2 {subcommand} list failed: {exc}'

    if proc.returncode != 0:
        err = proc.stderr.strip() or f'exit code {proc.returncode}'
        return False, set(), f'ros2 {subcommand} list error: {err}'

    entries = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    return True, entries, ''


def check_ros_graph(timeout_s: float) -> list[CheckResult]:
    """Verify required ROS 2 topics, services, and actions are active."""
    results: list[CheckResult] = []
    ok_topics, topics, err_topics = _run_ros2_list('topic', timeout_s)
    if not ok_topics:
        results.append(CheckResult('FAIL', 'ROS 2 Topics', err_topics))
    else:
        for topic in ROS_REQUIRED_TOPICS:
            if topic in topics:
                results.append(CheckResult('PASS', f'Topic {topic}', 'advertised'))
            else:
                results.append(CheckResult('FAIL', f'Topic {topic}', 'not found'))

    ok_srvs, services, err_srvs = _run_ros2_list('service', timeout_s)
    ok_acts, actions, _ = _run_ros2_list('action', timeout_s)
    if not ok_srvs and not ok_acts:
        results.append(CheckResult('FAIL', 'ROS 2 Services/Actions', err_srvs))
    else:
        available = services | actions
        for name in ROS_REQUIRED_INTERFACES:
            if name in services:
                results.append(CheckResult('PASS', f'Service {name}', 'available'))
            elif name in actions:
                results.append(CheckResult('PASS', f'Action {name}', 'available'))
            elif any(s.startswith(f'{name}/_action/') for s in available):
                results.append(CheckResult('PASS', f'Action {name}', 'available'))
            else:
                results.append(CheckResult('FAIL', f'Interface {name}', 'not found'))
    return results


def render_table(results: Iterable[CheckResult]) -> str:
    """Format check results as a crisp aligned PASS/WARN/FAIL table."""
    rows = list(results)
    name_w = max((len(r.name) for r in rows), default=5)
    name_w = max(name_w, len('CHECK'))
    detail_w = max((len(r.detail) for r in rows), default=6)
    detail_w = max(detail_w, len('DETAIL'))

    sep = f"+--------+{'-' * (name_w + 2)}+{'-' * (detail_w + 2)}+"
    lines = [
        sep,
        f"| {'STATUS':<6} | {'CHECK':<{name_w}} | {'DETAIL':<{detail_w}} |",
        sep,
    ]
    for r in rows:
        lines.append(f'| {r.status:<6} | {r.name:<{name_w}} | {r.detail:<{detail_w}} |')
    lines.append(sep)
    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description='Run GRAB-ROBOT arena pre-flight hardware and optional ROS 2 graph checks.'
    )
    parser.add_argument(
        '--esp32-dev',
        default='/dev/grab_esp32',
        help='Path to ESP32 serial device symlink (default: /dev/grab_esp32)',
    )
    parser.add_argument(
        '--lidar-dev',
        default='/dev/grab_lidar',
        help='Path to LiDAR serial device symlink (default: /dev/grab_lidar)',
    )
    parser.add_argument(
        '--ros',
        action='store_true',
        help='Also verify ROS 2 topics/services (/grab/vacuum/set, /grab/pick_box, /grab/place_box, /scan, /camera/image_raw)',
    )
    parser.add_argument(
        '--timeout',
        type=float,
        default=5.0,
        help='Timeout in seconds for each ROS 2 CLI query (default: 5.0)',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point: run checks, print table, and exit 0 on pass or 1 on failure."""
    args = build_parser().parse_args(argv)
    results: list[CheckResult] = [
        check_device(args.esp32_dev, 'ESP32 Serial'),
        check_device(args.lidar_dev, 'LiDAR Serial'),
        check_pi_throttling(),
    ]
    if args.ros:
        results.extend(check_ros_graph(args.timeout))

    print(render_table(results))
    n_pass = sum(1 for r in results if r.status == 'PASS')
    n_warn = sum(1 for r in results if r.status == 'WARN')
    n_fail = sum(1 for r in results if r.status == 'FAIL')
    print(f'Summary: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL')
    return 1 if n_fail > 0 else 0


if __name__ == '__main__':
    sys.exit(main())
