# Copyright 2026 Jenil Bhanderi
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Unit tests for grab_diagnostics health evaluation logic."""

from grab_diagnostics.health_monitor import (
    evaluate_cpu_temperature,
    evaluate_system_health,
    evaluate_topic_freshness,
    LEVEL_ERROR,
    LEVEL_OK,
    LEVEL_WARN,
    read_cpu_temperature_c,
)


def test_topic_freshness_levels() -> None:
    """Verify OK, stale ERROR, missing ERROR, and optional OK topic checks."""
    fresh = evaluate_topic_freshness('odom', last_seen_sec=9.2, now_sec=10.0, timeout_sec=2.0)
    assert fresh.level == LEVEL_OK

    stale = evaluate_topic_freshness('odom', last_seen_sec=7.0, now_sec=10.0, timeout_sec=2.0)
    assert stale.level == LEVEL_ERROR
    assert 'stale' in stale.message

    missing = evaluate_topic_freshness(
        'odom', last_seen_sec=None, now_sec=10.0, timeout_sec=2.0, required=True
    )
    assert missing.level == LEVEL_ERROR

    optional = evaluate_topic_freshness(
        'scan', last_seen_sec=None, now_sec=10.0, timeout_sec=2.0, required=False
    )
    assert optional.level == LEVEL_OK


def test_cpu_temperature_evaluation(tmp_path) -> None:
    """Verify thermal zone parsing and OK/WARN/ERROR threshold transitions."""
    thermal_file = tmp_path / 'temp'
    thermal_file.write_text('54321\n', encoding='utf-8')
    temp_c = read_cpu_temperature_c(str(thermal_file))
    assert temp_c is not None and abs(temp_c - 54.321) < 1e-6

    assert read_cpu_temperature_c(str(tmp_path / 'missing')) is None

    assert evaluate_cpu_temperature(None).level == LEVEL_OK
    assert evaluate_cpu_temperature(60.0, warn_c=75.0, error_c=85.0).level == LEVEL_OK
    assert evaluate_cpu_temperature(75.0, warn_c=75.0, error_c=85.0).level == LEVEL_WARN
    assert evaluate_cpu_temperature(85.0, warn_c=75.0, error_c=85.0).level == LEVEL_ERROR


def test_evaluate_system_health_aggregates_all_checks() -> None:
    """Verify evaluate_system_health produces statuses for odom, joint_states, scan, and CPU."""
    checks = evaluate_system_health(
        now_sec=20.0,
        last_odom_sec=19.5,
        last_scan_sec=None,
        last_joint_states_sec=19.8,
        cpu_temp_c=78.0,
        require_scan=False,
    )
    by_name = {c.name: c for c in checks}
    assert set(by_name.keys()) == {
        'grab_base/odometry',
        'grab_base/joint_states',
        'grab_sensors/lidar_scan',
        'grab_compute/cpu_temperature',
    }
    assert by_name['grab_base/odometry'].level == LEVEL_OK
    assert by_name['grab_base/joint_states'].level == LEVEL_OK
    assert by_name['grab_sensors/lidar_scan'].level == LEVEL_OK
    assert by_name['grab_compute/cpu_temperature'].level == LEVEL_WARN
