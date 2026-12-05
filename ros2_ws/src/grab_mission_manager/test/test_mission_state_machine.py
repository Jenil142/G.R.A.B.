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

"""Unit tests for grab_mission_manager state machine and waypoint YAML loading."""

from dataclasses import replace
import math
import os

from ament_index_python.packages import get_package_share_directory
from grab_mission_manager.mission_state_machine import (
    clamp_lateral_offset,
    extract_qr_candidates,
    load_mission_config,
    MissionState,
    MissionStateMachine,
    parse_mission_config,
)
import pytest


def _load_default_config():
    share_dir = get_package_share_directory('grab_mission_manager')
    return load_mission_config(os.path.join(share_dir, 'config', 'mission_waypoints.yaml'))


def test_load_mission_waypoints_yaml() -> None:
    """Verify mission_waypoints.yaml parses racks, poses, and CAD-valid waypoints."""
    cfg = _load_default_config()
    assert cfg.frame_id == 'map'
    assert cfg.default_rack == 'rack_a'
    assert cfg.target_qr == ''
    assert cfg.max_retries == 2
    assert 'rack_a' in cfg.racks
    assert 'rack_b' in cfg.racks
    assert cfg.racks['rack_a'].expected_qr_rack_id == 'A'

    for wp_name in (
        'stow',
        'pick_approach',
        'pick_engage',
        'carry',
        'place_approach',
        'place_release',
    ):
        wp = cfg.manipulator_waypoints[wp_name]
        assert -3.15 <= wp.mast_rotation_joint <= 3.15
        assert -0.002 <= wp.lift_joint <= 0.27
        assert 0.0 <= wp.suction_slide_joint <= 0.145
        assert wp.duration_sec > 0.0

    with pytest.raises(ValueError):
        parse_mission_config({'mission_config': {'racks': {}}})


def test_nominal_full_mission_cycle() -> None:
    """Verify IDLE -> NAVIGATE -> DETECT -> ALIGN -> TRANSPORT -> PLACE -> HOME -> COMPLETED."""
    cfg = _load_default_config()
    sm = MissionStateMachine(cfg, require_qr_verification=True)
    assert sm.state == MissionState.IDLE

    res = sm.start_mission('rack_a')
    assert res.accepted is True
    assert sm.state == MissionState.NAVIGATE_TO_ZONE
    assert sm.active_rack == 'rack_a'

    # Starting again while active must be rejected.
    assert sm.start_mission('rack_b').accepted is False

    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY

    # Mismatched or invalid QR payloads must not advance state.
    assert sm.on_qr_verified('BOX-B001', valid=True, rack_id='B').accepted is False
    assert sm.on_qr_verified('BAD-QR', valid=False, rack_id=None).accepted is False
    assert sm.state == MissionState.DETECT_AND_VERIFY

    res = sm.on_qr_verified('BOX-A012', valid=True, rack_id='A', lateral_offset_m=0.03)
    assert res.accepted is True
    assert sm.state == MissionState.ALIGN_AND_PICK
    assert sm.verified_qr == 'BOX-A012'
    assert sm.verified_lateral_offset_m == pytest.approx(0.03)

    assert sm.on_pick_succeeded().accepted is True
    assert sm.state == MissionState.TRANSPORT

    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.PLACE_AND_VERIFY

    assert sm.on_place_succeeded().accepted is True
    assert sm.state == MissionState.RETURN_HOME

    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.COMPLETED
    assert sm.retry_count == 0
    assert sm.is_active is False

    status = sm.to_status_dict()
    assert status['state'] == 'COMPLETED'
    assert status['active_rack'] == 'rack_a'
    assert status['verified_qr'] == 'BOX-A012'


def test_qr_timeout_retry_then_recovery_to_safe_stop() -> None:
    """Verify bounded retries (max_retries=2) escalate to SAFE_STOP on 3rd failure."""
    cfg = _load_default_config()
    sm = MissionStateMachine(cfg, require_qr_verification=True)
    assert sm.start_mission('rack_a').accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY

    # Failure 1 -> RECOVERY -> retry 1
    assert sm.on_step_failed('qr_verification_timeout').accepted is True
    assert sm.state == MissionState.RECOVERY
    assert sm.execute_recovery().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY
    assert sm.retry_count == 1

    # Failure 2 -> RECOVERY -> retry 2
    assert sm.on_step_failed('qr_verification_timeout').accepted is True
    assert sm.state == MissionState.RECOVERY
    assert sm.execute_recovery().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY
    assert sm.retry_count == 2

    # Failure 3 -> RECOVERY -> exhausted retries -> SAFE_STOP
    assert sm.on_step_failed('qr_verification_timeout').accepted is True
    assert sm.state == MissionState.RECOVERY
    res = sm.execute_recovery()
    assert res.accepted is True
    assert sm.state == MissionState.SAFE_STOP
    assert res.event == 'max_retries_exceeded'
    assert sm.is_active is False


def test_abort_and_critical_fault_and_reset() -> None:
    """Verify operator abort and critical fault force SAFE_STOP and reset returns to IDLE."""
    cfg = _load_default_config()
    sm = MissionStateMachine(cfg, require_qr_verification=False)
    assert sm.start_mission().accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY
    assert sm.skip_qr_verification().accepted is True
    assert sm.state == MissionState.ALIGN_AND_PICK

    abort_res = sm.abort_mission('operator_abort')
    assert abort_res.accepted is True
    assert sm.state == MissionState.SAFE_STOP
    assert sm.last_event == 'operator_abort'
    assert sm.start_mission().accepted is False

    assert sm.reset().accepted is True
    assert sm.state == MissionState.IDLE

    assert sm.start_mission().accepted is True
    fault_res = sm.on_critical_fault('diagnostics_error:grab_base/odometry')
    assert fault_res.accepted is True
    assert sm.state == MissionState.SAFE_STOP


def test_multi_qr_payload_target_matching_and_lateral_clamping() -> None:
    """Verify multi-QR array parsing, exact target_qr matching, fallback, and clamping."""
    cfg = _load_default_config()
    sm = MissionStateMachine(cfg, require_qr_verification=True, target_qr='box-a002 ')
    assert sm.target_qr == 'BOX-A002'

    assert sm.start_mission('rack_a').accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY

    only_other_box = {
        'raw_text': 'BOX-A001',
        'valid': True,
        'rack_id': 'A',
        'distance_m': 0.45,
        'lateral_offset_m': -0.14,
        'count': 1,
        'detections': [
            {
                'raw_text': 'BOX-A001',
                'valid': True,
                'rack_id': 'A',
                'distance_m': 0.45,
                'lateral_offset_m': -0.14,
            }
        ],
    }
    assert sm.on_qr_payload(only_other_box).accepted is False
    assert sm.state == MissionState.DETECT_AND_VERIFY

    multi_shelf = {
        'raw_text': 'BOX-A001',
        'valid': True,
        'rack_id': 'A',
        'distance_m': 0.45,
        'lateral_offset_m': -0.14,
        'count': 2,
        'detections': [
            {
                'raw_text': 'BOX-A001',
                'valid': True,
                'rack_id': 'A',
                'distance_m': 0.45,
                'lateral_offset_m': -0.14,
            },
            {
                'raw_text': 'BOX-A002',
                'valid': True,
                'rack_id': 'A',
                'distance_m': 0.60,
                'lateral_offset_m': 0.21,
            },
        ],
    }
    res = sm.on_qr_payload(multi_shelf)
    assert res.accepted is True
    assert sm.state == MissionState.ALIGN_AND_PICK
    assert sm.verified_qr == 'BOX-A002'
    assert sm.verified_lateral_offset_m == pytest.approx(0.21)

    status = sm.to_status_dict()
    assert status['target_qr'] == 'BOX-A002'
    assert status['verified_qr'] == 'BOX-A002'
    assert status['verified_lateral_offset_m'] == pytest.approx(0.21)

    assert sm.abort_mission().accepted is True
    sm.set_target_qr_override('')
    assert sm.reset().accepted is True
    assert sm.target_qr == ''
    assert sm.verified_lateral_offset_m == 0.0

    # Without target_qr, multi-QR selects nearest valid detection matching active rack.
    assert sm.start_mission('rack_a').accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    mixed_rack_payload = {
        'raw_text': 'BOX-B001',
        'valid': True,
        'rack_id': 'B',
        'distance_m': 0.35,
        'lateral_offset_m': -0.05,
        'count': 3,
        'detections': [
            {
                'raw_text': 'BOX-B001',
                'valid': True,
                'rack_id': 'B',
                'distance_m': 0.35,
                'lateral_offset_m': -0.05,
            },
            {
                'raw_text': 'BOX-A009',
                'valid': True,
                'rack_id': 'A',
                'distance_m': 0.80,
                'lateral_offset_m': 0.10,
            },
            {
                'raw_text': 'BOX-A003',
                'valid': True,
                'rack_id': 'A',
                'distance_m': 0.55,
                'lateral_offset_m': 0.95,
            },
        ],
    }
    res = sm.on_qr_payload(mixed_rack_payload)
    assert res.accepted is True
    assert sm.verified_qr == 'BOX-A003'
    assert sm.verified_lateral_offset_m == pytest.approx(0.35)


def test_legacy_qr_fallback_and_lateral_offset_clamping() -> None:
    """Verify top-level fallback without 'detections', clamping, and config target_qr."""
    assert clamp_lateral_offset(0.9) == pytest.approx(0.35)
    assert clamp_lateral_offset(-0.9) == pytest.approx(-0.35)
    assert clamp_lateral_offset(None) == 0.0
    assert clamp_lateral_offset(float('nan')) == 0.0
    assert clamp_lateral_offset(float('inf')) == 0.0

    legacy_payload = {
        'raw_text': 'BOX-B004',
        'valid': True,
        'rack_id': 'B',
        'lateral_offset_m': -0.72,
    }
    assert extract_qr_candidates(legacy_payload) == [legacy_payload]

    base_cfg = _load_default_config()
    cfg = replace(base_cfg, target_qr='BOX-B004')
    sm = MissionStateMachine(cfg, require_qr_verification=True)
    assert sm.start_mission('rack_b').accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    assert math.isfinite(sm.verified_lateral_offset_m)
    res = sm.on_qr_payload(legacy_payload)
    assert res.accepted is True
    assert sm.verified_qr == 'BOX-B004'
    assert sm.verified_lateral_offset_m == pytest.approx(-0.35)
