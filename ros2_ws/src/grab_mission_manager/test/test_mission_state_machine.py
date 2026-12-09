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
from grab_mission_manager.mission_manager_node import (
    compute_lateral_turn_angle,
    compute_odom_turn_cmd,
    compute_pose_correction_steps,
    shortest_angular_diff,
)
from grab_mission_manager.mission_state_machine import (
    clamp_lateral_offset,
    extract_qr_candidates,
    load_mission_config,
    MissionState,
    MissionStateMachine,
    parse_mission_config,
    prune_qr_candidates,
)
import pytest


def _load_default_config():
    share_dir = get_package_share_directory('grab_mission_manager')
    return load_mission_config(os.path.join(share_dir, 'config', 'mission_waypoints.yaml'))


def _load_playground_config():
    share_dir = get_package_share_directory('grab_mission_manager')
    return load_mission_config(
        os.path.join(share_dir, 'config', 'playground_mission_waypoints.yaml')
    )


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
    cfg = replace(_load_default_config(), search_order=())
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


def test_playground_config_and_box_code_prefix_matching() -> None:
    """Verify playground_mission_waypoints.yaml parsing and GRAB-BOX prefix matching."""
    cfg = _load_playground_config()
    assert cfg.frame_id == 'map'
    assert cfg.default_rack == 'rack_c_north_w_1'
    assert cfg.nav_timeout_sec == pytest.approx(180.0)
    assert cfg.align_timeout_sec == pytest.approx(55.0)
    assert cfg.manipulator_timeout_sec == pytest.approx(120.0)
    assert len(cfg.search_order) == 8
    assert len(cfg.dropoff_slots) == 4
    assert cfg.racks[cfg.default_rack].target_standoff_m == pytest.approx(0.25)

    sm = MissionStateMachine(cfg, require_qr_verification=True, target_qr='GRAB-BOX-028')
    assert sm.start_mission().accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY

    assert sm.matches_qr_payload('GRAB-BOX-028|rack_c_north_e|L1|S2', True, 'rack_c_north_e')
    assert sm.matches_qr_payload('GRAB-BOX-028', True, None)
    assert not sm.matches_qr_payload('GRAB-BOX-027|rack_c_north_w|L1|S1', True, 'rack_c_north_w')

    payload = {
        'raw_text': 'GRAB-BOX-028|rack_c_north_e|L1|S2',
        'valid': True,
        'rack_id': 'rack_c_north_e',
        'distance_m': 0.55,
        'lateral_offset_m': 0.04,
        'vertical_offset_m': -0.02,
    }
    res = sm.on_qr_payload(payload)
    assert res.accepted is True
    assert sm.state == MissionState.ALIGN_AND_PICK
    assert sm.verified_qr == 'GRAB-BOX-028|rack_c_north_e|L1|S2'


def test_multi_rack_search_order_and_different_rack_dropoff() -> None:
    """Verify search_order walks all stops before RECOVERY and picks different-rack dropoff."""
    cfg = _load_playground_config()
    sm = MissionStateMachine(cfg, require_qr_verification=True, target_qr='GRAB-BOX-028')
    assert sm.start_mission().accepted is True
    assert sm.active_rack == cfg.search_order[0]
    assert sm.active_dropoff_slot is None

    # Walk all intermediate search stops without exhausting retries
    for idx in range(len(cfg.search_order) - 1):
        assert sm.state == MissionState.NAVIGATE_TO_ZONE
        assert sm.active_rack == cfg.search_order[idx]
        assert sm.on_navigation_succeeded().accepted is True
        assert sm.state == MissionState.DETECT_AND_VERIFY

        adv = sm.on_step_failed('qr_verification_timeout')
        assert adv.accepted is True
        assert sm.state == MissionState.NAVIGATE_TO_ZONE
        assert sm.active_rack == cfg.search_order[idx + 1]
        assert sm.retry_count == 0

    # At the final stop, finding the box in rack_c_south_e picks a DIFFERENT rack dropoff
    assert sm.active_rack == 'rack_c_south_e_2'
    assert sm.on_navigation_succeeded().accepted is True
    res = sm.on_qr_verified(
        qr_text='GRAB-BOX-028|rack_c_south_e|L1|S3',
        valid=True,
        rack_id='rack_c_south_e',
        lateral_offset_m=0.02,
    )
    assert res.accepted is True
    assert sm.state == MissionState.ALIGN_AND_PICK
    assert sm.active_dropoff_slot is not None
    assert sm.active_dropoff_slot.rack_id != 'rack_c_south_e'
    assert sm.active_dropoff_slot.name == 'rack_c_north_e_l1_s3'

    assert sm.on_pick_succeeded().accepted is True
    assert sm.state == MissionState.TRANSPORT

    # Exhausting all search stops enters RECOVERY only after the last stop
    sm2 = MissionStateMachine(cfg, require_qr_verification=True, target_qr='GRAB-BOX-999')
    assert sm2.start_mission(cfg.search_order[-1]).accepted is True
    assert sm2.on_navigation_succeeded().accepted is True
    fail_res = sm2.on_step_failed('qr_verification_timeout')
    assert fail_res.accepted is True
    assert sm2.state == MissionState.RECOVERY


def test_compute_odom_turn_cmd_and_lateral_turn_direction() -> None:
    """Verify odom turn controller sign, clamping, deadband, and lateral turn angle."""
    # Deadband: within +/-tol_rad returns 0.0
    assert compute_odom_turn_cmd(0.0, 0.0) == 0.0
    assert compute_odom_turn_cmd(0.029, 0.0, tol_rad=0.03) == 0.0
    assert compute_odom_turn_cmd(-0.03, 0.0, tol_rad=0.03) == 0.0

    # Sign and minimum friction-overcoming magnitude (0.15 rad/s) near target
    cmd_pos_small = compute_odom_turn_cmd(0.05, 0.0, max_speed=0.45, tol_rad=0.03)
    assert cmd_pos_small == pytest.approx(0.15)
    cmd_neg_small = compute_odom_turn_cmd(-0.05, 0.0, max_speed=0.45, tol_rad=0.03)
    assert cmd_neg_small == pytest.approx(-0.15)

    # Proportional region and upper clamping
    assert compute_odom_turn_cmd(0.15, 0.0, max_speed=0.45) == pytest.approx(1.8 * 0.15)
    assert compute_odom_turn_cmd(math.pi * 0.5, 0.0, max_speed=0.45) == pytest.approx(0.45)
    assert compute_odom_turn_cmd(-math.pi * 0.5, 0.0, max_speed=0.45) == pytest.approx(-0.45)

    # Wrap-around across +/-pi takes shortest path
    assert shortest_angular_diff(-3.0, 3.0) > 0.0
    assert compute_odom_turn_cmd(-3.0, 3.0, max_speed=0.45) == pytest.approx(0.45)
    assert compute_odom_turn_cmd(3.0, -3.0, max_speed=0.45) == pytest.approx(-0.45)

    # Lateral centering turn direction in camera_optical_frame:
    # lat < 0 (left of camera, +Y_base) -> +pi/2; lat > 0 (right of camera, -Y_base) -> -pi/2
    assert compute_lateral_turn_angle(-0.325) == pytest.approx(math.pi * 0.5)
    assert compute_lateral_turn_angle(0.21) == pytest.approx(-math.pi * 0.5)


def test_compute_pose_correction_steps() -> None:
    """Verify pre-alignment pose correction for position+yaw and yaw-only cases."""
    # Live Gazebo bug: (5.533, 0.151, 0.001) -> rack_c_south_e_l1_s1 (5.64, -0.20, -pi/2)
    cur_x, cur_y, cur_yaw = 5.533, 0.151, 0.001
    target_x, target_y, target_yaw = 5.64, -0.20, -1.5708
    move_turn, move_dist, final_turn = compute_pose_correction_steps(
        cur_x, cur_y, cur_yaw, target_x, target_y, target_yaw
    )
    expected_dx = target_x - cur_x
    expected_dy = target_y - cur_y
    expected_dist = math.hypot(expected_dx, expected_dy)
    expected_heading = math.atan2(expected_dy, expected_dx)

    assert move_dist == pytest.approx(expected_dist)
    assert move_dist > 0.08
    assert move_turn == pytest.approx(shortest_angular_diff(expected_heading, cur_yaw))
    assert final_turn == pytest.approx(shortest_angular_diff(target_yaw, expected_heading))

    # Applying move_turn then driving move_dist reaches (target_x, target_y),
    # and final_turn reaches target_yaw.
    mid_yaw = cur_yaw + move_turn
    arrived_x = cur_x + move_dist * math.cos(mid_yaw)
    arrived_y = cur_y + move_dist * math.sin(mid_yaw)
    assert arrived_x == pytest.approx(target_x, abs=1e-9)
    assert arrived_y == pytest.approx(target_y, abs=1e-9)
    assert shortest_angular_diff(target_yaw, mid_yaw + final_turn) == pytest.approx(0.0, abs=1e-9)

    # Yaw-only correction when already within xy_tol (0.08 m)
    move_turn_y, move_dist_y, final_turn_y = compute_pose_correction_steps(
        5.63, -0.19, 0.0, target_x, target_y, target_yaw
    )
    assert move_turn_y == 0.0
    assert move_dist_y == 0.0
    assert final_turn_y == pytest.approx(-1.5708)

    # Shortest angular path wrap-around when within xy_tol
    move_turn_w, move_dist_w, final_turn_w = compute_pose_correction_steps(
        5.64, -0.20, 3.0, 5.64, -0.20, -3.0
    )
    assert move_turn_w == 0.0
    assert move_dist_w == 0.0
    assert final_turn_w == pytest.approx(shortest_angular_diff(-3.0, 3.0))
    assert final_turn_w > 0.0

    # Within both xy_tol and yaw_tol -> zero correction
    assert compute_pose_correction_steps(
        5.63, -0.19, -1.55, target_x, target_y, target_yaw
    ) == (0.0, 0.0, 0.0)


def test_qr_validity_enforced_even_when_target_qr_matches() -> None:
    """Verify invalid QR payloads (valid=False) are rejected even if text matches target_qr."""
    cfg = _load_default_config()
    sm = MissionStateMachine(cfg, require_qr_verification=True, target_qr='BOX-A002')
    assert sm.start_mission('rack_a').accepted is True
    assert sm.on_navigation_succeeded().accepted is True

    assert sm.matches_qr_payload('BOX-A002', valid=False, rack_id='A') is False
    assert sm.matches_qr_payload('BOX-A002', valid=True, rack_id='A') is True

    invalid_payload = {
        'raw_text': 'BOX-A002',
        'valid': False,
        'rack_id': 'A',
        'distance_m': 0.50,
        'lateral_offset_m': 0.0,
    }
    res = sm.on_qr_payload(invalid_payload)
    assert res.accepted is False
    assert sm.state == MissionState.DETECT_AND_VERIFY


def test_search_order_advances_on_qr_timeout_with_empty_target_qr() -> None:
    """Verify mission_waypoints.yaml search_order advances even when target_qr is empty."""
    cfg = _load_default_config()
    assert cfg.search_order == ('rack_a', 'rack_b')
    assert len(cfg.dropoff_slots) == 2

    sm = MissionStateMachine(cfg, require_qr_verification=True, target_qr='')
    assert sm.target_qr == ''
    assert sm.start_mission('rack_a').accepted is True
    assert sm.on_navigation_succeeded().accepted is True
    assert sm.state == MissionState.DETECT_AND_VERIFY

    adv = sm.on_step_failed('qr_verification_timeout')
    assert adv.accepted is True
    assert sm.state == MissionState.NAVIGATE_TO_ZONE
    assert sm.active_rack == 'rack_b'
    assert sm.retry_count == 0

    # At the final rack in search_order, timeout enters RECOVERY
    assert sm.on_navigation_succeeded().accepted is True
    fail_res = sm.on_step_failed('qr_verification_timeout')
    assert fail_res.accepted is True
    assert sm.state == MissionState.RECOVERY


def test_prune_qr_candidates_enforces_ttl_and_max_entries() -> None:
    """Verify _qr_candidates eviction removes stale (>30s) and caps at max_entries."""
    candidates: dict[str, tuple[dict, float]] = {}
    # Insert 5 stale entries (t=0..4) and 140 fresh entries (t=100..239)
    for i in range(5):
        candidates[f'STALE-{i}'] = ({'raw_text': f'STALE-{i}'}, float(i))
    for i in range(140):
        candidates[f'FRESH-{i}'] = ({'raw_text': f'FRESH-{i}'}, 100.0 + float(i))

    prune_qr_candidates(candidates, now_mono=240.0, max_entries=128, ttl_sec=30.0)
    assert len(candidates) <= 128
    # All stale entries and entries older than 210.0 must be gone
    for key, (_, ts) in candidates.items():
        assert not key.startswith('STALE-')
        assert ts >= 210.0

    # Test max_entries cap when all entries are within TTL
    candidates.clear()
    for i in range(150):
        candidates[f'BOX-{i}'] = ({'raw_text': f'BOX-{i}'}, 500.0 + i * 0.01)
    prune_qr_candidates(candidates, now_mono=502.0, max_entries=128, ttl_sec=30.0)
    assert len(candidates) == 128
    assert 'BOX-0' not in candidates
    assert 'BOX-21' not in candidates
    assert 'BOX-22' in candidates
    assert 'BOX-149' in candidates
