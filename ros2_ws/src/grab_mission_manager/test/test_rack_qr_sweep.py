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

"""Unit tests for modular rack QR sweep skill."""

import math

from grab_manipulation.kinematics import ManipulatorGeometry
from grab_mission_manager.rack_qr_sweep import (
    execute_rack_qr_sweep,
    generate_sweep_plan,
    lift_for_camera_z,
    nearest_forward_mast_base,
    qr_matches_target,
)


def test_generate_sweep_plan_clamps_lift_and_orders_levels() -> None:
    """Generate shelf-by-shelf sweep poses clamped to URDF lift limits."""
    geom = ManipulatorGeometry()
    plan = generate_sweep_plan(
        geom,
        shelf_heights_m=(0.41, 0.56),
        mast_angles_rad=(0.0, -0.45, 0.45),
    )
    assert len(plan) == 6
    assert plan[0].shelf_index == 1
    assert plan[3].shelf_index == 2
    assert abs(plan[0].lift_m - lift_for_camera_z(geom, 0.41)) < 1e-6
    assert abs(plan[3].lift_m - lift_for_camera_z(geom, 0.56)) < 1e-6
    assert plan[0].lift_m < plan[3].lift_m


def test_qr_matches_target_variants() -> None:
    """Match exact normalized IDs and pipe-delimited prefixes."""
    assert qr_matches_target('BOX-C-005', 'box-c-005')
    assert qr_matches_target('GRAB-BOX-028|RACK_C|L2|S1', 'GRAB-BOX-028')
    assert not qr_matches_target('BOX-C-006', 'BOX-C-005')
    assert not qr_matches_target('', 'BOX-C-005')


def test_nearest_forward_mast_base() -> None:
    """Round continuous mast angle to nearest 2*pi multiple."""
    assert abs(nearest_forward_mast_base(0.1) - 0.0) < 1e-9
    assert abs(nearest_forward_mast_base(2.0 * math.pi - 0.2) - 2.0 * math.pi) < 1e-9


def test_sweep_stops_immediately_on_match_and_returns_mast_forward() -> None:
    """Stop sweep as soon as target box is decoded and record all scanned IDs."""
    geom = ManipulatorGeometry()
    moves: list[tuple[float, float, float]] = []
    clock = [0.0]

    def fake_move(mast: float, lift: float, dur: float) -> bool:
        moves.append((mast, lift, dur))
        clock[0] += 0.5
        return True

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_candidates(_since: float) -> list[dict]:
        # Step 1 (L1, mast=0): sees BOX-C-006
        if len(moves) == 1:
            return [{
                'raw_text': 'BOX-C-006',
                'lateral_offset_m': -0.15,
                'vertical_offset_m': 0.01,
                'distance_m': 0.72,
            }]
        # Step 2 (L1, mast=-0.45): sees target BOX-C-005
        if len(moves) == 2:
            return [{
                'raw_text': 'BOX-C-005',
                'lateral_offset_m': 0.05,
                'vertical_offset_m': -0.02,
                'distance_m': 0.70,
            }]
        return []

    result = execute_rack_qr_sweep(
        rack_name='C',
        target_box_id='BOX-C-005',
        geom=geom,
        base_mast_rad=0.0,
        move_manipulator=fake_move,
        get_fresh_candidates=fake_candidates,
        shelf_heights_m=(0.41, 0.56),
        mast_angles_rad=(0.0, -0.45, 0.45),
        dwell_sec=0.3,
        poll_period_sec=0.1,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
    )

    assert result.found is True
    assert result.status == 'FOUND'
    assert result.steps_executed == 2
    assert result.scanned_qrs == ('BOX-C-006', 'BOX-C-005')
    assert result.matched_record is not None
    assert result.matched_record.qr_id == 'BOX-C-005'
    assert abs(result.matched_record.mast_offset_rad - (-0.45)) < 1e-6
    assert result.matched_record.base_xyz is not None
    # Final move returned mast to forward (0.0) at the matched lift height
    assert len(moves) == 3
    assert abs(moves[-1][0] - 0.0) < 1e-6
    assert abs(moves[-1][1] - result.matched_record.lift_m) < 1e-6


def test_sweep_reports_not_found_after_full_pass() -> None:
    """Complete all shelf/mast poses and return NOT_FOUND when target is absent."""
    geom = ManipulatorGeometry()
    moves: list[tuple[float, float, float]] = []
    clock = [0.0]

    def fake_move(mast: float, lift: float, dur: float) -> bool:
        moves.append((mast, lift, dur))
        clock[0] += 0.5
        return True

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_candidates(_since: float) -> list[dict]:
        if len(moves) == 1:
            return [{'raw_text': 'BOX-A-001', 'lateral_offset_m': 0.0,
                     'vertical_offset_m': 0.0, 'distance_m': 0.7}]
        return []

    result = execute_rack_qr_sweep(
        rack_name='A',
        target_box_id='BOX-C-005',
        geom=geom,
        base_mast_rad=0.0,
        move_manipulator=fake_move,
        get_fresh_candidates=fake_candidates,
        shelf_heights_m=(0.41, 0.56),
        mast_angles_rad=(0.0, -0.45, 0.45),
        dwell_sec=0.2,
        poll_period_sec=0.1,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
    )

    assert result.found is False
    assert result.status == 'NOT_FOUND'
    assert result.steps_executed == 6
    assert result.scanned_qrs == ('BOX-A-001',)
    # Returned mast to 0.0 and lift to 0.0 after full pass
    assert len(moves) == 7
    assert abs(moves[-1][0] - 0.0) < 1e-6
    assert abs(moves[-1][1] - 0.0) < 1e-6


def test_qr_matches_target_rejects_invalid_and_sweep_ignores_invalid() -> None:
    """Reject valid=False in qr_matches_target and during sweep candidate filtering."""
    assert qr_matches_target('BOX-C-005', 'BOX-C-005', valid=False) is False
    assert qr_matches_target('BOX-C-005', 'BOX-C-005', valid=True) is True

    geom = ManipulatorGeometry()
    clock = [0.0]

    def fake_move(_mast: float, _lift: float, _dur: float) -> bool:
        clock[0] += 0.5
        return True

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_candidates(_since: float) -> list[dict]:
        return [{
            'raw_text': 'BOX-C-005',
            'valid': False,
            'lateral_offset_m': 0.0,
            'vertical_offset_m': 0.0,
            'distance_m': 0.7,
        }]

    result = execute_rack_qr_sweep(
        rack_name='C',
        target_box_id='BOX-C-005',
        geom=geom,
        base_mast_rad=0.0,
        move_manipulator=fake_move,
        get_fresh_candidates=fake_candidates,
        shelf_heights_m=(0.41,),
        mast_angles_rad=(0.0,),
        dwell_sec=0.1,
        poll_period_sec=0.05,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
    )
    assert result.found is False
    assert result.status == 'NOT_FOUND'
    assert result.scanned_qrs == ()


def test_sweep_aborts_with_move_failed_instead_of_not_found() -> None:
    """Abort sweep immediately with MOVE_FAILED when manipulator move fails."""
    geom = ManipulatorGeometry()
    calls = [0]
    clock = [0.0]

    def failing_move(_mast: float, _lift: float, _dur: float) -> bool:
        calls[0] += 1
        clock[0] += 0.5
        return calls[0] != 2

    result = execute_rack_qr_sweep(
        rack_name='C',
        target_box_id='BOX-C-005',
        geom=geom,
        base_mast_rad=0.0,
        move_manipulator=failing_move,
        get_fresh_candidates=lambda _s: [],
        shelf_heights_m=(0.41, 0.56),
        mast_angles_rad=(0.0, -0.45, 0.45),
        dwell_sec=0.1,
        poll_period_sec=0.05,
        sleep_fn=lambda dt: clock.__setitem__(0, clock[0] + dt),
        now_fn=lambda: clock[0],
    )
    assert result.found is False
    assert result.status == 'MOVE_FAILED'
    assert result.move_failed is True
    assert result.reason == 'manipulator_move_failed'
    assert result.steps_executed == 2
    assert calls[0] == 2


def test_sweep_records_restore_failure() -> None:
    """Record restore_failed=True when final home/forward restore move fails."""
    geom = ManipulatorGeometry()
    calls = [0]
    clock = [0.0]

    def restore_failing_move(_mast: float, _lift: float, _dur: float) -> bool:
        calls[0] += 1
        clock[0] += 0.5
        # 2 sweep poses succeed, 3rd call (final restore) fails
        return calls[0] <= 2

    result = execute_rack_qr_sweep(
        rack_name='A',
        target_box_id='BOX-MISSING',
        geom=geom,
        base_mast_rad=0.0,
        move_manipulator=restore_failing_move,
        get_fresh_candidates=lambda _s: [],
        shelf_heights_m=(0.41,),
        mast_angles_rad=(0.0, -0.45),
        dwell_sec=0.1,
        poll_period_sec=0.05,
        sleep_fn=lambda dt: clock.__setitem__(0, clock[0] + dt),
        now_fn=lambda: clock[0],
    )
    assert result.status == 'NOT_FOUND'
    assert result.move_failed is False
    assert result.restore_failed is True
