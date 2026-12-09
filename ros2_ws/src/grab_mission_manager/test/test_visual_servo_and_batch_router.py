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

"""Unit tests for visual-servoing QR alignment and multi-bay batched route optimizer."""

import math
import threading
import time

from grab_manipulation.kinematics import ManipulatorGeometry
from grab_mission_manager.batch_route_planner import (
    BatchedRoutePlan,
    BatchOrderItem,
    format_route_summary,
    plan_batched_route,
)
from grab_mission_manager.unknown_warehouse_coordinator import (
    UnknownWarehouseCoordinatorNode,
)
from grab_mission_manager.visual_servo import (
    compute_qr_alignment_deltas,
    extract_qr_center_px,
    VisualServoConfig,
)
import pytest


# ---------------------------------------------------------------------------
# Visual-servoing QR micro-alignment tests
# ---------------------------------------------------------------------------


def test_visual_servo_converged_within_tolerance() -> None:
    """QR near image center within pixel_tol_x/y reports converged with zero deltas."""
    cfg = VisualServoConfig()
    res = compute_qr_alignment_deltas(
        bbox_cx=640.0 + 10.0, bbox_cy=360.0 - 12.0, dist_m=0.25, cfg=cfg
    )
    assert res.converged is True
    assert res.delta_mast_rad == 0.0
    assert res.delta_lift_m == 0.0
    assert res.err_px_x == pytest.approx(10.0, abs=1e-6)
    assert res.err_px_y == pytest.approx(-12.0, abs=1e-6)


def test_visual_servo_sign_conventions_four_quadrants() -> None:
    """Verify signed mast yaw and lift height directions for left/right/up/down."""
    cfg = VisualServoConfig(gain=0.8)

    # QR right of center -> rotate mast right (negative yaw around +Z up)
    res_right = compute_qr_alignment_deltas(740.0, 360.0, 0.30, cfg)
    assert res_right.converged is False
    assert res_right.delta_mast_rad < 0.0
    assert res_right.delta_lift_m == pytest.approx(0.0, abs=1e-9)

    # QR left of center -> rotate mast left (positive yaw)
    res_left = compute_qr_alignment_deltas(540.0, 360.0, 0.30, cfg)
    assert res_left.converged is False
    assert res_left.delta_mast_rad > 0.0
    assert res_left.delta_mast_rad == pytest.approx(-res_right.delta_mast_rad, abs=1e-9)

    # QR above center (smaller v) -> raise lift (+delta_lift_m)
    res_up = compute_qr_alignment_deltas(640.0, 260.0, 0.30, cfg)
    assert res_up.converged is False
    assert res_up.delta_lift_m > 0.0
    assert res_up.delta_mast_rad == pytest.approx(0.0, abs=1e-9)

    # QR below center (larger v) -> lower lift (-delta_lift_m)
    res_down = compute_qr_alignment_deltas(640.0, 460.0, 0.30, cfg)
    assert res_down.converged is False
    assert res_down.delta_lift_m < 0.0
    assert res_down.delta_lift_m == pytest.approx(-res_up.delta_lift_m, abs=1e-9)


def test_visual_servo_step_clamping() -> None:
    """Large pixel errors are strictly clamped to max_mast_step_rad and max_lift_step_m."""
    cfg = VisualServoConfig(
        max_mast_step_rad=0.15,
        max_lift_step_m=0.05,
        gain=1.0,
    )
    res = compute_qr_alignment_deltas(bbox_cx=1280.0, bbox_cy=0.0, dist_m=1.0, cfg=cfg)
    assert res.converged is False
    assert res.delta_mast_rad == pytest.approx(-0.15, abs=1e-9)
    assert res.delta_lift_m == pytest.approx(0.05, abs=1e-9)

    res_opp = compute_qr_alignment_deltas(bbox_cx=0.0, bbox_cy=720.0, dist_m=1.0, cfg=cfg)
    assert res_opp.delta_mast_rad == pytest.approx(0.15, abs=1e-9)
    assert res_opp.delta_lift_m == pytest.approx(-0.05, abs=1e-9)


def test_extract_qr_center_px_variants() -> None:
    """extract_qr_center_px handles center_px list, bbox_cx/cy keys, and missing coords."""
    assert extract_qr_center_px({'center_px': [640.5, 355.2]}) == (640.5, 355.2)
    assert extract_qr_center_px({'bbox_cx': 500, 'bbox_cy': 300}) == (500.0, 300.0)
    assert extract_qr_center_px({'raw_text': 'BOX-A001'}) is None
    assert extract_qr_center_px({'center_px': [float('nan'), 300.0]}) is None


# ---------------------------------------------------------------------------
# Multi-bay batched route optimizer tests
# ---------------------------------------------------------------------------


def _assert_valid_batched_plan(
    plan: BatchedRoutePlan,
    orders: list[BatchOrderItem],
    max_bays: int,
) -> None:
    """Verify bay capacity, pick-before-place ordering, and bay consistency."""
    assert len(plan.stops) == 2 * len(orders)
    order_by_box = {o.box_id: o for o in orders}
    carried: dict[str, int] = {}
    used_bays: set[int] = set()
    completed: set[str] = set()

    for stop in plan.stops:
        assert stop.action in ('PICK', 'PLACE')
        assert 1 <= stop.bay_index <= max_bays
        item = order_by_box[stop.box_id]

        if stop.action == 'PICK':
            assert stop.rack_id == item.pickup_rack
            assert stop.box_id not in carried
            assert stop.box_id not in completed
            assert stop.bay_index not in used_bays
            carried[stop.box_id] = stop.bay_index
            used_bays.add(stop.bay_index)
        else:
            assert stop.rack_id == item.dropoff_rack
            assert stop.box_id in carried
            assert carried[stop.box_id] == stop.bay_index
            del carried[stop.box_id]
            used_bays.remove(stop.bay_index)
            completed.add(stop.box_id)

        assert 0 <= len(carried) <= max_bays

    assert len(carried) == 0
    assert completed == set(order_by_box.keys())
    assert plan.saved_distance_m == pytest.approx(
        plan.naive_distance_m - plan.batched_distance_m, abs=1e-6
    )


def _warehouse_rack_poses() -> dict[str, tuple[float, float]]:
    return {
        'A': (0.0, 4.0),
        'B': (0.5, 4.2),
        'C': (1.0, 4.0),
        'D': (6.0, 4.0),
        'E': (6.5, 4.2),
        'F': (7.0, 4.0),
    }


def test_batch_route_2_items_saves_distance() -> None:
    """2-item batch from pickup cluster to dropoff cluster beats naive one-by-one."""
    poses = _warehouse_rack_poses()
    orders = [
        BatchOrderItem('BOX-001', 'A', 'D'),
        BatchOrderItem('BOX-002', 'B', 'E'),
    ]
    plan = plan_batched_route((0.0, 0.0), poses, orders, max_bays=4)
    _assert_valid_batched_plan(plan, orders, max_bays=4)
    assert plan.batched_distance_m < plan.naive_distance_m
    assert plan.saved_pct > 15.0


def test_batch_route_4_items_full_onboard_capacity() -> None:
    """4-item batch utilizes all 4 onboard bays and substantially beats naive routing."""
    poses = _warehouse_rack_poses()
    orders = [
        BatchOrderItem('BOX-001', 'A', 'D'),
        BatchOrderItem('BOX-002', 'B', 'E'),
        BatchOrderItem('BOX-003', 'C', 'F'),
        BatchOrderItem('BOX-004', 'A', 'E'),
    ]
    plan = plan_batched_route((0.0, 0.0), poses, orders, max_bays=4)
    _assert_valid_batched_plan(plan, orders, max_bays=4)
    assert plan.batched_distance_m < plan.naive_distance_m
    assert plan.saved_pct > 40.0


def test_batch_route_6_items_multi_wave_exceeds_capacity() -> None:
    """6-item order exceeds 4-bay capacity -> multi-wave batching with valid occupancy."""
    poses = _warehouse_rack_poses()
    orders = [
        BatchOrderItem('BOX-001', 'A', 'D'),
        BatchOrderItem('BOX-002', 'B', 'E'),
        BatchOrderItem('BOX-003', 'C', 'F'),
        BatchOrderItem('BOX-004', 'A', 'F'),
        BatchOrderItem('BOX-005', 'B', 'D'),
        BatchOrderItem('BOX-006', 'C', 'E'),
    ]
    plan = plan_batched_route((0.0, 0.0), poses, orders, max_bays=4)
    _assert_valid_batched_plan(plan, orders, max_bays=4)
    assert plan.batched_distance_m < plan.naive_distance_m
    assert plan.saved_pct > 40.0


def test_format_route_summary_and_empty_orders() -> None:
    """Verify summary formatting string and empty-order edge case."""
    sample = BatchedRoutePlan(
        stops=(),
        batched_distance_m=8.80,
        naive_distance_m=14.20,
        saved_distance_m=5.40,
        saved_pct=38.028,
    )
    assert format_route_summary(sample) == 'Naive: 14.20 m | Batched: 8.80 m (38.0% saved)'

    empty = plan_batched_route((0.0, 0.0), _warehouse_rack_poses(), [], max_bays=4)
    assert empty.stops == ()
    assert empty.batched_distance_m == 0.0
    assert empty.naive_distance_m == 0.0


# ---------------------------------------------------------------------------
# Coordinator helper unit tests (no live ROS graph required)
# ---------------------------------------------------------------------------


class _DummyLogger:
    def info(self, _msg: str) -> None:
        pass

    def warning(self, _msg: str) -> None:
        pass


def test_coordinator_travel_lift_safety_and_pick_verify_helpers() -> None:
    """Verify _ensure_travel_lift_height lowers high carriage and _is_qr_still_on_shelf."""
    node = object.__new__(UnknownWarehouseCoordinatorNode)
    node._geom = ManipulatorGeometry()
    node._lock = threading.Lock()
    node._epoch = 1
    node._joint_pos = {
        'mast_rotation_joint': 0.0,
        'lift_joint': 0.45,  # High 92 cm mast carriage
        'suction_slide_joint': 0.0,
    }
    node.travel_lift_max_z_m = 0.38
    node.visual_pick_verify_min_dist_m = 0.15
    node._qr_candidates = {}
    node.get_logger = lambda: _DummyLogger()

    moves: list[tuple[float, float, float, float, int]] = []

    def fake_move(mast: float, lift: float, slide: float, dur: float, epoch: int) -> bool:
        moves.append((mast, lift, slide, dur, epoch))
        node._joint_pos['lift_joint'] = lift
        return True

    node._move_manipulator_sync = fake_move

    # Carriage above 0.38 m -> must lower to lift_from_tcp_z(0.38)
    assert node._ensure_travel_lift_height(epoch=1) is True
    assert len(moves) == 1
    expected_lift = node._geom.lift_from_tcp_z(0.38)
    assert moves[0][1] == pytest.approx(expected_lift, abs=1e-6)

    # Already at travel height -> no second move
    assert node._ensure_travel_lift_height(epoch=1) is True
    assert len(moves) == 1

    # Pick verification: fresh QR at shelf distance (>= 0.15 m) -> still on shelf
    now = time.monotonic()
    node._qr_candidates['BOX-A001'] = (
        {'raw_text': 'BOX-A001', 'valid': True, 'distance_m': 0.24},
        now + 0.1,
    )
    still_on, dist = node._is_qr_still_on_shelf('BOX-A001', since_mono=now)
    assert still_on is True
    assert dist == pytest.approx(0.24, abs=1e-6)

    # Stale detection before verify_since -> not on shelf
    still_on_stale, _ = node._is_qr_still_on_shelf('BOX-A001', since_mono=now + 0.5)
    assert still_on_stale is False
