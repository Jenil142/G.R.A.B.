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

"""Multi-bay batched pick-and-place route optimizer (nearest-neighbor + 2-opt)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class BatchOrderItem:
    """Single pick-and-place box transfer order."""

    box_id: str
    pickup_rack: str
    dropoff_rack: str


@dataclass(frozen=True)
class RouteStop:
    """Single ordered stop in a batched multi-bay route."""

    action: str  # 'PICK' or 'PLACE'
    rack_id: str
    box_id: str
    bay_index: int


@dataclass(frozen=True)
class BatchedRoutePlan:
    """Optimized multi-bay route plan with naive baseline comparison."""

    stops: tuple[RouteStop, ...]
    batched_distance_m: float
    naive_distance_m: float
    saved_distance_m: float
    saved_pct: float


def _extract_xy(pose: Any) -> tuple[float, float]:
    if hasattr(pose, 'x') and hasattr(pose, 'y'):
        return (float(pose.x), float(pose.y))
    return (float(pose[0]), float(pose[1]))


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _stop_xy(
    step: tuple[str, int],
    orders: Sequence[BatchOrderItem],
    poses_xy: Mapping[str, tuple[float, float]],
) -> tuple[float, float]:
    action, idx = step
    item = orders[idx]
    rack = item.pickup_rack if action == 'PICK' else item.dropoff_rack
    return poses_xy[rack]


def _route_distance(
    start_xy: tuple[float, float],
    seq: Sequence[tuple[str, int]],
    orders: Sequence[BatchOrderItem],
    poses_xy: Mapping[str, tuple[float, float]],
) -> float:
    total = 0.0
    cur = start_xy
    for step in seq:
        nxt = _stop_xy(step, orders, poses_xy)
        total += _dist(cur, nxt)
        cur = nxt
    return total


def _is_feasible(seq: Sequence[tuple[str, int]], max_bays: int) -> bool:
    carried: set[int] = set()
    for action, idx in seq:
        if action == 'PICK':
            if idx in carried or len(carried) >= max_bays:
                return False
            carried.add(idx)
        elif action == 'PLACE':
            if idx not in carried:
                return False
            carried.remove(idx)
        else:
            return False
    return len(carried) == 0


def _build_interleaved_nn(
    start_xy: tuple[float, float],
    orders: Sequence[BatchOrderItem],
    poses_xy: Mapping[str, tuple[float, float]],
    max_bays: int,
) -> list[tuple[str, int]]:
    unpicked = set(range(len(orders)))
    onboard: set[int] = set()
    cur = start_xy
    seq: list[tuple[str, int]] = []

    while unpicked or onboard:
        candidates: list[tuple[float, int, str, int]] = []
        if len(onboard) < max_bays:
            for idx in unpicked:
                d = _dist(cur, poses_xy[orders[idx].pickup_rack])
                candidates.append((d, 1, 'PICK', idx))
        for idx in onboard:
            d = _dist(cur, poses_xy[orders[idx].dropoff_rack])
            # Prefer PLACE on exact distance tie to free an onboard bay
            candidates.append((d, 0, 'PLACE', idx))

        candidates.sort(key=lambda c: (c[0], c[1], c[3]))
        _, _, action, idx = candidates[0]
        seq.append((action, idx))
        if action == 'PICK':
            unpicked.remove(idx)
            onboard.add(idx)
            cur = poses_xy[orders[idx].pickup_rack]
        else:
            onboard.remove(idx)
            cur = poses_xy[orders[idx].dropoff_rack]
    return seq


def _build_wave_nn(
    start_xy: tuple[float, float],
    orders: Sequence[BatchOrderItem],
    poses_xy: Mapping[str, tuple[float, float]],
    max_bays: int,
) -> list[tuple[str, int]]:
    unpicked = set(range(len(orders)))
    cur = start_xy
    seq: list[tuple[str, int]] = []

    while unpicked:
        wave: list[int] = []
        while unpicked and len(wave) < max_bays:
            nxt_idx = min(
                unpicked,
                key=lambda i: (_dist(cur, poses_xy[orders[i].pickup_rack]), i),
            )
            unpicked.remove(nxt_idx)
            wave.append(nxt_idx)
            seq.append(('PICK', nxt_idx))
            cur = poses_xy[orders[nxt_idx].pickup_rack]

        pending_place = set(wave)
        while pending_place:
            nxt_idx = min(
                pending_place,
                key=lambda i: (_dist(cur, poses_xy[orders[i].dropoff_rack]), i),
            )
            pending_place.remove(nxt_idx)
            seq.append(('PLACE', nxt_idx))
            cur = poses_xy[orders[nxt_idx].dropoff_rack]
    return seq


def _two_opt_refine(
    start_xy: tuple[float, float],
    seq: list[tuple[str, int]],
    orders: Sequence[BatchOrderItem],
    poses_xy: Mapping[str, tuple[float, float]],
    max_bays: int,
    max_passes: int = 100,
) -> list[tuple[str, int]]:
    best = list(seq)
    best_dist = _route_distance(start_xy, best, orders, poses_xy)
    n = len(best)
    if n < 3:
        return best

    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                candidate = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                if not _is_feasible(candidate, max_bays):
                    continue
                cand_dist = _route_distance(start_xy, candidate, orders, poses_xy)
                if cand_dist + 1e-9 < best_dist:
                    best = candidate
                    best_dist = cand_dist
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return best


def _assign_bays(
    seq: Sequence[tuple[str, int]],
    orders: Sequence[BatchOrderItem],
    max_bays: int,
) -> tuple[RouteStop, ...]:
    free_bays = list(range(1, max_bays + 1))
    in_bay: dict[int, int] = {}
    stops: list[RouteStop] = []

    for action, idx in seq:
        item = orders[idx]
        if action == 'PICK':
            bay = free_bays.pop(0)
            in_bay[idx] = bay
            stops.append(
                RouteStop(
                    action='PICK',
                    rack_id=item.pickup_rack,
                    box_id=item.box_id,
                    bay_index=bay,
                )
            )
        else:
            bay = in_bay.pop(idx)
            free_bays.append(bay)
            free_bays.sort()
            stops.append(
                RouteStop(
                    action='PLACE',
                    rack_id=item.dropoff_rack,
                    box_id=item.box_id,
                    bay_index=bay,
                )
            )
    return tuple(stops)


def plan_batched_route(
    start_xy: tuple[float, float],
    rack_poses: Mapping[str, Any],
    orders: Sequence[BatchOrderItem],
    max_bays: int = 4,
) -> BatchedRoutePlan:
    """Plan a capacity-constrained multi-bay route using nearest-neighbor + 2-opt.

    Compares the optimized batched distance against naive one-by-one pick-then-place.
    """
    if max_bays < 1:
        raise ValueError(f'max_bays must be >= 1, got {max_bays}')
    if not orders:
        return BatchedRoutePlan(
            stops=(),
            batched_distance_m=0.0,
            naive_distance_m=0.0,
            saved_distance_m=0.0,
            saved_pct=0.0,
        )

    start = _extract_xy(start_xy)
    poses_xy: dict[str, tuple[float, float]] = {
        str(k): _extract_xy(v) for k, v in rack_poses.items()
    }
    for item in orders:
        if item.pickup_rack not in poses_xy:
            raise KeyError(f'Unknown pickup_rack {item.pickup_rack!r}')
        if item.dropoff_rack not in poses_xy:
            raise KeyError(f'Unknown dropoff_rack {item.dropoff_rack!r}')

    naive_seq: list[tuple[str, int]] = []
    for idx in range(len(orders)):
        naive_seq.append(('PICK', idx))
        naive_seq.append(('PLACE', idx))
    naive_dist = _route_distance(start, naive_seq, orders, poses_xy)

    cand_interleaved = _two_opt_refine(
        start,
        _build_interleaved_nn(start, orders, poses_xy, max_bays),
        orders,
        poses_xy,
        max_bays,
    )
    cand_wave = _two_opt_refine(
        start,
        _build_wave_nn(start, orders, poses_xy, max_bays),
        orders,
        poses_xy,
        max_bays,
    )

    dist_interleaved = _route_distance(start, cand_interleaved, orders, poses_xy)
    dist_wave = _route_distance(start, cand_wave, orders, poses_xy)
    if dist_wave + 1e-9 < dist_interleaved:
        best_seq, best_dist = cand_wave, dist_wave
    else:
        best_seq, best_dist = cand_interleaved, dist_interleaved

    if naive_dist + 1e-9 < best_dist:
        best_seq, best_dist = naive_seq, naive_dist

    stops = _assign_bays(best_seq, orders, max_bays)
    saved_m = max(0.0, naive_dist - best_dist)
    saved_pct = (saved_m / naive_dist * 100.0) if naive_dist > 1e-9 else 0.0

    return BatchedRoutePlan(
        stops=stops,
        batched_distance_m=best_dist,
        naive_distance_m=naive_dist,
        saved_distance_m=saved_m,
        saved_pct=saved_pct,
    )


def format_route_summary(plan: BatchedRoutePlan) -> str:
    """Format a compact route comparison summary for terminal or RViz status logs."""
    return (
        f'Naive: {plan.naive_distance_m:.2f} m | '
        f'Batched: {plan.batched_distance_m:.2f} m '
        f'({plan.saved_pct:.1f}% saved)'
    )
