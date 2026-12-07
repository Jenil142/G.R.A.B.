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

"""Unit tests for the runtime rack table (front-face approach poses from an occupancy grid)."""

import json
import math

from grab_perception.rack_export import (
    build_rack_entries,
    free_clearance_m,
    serialize_rack_table,
)
from grab_perception.semantic_fusion import DetectedRack
import numpy as np


RES = 0.05


def _grid(width_m: float = 10.0, height_m: float = 8.0) -> np.ndarray:
    """Free grid with a one-cell occupied border; origin is (-5, -4)."""
    w, h = int(width_m / RES), int(height_m / RES)
    occ = np.zeros((h, w), dtype=np.int16)
    occ[0, :] = occ[-1, :] = 100
    occ[:, 0] = occ[:, -1] = 100
    return occ


def _paint_rect(occ, cx, cy, sx, sy, value=100) -> None:
    x0 = int((cx - sx / 2 + 5.0) / RES)
    x1 = int((cx + sx / 2 + 5.0) / RES)
    y0 = int((cy - sy / 2 + 4.0) / RES)
    y1 = int((cy + sy / 2 + 4.0) / RES)
    occ[y0:y1, x0:x1] = value


def _rack(name, cx, cy, yaw=0.0) -> DetectedRack:
    return DetectedRack(
        rack_id=1, cx=cx, cy=cy, length_m=1.8, width_m=0.45, yaw_rad=yaw,
        height_m=0.85, num_posts=6, source='solid_block', name=name,
    )


def test_free_clearance_stops_at_obstacle_and_unknown() -> None:
    occ = _grid()
    _paint_rect(occ, 0.0, 2.0, 2.0, 0.1)
    wall = free_clearance_m(occ, RES, -5.0, -4.0, (0.0, 1.0), math.pi / 2, max_m=3.0)
    assert abs(wall - 0.95) < 0.1
    assert free_clearance_m(occ, RES, -5.0, -4.0, (0.0, 0.0), math.pi / 2) == 1.6
    occ[:, 120:] = -1  # unknown from x = 1.0 m
    assert abs(free_clearance_m(occ, RES, -5.0, -4.0, (0.5, 0.0), 0.0) - 0.5) < 0.1


def test_back_against_wall_gives_single_front_approach() -> None:
    occ = _grid()
    # rack against north wall: rear face 0.675 m from the wall, front toward -Y
    _paint_rect(occ, 0.0, 3.1, 1.8, 0.45)
    entries = build_rack_entries([_rack('C', 0.0, 3.1)], occ, RES, -5.0, -4.0)
    assert len(entries) == 1 and len(entries[0].approaches) == 1
    ap = entries[0].approaches[0]
    assert abs(ap.facing_rad - (-math.pi / 2)) < 1e-6
    assert abs(ap.x - 0.0) < 1e-6
    assert abs(ap.y - (3.1 - 0.225 - 0.78)) < 1e-6
    assert abs(ap.yaw - math.pi / 2) < 1e-6  # robot faces the rack


def test_free_both_sides_returns_two_candidates_best_first() -> None:
    occ = _grid()
    _paint_rect(occ, 0.0, 0.5, 1.8, 0.45)
    _paint_rect(occ, 0.0, 1.9, 1.8, 0.1)  # obstacle 1.2 m above the rack front
    entries = build_rack_entries([_rack('B', 0.0, 0.5)], occ, RES, -5.0, -4.0)
    approaches = entries[0].approaches
    assert len(approaches) == 2
    assert approaches[0].clearance_m > approaches[1].clearance_m
    assert approaches[0].facing_rad < 0  # south side is open the full 1.6 m


def test_rotated_rack_uses_rotated_normal() -> None:
    occ = _grid()
    _paint_rect(occ, 3.8, 0.0, 0.45, 1.8)  # long axis along Y, wall 0.675 m east
    entries = build_rack_entries(
        [_rack('B', 3.8, 0.0, yaw=math.pi / 2)], occ, RES, -5.0, -4.0
    )
    ap = entries[0].approaches[0]
    assert abs(abs(ap.facing_rad) - math.pi) < 1e-6  # front looks toward -X
    assert abs(ap.x - (3.8 - 0.225 - 0.78)) < 1e-6
    assert abs(ap.yaw) < 1e-6


def test_no_map_or_unnamed_racks_yield_nothing() -> None:
    assert build_rack_entries([_rack('A', 0.0, 0.0)], None, RES, 0.0, 0.0) == []
    occ = _grid()
    assert build_rack_entries([_rack('', 0.0, 0.0)], occ, RES, -5.0, -4.0) == []


def test_entries_sorted_by_name_and_serialize_round_trip() -> None:
    occ = _grid()
    racks = [_rack('B', -2.0, 0.0), _rack('A', 2.0, 0.0)]
    entries = build_rack_entries(racks, occ, RES, -5.0, -4.0)
    assert [e.name for e in entries] == ['A', 'B']
    decoded = json.loads(serialize_rack_table(entries))
    assert [d['name'] for d in decoded] == ['A', 'B']
    assert all({'x', 'y', 'yaw', 'facing_rad'} <= set(a) for d in decoded for a in d['approaches'])
