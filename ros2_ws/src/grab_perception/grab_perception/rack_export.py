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

"""Runtime rack table: named racks with front-face approach poses derived from the SLAM map.

A rack's front is the long side with free floor in front of it. Both long sides are
measured on the occupancy grid; sides with less than ``min_clearance_m`` of known free
floor are dropped (the robot cannot park there). Remaining sides are ordered by clearance
so the mission layer can try the best side first and the other one as a fallback.
"""

from dataclasses import dataclass
import json
import math

import numpy as np

from grab_perception.semantic_fusion import DetectedRack


OCCUPIED_THRESHOLD = 50


@dataclass(frozen=True)
class Approach:
    """One reachable side of a rack: robot parking pose facing the rack."""

    x: float
    y: float
    yaw: float
    facing_rad: float
    clearance_m: float


@dataclass(frozen=True)
class RackEntry:
    """Named rack with centroid and ordered approach candidates (best first)."""

    name: str
    cx: float
    cy: float
    yaw_rad: float
    length_m: float
    width_m: float
    approaches: tuple[Approach, ...]


def free_clearance_m(
    occ: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    start_xy: tuple[float, float],
    direction_rad: float,
    max_m: float = 1.6,
) -> float:
    """Distance from start_xy along direction until the first non-free grid cell.

    Unknown cells (-1) count as blocked: floor behind a rack is never observed by LiDAR.
    """
    height, width = occ.shape
    dx, dy = math.cos(direction_rad), math.sin(direction_rad)
    step = resolution * 0.5
    dist = 0.0
    while dist < max_m:
        gx = int(math.floor((start_xy[0] + dx * dist - origin_x) / resolution))
        gy = int(math.floor((start_xy[1] + dy * dist - origin_y) / resolution))
        if gx < 0 or gy < 0 or gx >= width or gy >= height:
            return dist
        value = int(occ[gy, gx])
        if value < 0 or value >= OCCUPIED_THRESHOLD:
            return dist
        dist += step
    return max_m


def _side_clearance(
    occ: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    rack: DetectedRack,
    normal_rad: float,
    max_m: float,
) -> float:
    """Minimum clearance over three rays spaced along the rack long axis."""
    ax, ay = math.cos(rack.yaw_rad), math.sin(rack.yaw_rad)
    nx, ny = math.cos(normal_rad), math.sin(normal_rad)
    edge = 0.5 * rack.width_m + 0.06
    values = []
    for offset in (-0.3 * rack.length_m, 0.0, 0.3 * rack.length_m):
        start = (
            rack.cx + ax * offset + nx * edge,
            rack.cy + ay * offset + ny * edge,
        )
        values.append(
            free_clearance_m(occ, resolution, origin_x, origin_y, start, normal_rad, max_m)
        )
    return min(values) + 0.06


def build_rack_entries(
    racks: list[DetectedRack],
    occ: np.ndarray | None,
    resolution: float,
    origin_x: float,
    origin_y: float,
    approach_m: float = 0.78,
    min_clearance_m: float = 0.90,
    max_clearance_m: float = 1.6,
) -> list[RackEntry]:
    """Return named racks sorted by name with approach candidates ordered by clearance.

    approach_m is the distance from the rack front face to the robot base_footprint.
    When occ is None (no map yet) the entry list is empty: poses cannot be justified.
    """
    if occ is None:
        return []
    entries: list[RackEntry] = []
    for rack in sorted((r for r in racks if r.name), key=lambda r: (len(r.name), r.name)):
        candidates: list[Approach] = []
        for sign in (1.0, -1.0):
            normal = rack.yaw_rad + sign * 0.5 * math.pi
            clearance = _side_clearance(
                occ, resolution, origin_x, origin_y, rack, normal, max_clearance_m
            )
            if clearance < min_clearance_m:
                continue
            reach = 0.5 * rack.width_m + approach_m
            candidates.append(Approach(
                x=rack.cx + math.cos(normal) * reach,
                y=rack.cy + math.sin(normal) * reach,
                yaw=math.atan2(math.sin(normal + math.pi), math.cos(normal + math.pi)),
                facing_rad=math.atan2(math.sin(normal), math.cos(normal)),
                clearance_m=clearance,
            ))
        candidates.sort(key=lambda a: -a.clearance_m)
        entries.append(RackEntry(
            name=rack.name, cx=rack.cx, cy=rack.cy, yaw_rad=rack.yaw_rad,
            length_m=rack.length_m, width_m=rack.width_m, approaches=tuple(candidates),
        ))
    return entries


def serialize_rack_table(entries: list[RackEntry]) -> str:
    """JSON array published on /grab/rack_table (name, centroid, approaches best first)."""
    return json.dumps([
        {
            'name': e.name,
            'cx': round(e.cx, 4),
            'cy': round(e.cy, 4),
            'yaw_rad': round(e.yaw_rad, 4),
            'length_m': round(e.length_m, 4),
            'width_m': round(e.width_m, 4),
            'approaches': [
                {
                    'x': round(a.x, 4),
                    'y': round(a.y, 4),
                    'yaw': round(a.yaw, 4),
                    'facing_rad': round(a.facing_rad, 4),
                    'clearance_m': round(a.clearance_m, 3),
                }
                for a in e.approaches
            ],
        }
        for e in entries
    ])
