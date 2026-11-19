#!/usr/bin/env python3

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

"""
Generate the Nav2 keepout mask for the warehouse_playground SLAM map.

The 2D LiDAR scan plane (Z = 0.234 m) only sees rack legs, misses the 0.34 m
shelf, and misses 0.14 m pallets, while the robot mast is 0.66 m tall. This
tool rasterizes those obstacles into a mask with the same grid as the SLAM
map so Nav2 KeepoutFilter can forbid them.

Mask convention (nav2_map_server trinary mode): pixel 0 is keepout and is
published as occupancy 100, pixel 254 is free and is published as 0.
"""

import argparse
import dataclasses
import os
import sys

import numpy as np
from PIL import Image
import yaml

KEEPOUT_PIXEL = 0
FREE_PIXEL = 254

RACK_INFLATION_M = 0.20
PROP_INFLATION_M = 0.20

# World-frame props that are not in the manifest: (name, cx, cy, size_x, size_y).
# Mirrors grab_simulation/scripts/generate_warehouse_playground.py.
PROPS = (
    ('staging_pallet_1', 5.4, -1.6, 1.0, 0.8),
    ('staging_pallet_2', 5.4, 1.6, 1.0, 0.8),
    ('safety_cone_1', 5.2, -3.2, 0.28, 0.28),
    ('safety_cone_2', 5.2, 3.2, 0.28, 0.28),
    ('charging_dock', -6.25, 0.0, 0.34, 0.60),
)


@dataclasses.dataclass(frozen=True)
class Rect:
    """Axis aligned rectangle in the map frame (meters)."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def inflated(self, margin: float) -> 'Rect':
        """Return this rectangle grown by margin on every side."""
        return Rect(self.name, self.x_min - margin, self.x_max + margin,
                    self.y_min - margin, self.y_max + margin)


@dataclasses.dataclass(frozen=True)
class GridSpec:
    """Occupancy grid geometry loaded from a map_server yaml."""

    resolution: float
    origin_x: float
    origin_y: float
    width: int
    height: int


def load_grid_spec(slam_yaml_path: str) -> GridSpec:
    """Read resolution, origin, and pixel size of the SLAM map."""
    with open(slam_yaml_path, 'r') as f:
        meta = yaml.safe_load(f)
    image_path = os.path.join(os.path.dirname(slam_yaml_path), meta['image'])
    with Image.open(image_path) as img:
        width, height = img.size
    return GridSpec(float(meta['resolution']), float(meta['origin'][0]),
                    float(meta['origin'][1]), width, height)


def rects_in_map_frame(manifest_path: str, offset: tuple) -> tuple:
    """Return (racks, props) rectangles shifted from world to map frame."""
    with open(manifest_path, 'r') as f:
        manifest = yaml.safe_load(f)
    dx, dy = offset

    def rect(name, cx, cy, sx, sy):
        return Rect(name, cx + dx - sx / 2.0, cx + dx + sx / 2.0,
                    cy + dy - sy / 2.0, cy + dy + sy / 2.0)

    racks = []
    for rack in manifest['racks']:
        cx, cy = rack['center_pose'][0], rack['center_pose'][1]
        sx, sy = rack['dimensions'][0], rack['dimensions'][1]
        racks.append(rect(rack['name'], cx, cy, sx, sy))
    props = [rect(*prop) for prop in PROPS]
    return racks, props


def rasterize(grid: GridSpec, rects: list) -> np.ndarray:
    """Return a (height, width) uint8 mask, row 0 at max y, keepout inside rects."""
    cols = grid.origin_x + (np.arange(grid.width) + 0.5) * grid.resolution
    rows_y = grid.origin_y + (grid.height - 1 - np.arange(grid.height) + 0.5) * grid.resolution
    mask = np.full((grid.height, grid.width), FREE_PIXEL, dtype=np.uint8)
    for r in rects:
        in_x = (cols >= r.x_min) & (cols <= r.x_max)
        in_y = (rows_y >= r.y_min) & (rows_y <= r.y_max)
        mask[np.ix_(in_y, in_x)] = KEEPOUT_PIXEL
    return mask


def write_mask(mask: np.ndarray, grid: GridSpec, prefix: str) -> tuple:
    """Write prefix.pgm and prefix.yaml, return the two paths."""
    pgm_path = prefix + '.pgm'
    yaml_path = prefix + '.yaml'
    Image.fromarray(mask, mode='L').save(pgm_path)
    meta = (
        f'image: {os.path.basename(pgm_path)}\n'
        'mode: trinary\n'
        f'resolution: {grid.resolution:.3f}\n'
        f'origin: [{grid.origin_x}, {grid.origin_y}, 0]\n'
        'negate: 0\n'
        'occupied_thresh: 0.65\n'
        'free_thresh: 0.196\n'
    )
    with open(yaml_path, 'w') as f:
        f.write(meta)
    return pgm_path, yaml_path


def parse_args(argv) -> argparse.Namespace:
    """Parse command line arguments."""
    here = os.path.dirname(os.path.abspath(__file__))
    maps_dir = os.path.join(here, '..', 'maps')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('manifest', help='warehouse_playground_manifest.yaml path')
    parser.add_argument('--slam-map', default=os.path.join(maps_dir, 'slam_generated_map.yaml'),
                        help='SLAM map yaml supplying origin, size, and resolution')
    parser.add_argument('--output-prefix',
                        default=os.path.join(maps_dir, 'slam_generated_map_keepout'),
                        help='output path without extension')
    parser.add_argument('--world-to-map-offset', nargs=2, type=float, default=(4.5, 0.0),
                        metavar=('X', 'Y'), help='map = world + offset (meters)')
    parser.add_argument('--rack-inflation', type=float, default=RACK_INFLATION_M)
    parser.add_argument('--prop-inflation', type=float, default=PROP_INFLATION_M)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Generate the keepout mask and report keepout coverage."""
    args = parse_args(argv)
    grid = load_grid_spec(args.slam_map)
    racks, props = rects_in_map_frame(args.manifest, tuple(args.world_to_map_offset))
    rects = [r.inflated(args.rack_inflation) for r in racks]
    rects += [p.inflated(args.prop_inflation) for p in props]
    mask = rasterize(grid, rects)
    pgm_path, yaml_path = write_mask(mask, grid, os.path.abspath(args.output_prefix))
    keepout = int(np.count_nonzero(mask == KEEPOUT_PIXEL))
    print(f'wrote {pgm_path} and {yaml_path}: {len(racks)} racks, {len(props)} props, '
          f'{keepout}/{mask.size} keepout cells')
    return 0


if __name__ == '__main__':
    sys.exit(main())
