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

"""Unit tests for camera + LiDAR semantic obstacle fusion and keepout export."""

import math
import os

import cv2
from grab_perception.semantic_fusion import (
    CameraIntrinsics,
    FREE_PIXEL,
    fuse_rack_with_lidar,
    KEEPOUT_PIXEL,
    project_ground_bbox_to_map,
    SemanticObstacleGrid,
    VisualDetection,
    WarehouseColorDetector,
)
import numpy as np
from PIL import Image
import yaml


def _default_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(fx=530.47, fy=530.47, cx=320.0, cy=240.0, width=640, height=480)


def _optical_from_base() -> np.ndarray:
    """Return T_base_from_cam for a forward-facing camera at (0.14, 0, 0.30) m."""
    # Camera optical frame: +Z forward (+X base), +X right (-Y base), +Y down (-Z base).
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.array([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)
    mat[:3, 3] = [0.14, 0.0, 0.30]
    return mat


def test_warehouse_color_detector_separates_rack_and_pallet() -> None:
    """Verify synthetic rack (blue+orange) and floor pallet (wood) are detected cleanly."""
    img = np.full((480, 640, 3), (180, 180, 180), dtype=np.uint8)
    # Industrial rack: blue uprights + orange horizontal beam above horizon.
    cv2.rectangle(img, (120, 100), (145, 310), (165, 85, 45), -1)
    cv2.rectangle(img, (320, 100), (345, 310), (165, 85, 45), -1)
    cv2.rectangle(img, (145, 190), (320, 215), (20, 115, 240), -1)
    # Wooden pallet strictly below horizon.
    cv2.rectangle(img, (420, 330), (580, 390), (80, 130, 175), -1)

    detector = WarehouseColorDetector()
    dets = detector.detect(img)
    labels = {d.label for d in dets}
    assert 'rack' in labels
    assert 'pallet' in labels


def test_warehouse_color_detector_ignores_painted_floor_markings() -> None:
    """Verify blue home-zone borders and yellow aisle stripes below horizon are ignored."""
    img = np.full((480, 640, 3), (180, 180, 180), dtype=np.uint8)
    # Blue home-zone floor border below horizon (BGR for RGB 0.14, 0.46, 0.88).
    cv2.rectangle(img, (80, 290), (560, 340), (224, 117, 36), -1)
    # Yellow aisle centerline stripe below horizon (BGR for RGB 0.96, 0.80, 0.10).
    cv2.rectangle(img, (290, 260), (350, 460), (26, 204, 245), -1)

    dets = WarehouseColorDetector().detect(img)
    assert dets == []


def test_fuse_rack_with_lidar_rejects_far_wall_and_extrudes_footprint() -> None:
    """Verify LiDAR-camera fusion anchors to near rack legs and fills rack interior."""
    intr = _default_intrinsics()
    t_base_from_cam = _optical_from_base()
    t_base_from_laser = np.eye(4, dtype=np.float64)
    t_base_from_laser[:3, 3] = [0.22, 0.0, 0.23]
    t_cam_from_laser = np.linalg.inv(t_base_from_cam) @ t_base_from_laser
    t_map_from_laser = t_base_from_laser.copy()

    # Two rack legs at x=2.0 m (y=-0.4 m and y=+0.4 m) plus a far wall at x=4.5 m.
    scan_xy = np.array([
        [1.78, -0.40],
        [1.78, 0.40],
        [4.28, 0.00],
    ], dtype=np.float64)
    det = VisualDetection('rack', 160, 110, 480, 320, 0.85)

    obs = fuse_rack_with_lidar(
        det, intr, t_cam_from_laser, t_map_from_laser, scan_xy, nominal_depth_m=0.45
    )
    assert obs is not None
    assert obs.source == 'camera_lidar'
    xs = [p[0] for p in obs.map_points]
    ys = [p[1] for p in obs.map_points]
    assert min(xs) >= 1.95 and max(xs) <= 2.55
    assert min(ys) <= -0.35 and max(ys) >= 0.35


def test_project_ground_bbox_to_map_places_pallet_on_floor() -> None:
    """Verify monocular ray-plane intersection recovers metric floor coordinates."""
    intr = _default_intrinsics()
    t_base_from_cam = _optical_from_base()
    t_map_from_base = np.eye(4, dtype=np.float64)

    # Pallet front edge at x=2.14 m (z_cam=2.0 m), y in [-0.4, +0.4] m on floor z=0.
    v_floor = int(round(intr.cy + intr.fy * (0.30 / 2.0)))
    u_left = int(round(intr.cx - intr.fx * (0.40 / 2.0)))
    u_right = int(round(intr.cx + intr.fx * (0.40 / 2.0)))
    det = VisualDetection('pallet', u_left, v_floor - 30, u_right, v_floor, 0.75)

    obs = project_ground_bbox_to_map(
        det, intr, t_base_from_cam, t_map_from_base, depth_m=0.50
    )
    assert obs is not None
    assert obs.source == 'camera_ground_plane'
    xs = [p[0] for p in obs.map_points]
    ys = [p[1] for p in obs.map_points]
    assert abs(min(xs) - 2.14) < 0.08
    assert max(xs) > 2.55
    assert min(ys) <= -0.35 and max(ys) >= 0.35


def test_semantic_grid_export_matches_slam_map(tmp_path) -> None:
    """Verify exported keepout PGM/YAML matches SLAM grid and enforces min_hits."""
    slam_pgm = tmp_path / 'test_slam.pgm'
    slam_yaml = tmp_path / 'test_slam.yaml'
    Image.fromarray(np.full((40, 60), 254, dtype=np.uint8), mode='L').save(slam_pgm)
    slam_yaml.write_text(
        'image: test_slam.pgm\n'
        'mode: trinary\n'
        'resolution: 0.05\n'
        'origin: [-1.0, -1.0, 0.0]\n'
        'negate: 0\n'
        'occupied_thresh: 0.65\n'
        'free_thresh: 0.196\n'
    )

    grid = SemanticObstacleGrid(resolution=0.05)
    # Single hit noise point should be filtered out by min_hits=2.
    grid.add_observation(
        type('Obs', (), {'map_points': ((0.0, 0.0),), 'source': 'camera_ground_plane'})()
    )
    # Confirmed rack point at (0.5, 0.25) with 2 hits.
    for _ in range(2):
        grid.add_observation(
            type('Obs', (), {'map_points': ((0.5, 0.25),), 'source': 'camera_lidar'})()
        )
    grid.mark_camera_frustum(0.0, 0.0, 0.0)
    assert len(grid.coverage) > 20

    out_prefix = str(tmp_path / 'test_slam_keepout')
    pgm_path, yaml_path, cells = grid.export_keepout_mask(
        str(slam_yaml), out_prefix, inflation_m=0.15, min_hits=2
    )
    assert os.path.isfile(pgm_path) and os.path.isfile(yaml_path)
    assert cells > 0

    meta = yaml.safe_load(open(yaml_path))
    assert meta['resolution'] == 0.05
    assert meta['origin'] == [-1.0, -1.0, 0]
    arr = np.array(Image.open(pgm_path))
    assert arr.shape == (40, 60)
    # (0.5, 0.25) -> col=30, row=40-1-25=14 must be keepout (0); noise (0, 0) stays free (254).
    assert arr[14, 30] == KEEPOUT_PIXEL
    assert arr[19, 20] == FREE_PIXEL


def test_debug_overlay_and_markers():
    """Debug image overlay and 3D MarkerArray must render without attribute errors."""
    from builtin_interfaces.msg import Time
    from grab_perception.semantic_keepout_mapper_node import (
        _draw_debug_overlay,
        _make_keepout_markers,
    )

    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [
        VisualDetection('rack', 100, 120, 260, 340, 0.85),
        VisualDetection('pallet', 400, 320, 520, 400, 0.75),
    ]
    t_cam_from_laser = np.array([
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    scan_xy = np.array([[2.0, 0.0], [2.0, 0.3]], dtype=np.float64)
    intrinsics = CameraIntrinsics(530.0, 530.0, 320.0, 240.0, 640, 480)
    out = _draw_debug_overlay(bgr, dets, intrinsics, t_cam_from_laser, scan_xy, 5, 2, 42)
    assert out.shape == bgr.shape
    assert np.any(out > 0)

    markers = _make_keepout_markers([(1.0, 2.0), (1.1, 2.0)], 'map', Time())
    assert len(markers.markers) == 1
    assert len(markers.markers[0].points) == 2


def test_post_extraction_and_rack_rectangle_reconstruction():
    """Isolated rack legs reconstruct crisp rectangles while walls and aisles stay clear."""
    from grab_perception.semantic_fusion import (
        extract_post_centroids,
        reconstruct_rack_rectangles,
    )

    grid = np.zeros((100, 120), dtype=np.int16)
    res = 0.05
    # Long north wall across entire width (must be rejected).
    grid[95:97, 5:115] = 100
    # Rack A: 4 legs spanning x=[1.0, 1.9], y=[1.0, 1.45] -> cols [20, 38], rows [20, 29].
    for r in (20, 29):
        for c in (20, 38):
            grid[r:r + 2, c:c + 2] = 100
    # Rack B across 2.0m aisle: x=[1.0, 1.9], y=[3.45, 3.90] -> rows [69, 78].
    for r in (69, 78):
        for c in (20, 38):
            grid[r:r + 2, c:c + 2] = 100

    posts = extract_post_centroids(grid, res, 0.0, 0.0)
    assert len(posts) == 8, f'Expected 8 isolated rack posts (no wall), got {len(posts)}'

    # Camera confirms only one front leg of Rack A at (1.0, 1.0).
    confirmed_keys = {(int(round(1.0 / 0.15)), int(round(1.0 / 0.15)))}
    cells = reconstruct_rack_rectangles(
        posts, confirmed_keys, resolution=res, require_camera_confirmation=True
    )
    # Center of Rack A (1.45, 1.225) -> cell (29, 24) must be filled.
    assert (29, 24) in cells
    # Center of aisle (1.45, 2.45) -> cell (29, 49) must stay free.
    assert (29, 49) not in cells
    # Unconfirmed Rack B (1.45, 3.675) -> cell (29, 73) must not be filled yet.
    assert (29, 73) not in cells

    # Pure LiDAR-only geometric mode: both 4-post racks fill automatically, while a 2-post
    # doorway (0.9 m apart) must NOT be filled.
    doorway_posts = [(4.5, 1.0), (4.5, 1.9)]
    lidar_cells = reconstruct_rack_rectangles(
        posts + doorway_posts, resolution=res, require_camera_confirmation=False
    )
    assert (29, 24) in lidar_cells
    assert (29, 73) in lidar_cells
    assert (29, 49) not in lidar_cells
    assert (int(4.5 / res), int(1.45 / res)) not in lidar_cells


def test_calibrated_rack_dimensions_snap_and_filter_clutter():
    """First-run rack width/length calibration snaps valid racks and rejects non-rack clutter."""
    from grab_perception.semantic_fusion import RackCalibration, reconstruct_rack_rectangles

    res = 0.05
    cal = RackCalibration(width_m=0.45, length_m=1.80, tolerance_m=0.22)
    # 6-leg rack with slightly noisy SLAM leg positions (1.72 m x 0.41 m -> snaps to 1.80 x 0.45).
    rack_posts = [
        (1.04, 1.02), (1.90, 1.02), (2.76, 1.02),
        (1.04, 1.43), (1.90, 1.43), (2.76, 1.43),
    ]
    # Non-rack 4-post clutter (0.95 m x 0.90 m square pallet/table -> must be rejected!).
    clutter_posts = [
        (5.0, 1.0), (5.95, 1.0), (5.0, 1.90), (5.95, 1.90),
    ]

    cells = reconstruct_rack_rectangles(
        rack_posts + clutter_posts,
        resolution=res,
        require_camera_confirmation=False,
        calibration=cal,
    )
    # Rack center (1.90, 1.225) -> cell (38, 24) must be filled.
    assert (38, 24) in cells
    # Clutter center (5.475, 1.45) -> cell (109, 29) must NOT be filled.
    assert (109, 29) not in cells
    # Verify exact snapped extent along X matches ~1.80 m (36 cells +/- 2).
    xs = [gx for gx, _ in cells]
    ys = [gy for _, gy in cells]
    assert 34 <= (max(xs) - min(xs) + 1) <= 38
    assert 8 <= (max(ys) - min(ys) + 1) <= 11


def _rack_posts(cx: float, cy: float, yaw: float) -> list[tuple[float, float]]:
    """Return the 6 post centroids for a 1.80 m x 0.45 m warehouse rack."""
    c, s = math.cos(yaw), math.sin(yaw)
    local = (
        (-0.88, 0.205), (-0.88, -0.205),
        (0.0, 0.205), (0.0, -0.205),
        (0.88, 0.205), (0.88, -0.205),
    )
    return [(cx + px * c - py * s, cy + px * s + py * c) for px, py in local]


def test_l_corner_perpendicular_racks_split() -> None:
    """Merged perpendicular L-corner racks split into two separate keepout rectangles."""
    from grab_perception.semantic_fusion import RackCalibration, reconstruct_rack_rectangles

    res = 0.05
    cal = RackCalibration(width_m=0.45, length_m=1.80)
    posts = _rack_posts(6.4, 4.4, math.pi / 2.0) + _rack_posts(8.2, 6.2, 0.0)
    cells = reconstruct_rack_rectangles(
        posts, resolution=res, require_camera_confirmation=False, calibration=cal
    )
    assert (int(math.floor(6.4 / res)), int(math.floor(4.4 / res))) in cells
    assert (int(math.floor(8.2 / res)), int(math.floor(6.2 / res))) in cells
    assert (int(math.floor(7.5 / res)), int(math.floor(4.4 / res))) not in cells


def test_angled_l_corner_racks_split() -> None:
    """Merged angled L-corner racks (25 deg and 115 deg, ~0.75 m corner gap) split cleanly."""
    from grab_perception.semantic_fusion import RackCalibration, reconstruct_rack_rectangles

    res = 0.05
    cal = RackCalibration(width_m=0.45, length_m=1.80)
    posts = (
        _rack_posts(2.0, 2.0, math.radians(25.0))
        + _rack_posts(3.05, 3.95, math.radians(115.0))
    )
    cells = reconstruct_rack_rectangles(
        posts, resolution=res, require_camera_confirmation=False, calibration=cal
    )
    assert (int(math.floor(2.0 / res)), int(math.floor(2.0 / res))) in cells
    assert (int(math.floor(3.05 / res)), int(math.floor(3.95 / res))) in cells


def test_scattered_non_rack_clutter_rejected() -> None:
    """A 10-post irregular clutter component yields no reconstructed rack cells."""
    from grab_perception.semantic_fusion import RackCalibration, reconstruct_rack_rectangles

    cal = RackCalibration(width_m=0.45, length_m=1.80)
    clutter = [
        (1.00, 1.00), (1.35, 1.12), (1.62, 1.40), (1.22, 1.55), (1.80, 1.15),
        (1.48, 1.82), (1.10, 1.92), (1.90, 1.65), (1.55, 1.05), (1.72, 1.95),
    ]
    cells = reconstruct_rack_rectangles(
        clutter, resolution=0.05, require_camera_confirmation=False, calibration=cal
    )
    assert cells == set()
