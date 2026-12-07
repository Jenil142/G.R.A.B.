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


def test_reconstruct_rack_rects_and_dynamic_post_exclusion() -> None:
    """Verify reconstruct_rack_rects returns rotated rects and exclude_circles filters movers."""
    from builtin_interfaces.msg import Time
    from grab_perception.semantic_fusion import (
        extract_post_centroids,
        FusedObstacleObservation,
        RackCalibration,
        reconstruct_rack_rects,
    )
    from grab_perception.semantic_keepout_mapper_node import (
        _filter_dynamic_observation,
        _make_keepout_markers,
    )
    from visualization_msgs.msg import Marker

    grid = np.zeros((100, 120), dtype=np.int16)
    res = 0.05
    # 4 rack posts around x=[1.0, 1.9], y=[1.0, 1.45].
    for r in (20, 29):
        for c in (20, 38):
            grid[r:r + 2, c:c + 2] = 100
    # Dynamic obstacle blob at (3.5, 2.5) -> row 50, col 70.
    grid[50:53, 70:73] = 100

    all_posts = extract_post_centroids(grid, res, 0.0, 0.0)
    assert len(all_posts) == 5

    filtered_posts = extract_post_centroids(
        grid, res, 0.0, 0.0, wall_buffer_m=0.14, exclude_circles=[(3.55, 2.55, 0.45)]
    )
    assert len(filtered_posts) == 4

    cal = RackCalibration(width_m=0.45, length_m=1.80)
    posts = _rack_posts(2.0, 2.0, math.radians(25.0))
    rects = reconstruct_rack_rects(posts, require_camera_confirmation=False, calibration=cal)
    assert len(rects) == 1
    (cx, cy), (rw, rh), _ = rects[0]
    assert abs(cx - 2.0) < 0.05 and abs(cy - 2.0) < 0.05
    assert abs(min(rw, rh) - 0.45) < 0.05
    assert abs(max(rw, rh) - 1.80) < 0.05

    obs_grid = SemanticObstacleGrid(resolution=res)
    obs_grid.update_rack_geometry(posts, require_camera_confirmation=False, calibration=cal)
    assert len(obs_grid.reconstructed_rack_rects) == 1
    assert len(obs_grid.reconstructed_rack_cells) > 100

    markers = _make_keepout_markers(
        [(4.2, 1.0)], 'map', Time(), rack_rects=obs_grid.reconstructed_rack_rects
    )
    assert markers.markers[0].action == Marker.DELETEALL
    cubes = [m for m in markers.markers if m.type == Marker.CUBE]
    labels = [m for m in markers.markers if m.type == Marker.TEXT_VIEW_FACING]
    fused = [m for m in markers.markers if m.ns == 'semantic_keepout_fused']
    assert len(cubes) == 1 and abs(cubes[0].scale.z - 0.85) < 1e-6
    assert len(labels) == 1 and labels[0].text == 'RACK #1'
    assert len(fused) == 1 and len(fused[0].points) == 1

    raw_obs = FusedObstacleObservation('rack', ((1.0, 1.0), (3.55, 2.55)), 'camera_lidar')
    clean_obs = _filter_dynamic_observation(raw_obs, [(3.55, 2.55, 0.45)])
    assert clean_obs is not None
    assert clean_obs.map_points == ((1.0, 1.0),)


def _stamp_world_box(
    grid: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    val: int = 100,
) -> None:
    """Fill occupied cells in an occupancy grid for a world-frame rectangle."""
    h, w = grid.shape
    c0 = max(0, int(math.floor((x_min - ox) / res)))
    c1 = min(w, int(math.ceil((x_max - ox) / res)))
    r0 = max(0, int(math.floor((y_min - oy) / res)))
    r1 = min(h, int(math.ceil((y_max - oy) / res)))
    if c1 > c0 and r1 > r0:
        grid[r0:r1, c0:c1] = val


def test_warehouse_playground_clean_measurement_and_back_to_back_split() -> None:
    """Verify full 12-rack warehouse layout with occluded walls and back-to-back pairs."""
    import json

    from builtin_interfaces.msg import Time
    from grab_perception.semantic_fusion import (
        estimate_dominant_wall_yaw,
        extract_post_centroids,
        fit_clean_racks,
        SemanticObstacleGrid,
    )
    from grab_perception.semantic_keepout_mapper_node import (
        _make_keepout_markers,
        _serialize_racks_json,
    )
    from visualization_msgs.msg import Marker

    res = 0.05
    ox, oy = -7.0, -5.5
    grid = np.zeros((220, 280), dtype=np.int16)

    # Outer walls at y = +/-5.0, x = -6.5/+6.5 with 0.6 m occluded gaps and broken specks.
    for wall_y in (-5.0, 5.0):
        # Continuous wall segments interrupted by 0.6 m blind spots behind racks.
        for x0, x1 in (
            (-6.5, -3.2), (-2.6, -1.6), (-1.0, 1.0), (1.6, 2.6), (3.2, 6.5)
        ):
            _stamp_world_box(grid, res, ox, oy, x0, x1, wall_y - 0.05, wall_y + 0.05)
        # Broken occluded wall specks (0.10 m and 0.30 m) inside the gaps along y = +/-5.0.
        for sx, sw in ((-2.90, 0.10), (-1.30, 0.30), (1.30, 0.10), (2.90, 0.32)):
            _stamp_world_box(
                grid, res, ox, oy, sx - 0.5 * sw, sx + 0.5 * sw, wall_y - 0.04, wall_y + 0.04
            )
    for wall_x in (-6.5, 6.5):
        _stamp_world_box(grid, res, ox, oy, wall_x - 0.05, wall_x + 0.05, -5.0, 5.0)

    # 12 warehouse_playground racks (1.80 m x 0.45 m, 6 posts each).
    expected_centers = [
        (-1.8, -4.15), (1.8, -4.15),
        (-1.8, -1.75), (1.8, -1.75),
        (-1.8, -1.20), (1.8, -1.20),
        (-1.8, 1.20), (1.8, 1.20),
        (-1.8, 1.75), (1.8, 1.75),
        (-1.8, 4.15), (1.8, 4.15),
    ]
    for rcx, rcy in expected_centers:
        for px, py in _rack_posts(rcx, rcy, 0.0):
            _stamp_world_box(grid, res, ox, oy, px - 0.025, px + 0.025, py - 0.025, py + 0.025)

    dom_yaw = estimate_dominant_wall_yaw(grid, res, max_post_extent_m=0.22)
    assert dom_yaw is not None
    assert abs(dom_yaw) < math.radians(2.0)

    posts = extract_post_centroids(
        grid, res, ox, oy, max_post_extent_m=0.22, wall_buffer_m=0.30, extend_wall_lines=True
    )
    # Zero posts along the y = +/-5.0 outer walls.
    assert all(abs(py) < 4.65 for _, py in posts), f'Wall speck leaked into posts: {posts}'
    assert len(posts) == 72

    racks = fit_clean_racks(
        posts, occ_grid=grid, resolution=res, origin_x=ox, origin_y=oy, dominant_yaw_rad=dom_yaw
    )
    assert len(racks) == 12, f'Expected 12 split individual racks, got {len(racks)}: {racks}'

    # Verify zero fake wall racks and centimeter-accurate measurements on all 12 racks.
    unmatched = list(expected_centers)
    for idx, rack in enumerate(racks, start=1):
        assert rack.rack_id == idx
        assert rack.source == 'post_grid'
        assert rack.num_posts == 6
        assert abs(rack.cy) < 4.65, f'Fake wall rack detected at y={rack.cy}'
        assert abs(rack.length_m - 1.80) <= 0.08, f'Bad length {rack.length_m}'
        assert abs(rack.width_m - 0.45) <= 0.08, f'Bad width {rack.width_m}'
        assert abs(rack.yaw_rad) <= math.radians(3.0)
        best = min(unmatched, key=lambda c: math.hypot(c[0] - rack.cx, c[1] - rack.cy))
        err_c = math.hypot(best[0] - rack.cx, best[1] - rack.cy)
        assert err_c <= 0.06, f'Center error {err_c:.3f} m for rack {rack} vs {best}'
        unmatched.remove(best)
    assert not unmatched

    # Verify RViz markers (CUBE, dimensioned TEXT_VIEW_FACING, LINE_STRIP) and JSON output.
    obs_grid = SemanticObstacleGrid(resolution=res)
    obs_grid.update_rack_geometry(
        posts, dominant_yaw_rad=dom_yaw, occ_grid=grid, origin_x=ox, origin_y=oy
    )
    assert len(obs_grid.detected_racks) == 12
    markers = _make_keepout_markers([], 'map', Time(), detected_racks=obs_grid.detected_racks)
    cubes = [m for m in markers.markers if m.type == Marker.CUBE]
    labels = [m for m in markers.markers if m.type == Marker.TEXT_VIEW_FACING]
    outlines = [m for m in markers.markers if m.type == Marker.LINE_STRIP]
    assert len(cubes) == 12
    assert len(labels) == 12
    assert len(outlines) == 12
    assert labels[0].text.startswith('RACK A (1.8') and labels[0].text.endswith('m)')
    assert len(outlines[0].points) == 5
    assert abs(outlines[0].points[0].z - 0.03) < 1e-6

    payload = json.loads(_serialize_racks_json(obs_grid.detected_racks))
    assert len(payload) == 12
    assert payload[0]['name'] == 'A'
    assert set(payload[0].keys()) == {
        'id', 'name', 'cx', 'cy', 'length_m', 'width_m',
        'yaw_deg', 'height_m', 'num_posts', 'source',
    }


def test_partial_four_post_rack_and_scattered_noise_rejection() -> None:
    """Verify partial 4-post rack measures cleanly while scattered 5-point noise is rejected."""
    from grab_perception.semantic_fusion import fit_clean_racks

    # Partial 4-post view of a single 1.80 m x 0.45 m rack (west bay only: 0.88 x 0.41 span).
    partial_posts = [
        (-2.68, -1.955), (-1.80, -1.955),
        (-2.68, -1.545), (-1.80, -1.545),
    ]
    racks = fit_clean_racks(partial_posts)
    assert len(racks) == 1
    r = racks[0]
    assert abs(r.length_m - 0.92) <= 0.05
    assert abs(r.width_m - 0.45) <= 0.05
    assert abs(r.yaw_rad) <= math.radians(3.0)
    assert abs(r.cx - (-2.24)) <= 0.04
    assert abs(r.cy - (-1.75)) <= 0.04

    # Partial 8-post view of a back-to-back pair must still split into two 0.92 x 0.45 racks.
    partial_pair = partial_posts + [
        (-2.68, -1.405), (-1.80, -1.405),
        (-2.68, -0.995), (-1.80, -0.995),
    ]
    pair_racks = fit_clean_racks(partial_pair)
    assert len(pair_racks) == 2
    for pr in pair_racks:
        assert abs(pr.length_m - 0.92) <= 0.05
        assert abs(pr.width_m - 0.45) <= 0.05
        assert abs(pr.yaw_rad) <= math.radians(3.0)

    # Scattered non-rectangular cluster of 5 random points must be rejected completely.
    scattered_5 = [
        (3.00, 2.00), (3.42, 2.28), (3.85, 2.06), (3.30, 2.65), (3.70, 2.52),
    ]
    assert fit_clean_racks(scattered_5) == []


def test_rotated_warehouse_and_solid_block_racks() -> None:
    """Verify geometry-agnostic rotated racks and solid-sided racks in occupancy grids."""
    from grab_perception.semantic_fusion import fit_clean_racks

    # Two back-to-back racks rotated 32 degrees (no axis-aligned assumptions).
    yaw = math.radians(32.0)
    nx, ny = -math.sin(yaw), math.cos(yaw)
    c1 = (2.0, 2.0)
    c2 = (2.0 + 0.55 * nx, 2.0 + 0.55 * ny)
    posts = _rack_posts(c1[0], c1[1], yaw) + _rack_posts(c2[0], c2[1], yaw)
    racks = fit_clean_racks(posts, dominant_yaw_rad=yaw)
    assert len(racks) == 2
    for r in racks:
        assert abs(r.length_m - 1.80) <= 0.05
        assert abs(r.width_m - 0.45) <= 0.05
        assert abs(r.yaw_rad - yaw) <= math.radians(3.0)

    # Solid-sided rack (1.80 x 0.45 m) + square pallet (1.0 x 0.85 m) in occupancy grid.
    res = 0.05
    ox, oy = -2.0, -2.0
    grid = np.zeros((160, 160), dtype=np.int16)
    _stamp_world_box(grid, res, ox, oy, -1.8, 5.8, 4.9, 5.0)
    _stamp_world_box(grid, res, ox, oy, 1.0, 2.8, 1.0, 1.45)
    _stamp_world_box(grid, res, ox, oy, 3.8, 4.8, 1.0, 1.85)  # square pallet -> rejected

    solid_racks = fit_clean_racks([], occ_grid=grid, resolution=res, origin_x=ox, origin_y=oy)
    assert len(solid_racks) == 1
    sr = solid_racks[0]
    assert sr.source == 'solid_block'
    assert abs(sr.length_m - 1.80) <= 0.08
    assert abs(sr.width_m - 0.45) <= 0.08
    assert abs(sr.cx - 1.90) <= 0.06 and abs(sr.cy - 1.225) <= 0.06


def test_rack_index_to_name() -> None:
    """Verify 1-based Excel-style rack naming and invalid index rejection."""
    from grab_perception.semantic_fusion import rack_index_to_name
    import pytest

    assert rack_index_to_name(1) == 'A'
    assert rack_index_to_name(2) == 'B'
    assert rack_index_to_name(26) == 'Z'
    assert rack_index_to_name(27) == 'AA'
    assert rack_index_to_name(28) == 'AB'
    assert rack_index_to_name(52) == 'AZ'
    assert rack_index_to_name(53) == 'BA'

    for bad in (0, -1, -10):
        with pytest.raises(ValueError):
            rack_index_to_name(bad)


def test_rack_name_registry_persistence_and_jitter() -> None:
    """Verify RackNameRegistry keeps stable A/B/C names under jitter and new earlier racks."""
    from grab_perception.semantic_fusion import DetectedRack, RackNameRegistry

    def _make_rack(rid: int, cx: float, cy: float) -> DetectedRack:
        return DetectedRack(
            rack_id=rid,
            cx=cx,
            cy=cy,
            length_m=1.50,
            width_m=0.50,
            yaw_rad=0.0,
            height_m=0.85,
            num_posts=4,
            source='post_grid',
        )

    reg = RackNameRegistry(match_radius_m=0.60)
    first = reg.assign_names([_make_rack(1, 2.0, 4.0), _make_rack(2, 2.0, 1.0)])
    by_y = {round(r.cy): r.name for r in first}
    assert by_y[1] == 'A'
    assert by_y[4] == 'B'

    second = reg.assign_names([
        _make_rack(1, -3.0, -3.0),
        _make_rack(2, 2.08, 0.94),
        _make_rack(3, 1.95, 4.09),
    ])
    names_by_approx = {round(r.cy): r.name for r in second}
    assert names_by_approx[1] == 'A'
    assert names_by_approx[4] == 'B'
    assert names_by_approx[-3] == 'C'


def test_extract_scan_post_centroids() -> None:
    """Verify scan post extractor keeps 4 isolated rack posts and rejects walls and noise."""
    from grab_perception.semantic_fusion import extract_scan_post_centroids

    post_centers = [
        (1.50, -0.60),
        (1.50, 0.60),
        (2.10, -0.60),
        (2.10, 0.60),
    ]
    pts: list[tuple[float, float]] = []
    for px, py in post_centers:
        for d in (-0.018, 0.0, 0.018):
            pts.append((px, py + d))
    # Single-point noise spike.
    pts.append((3.00, 0.10))
    # Continuous wall along x = 4.0 m, omitting rays occluded by the nearer rack posts.
    post_angle_ranges = [
        (
            math.atan2(py - 0.03, px),
            math.atan2(py + 0.03, px),
        )
        for px, py in post_centers
    ]
    for wy in np.linspace(-1.5, 1.5, 80):
        ang = math.atan2(float(wy), 4.0)
        if any(lo <= ang <= hi for lo, hi in post_angle_ranges):
            continue
        pts.append((4.0, float(wy)))

    # Order points by polar scan angle.
    arr = np.asarray(pts, dtype=np.float64)
    angles = np.arctan2(arr[:, 1], arr[:, 0])
    scan_xy = arr[np.argsort(angles)]

    extracted = extract_scan_post_centroids(scan_xy)
    assert extracted.shape == (4, 2)
    remaining = list(post_centers)
    for ex, ey in extracted:
        best = min(remaining, key=lambda c: math.hypot(c[0] - ex, c[1] - ey))
        assert math.hypot(best[0] - ex, best[1] - ey) < 0.04
        remaining.remove(best)
    assert not remaining


def test_live_post_accumulator_and_arbitrary_rack_dimensions() -> None:
    """Verify LivePostAccumulator + fit_clean_racks measures unknown 1.35x0.62 m rack."""
    from grab_perception.semantic_fusion import (
        fit_clean_racks,
        LivePostAccumulator,
        RackNameRegistry,
    )

    acc = LivePostAccumulator(bin_m=0.12, min_hits=3, merge_radius_m=0.15)
    # 1.35 m x 0.62 m rack centered at (2.0, 1.5) -> post centers at +/-0.655, +/-0.29 (pad=0.04).
    true_posts = np.array([
        [2.0 - 0.655, 1.5 - 0.29],
        [2.0 + 0.655, 1.5 - 0.29],
        [2.0 - 0.655, 1.5 + 0.29],
        [2.0 + 0.655, 1.5 + 0.29],
    ], dtype=np.float64)
    dynamic_pt = np.array([[0.50, 0.50]], dtype=np.float64)
    exclude = [(0.50, 0.50, 0.35)]

    offsets = [(0.0, 0.0), (0.01, -0.01), (-0.01, 0.01)]
    for step, (dx, dy) in enumerate(offsets, start=1):
        frame = np.vstack([true_posts + np.array([dx, dy]), dynamic_pt])
        acc.add_points(frame, exclude_circles=exclude)
        if step < 3:
            assert acc.confirmed_centroids(exclude_circles=exclude) == []

    confirmed = acc.confirmed_centroids(exclude_circles=exclude)
    assert len(confirmed) == 4
    merged = acc.merge_with_map_posts([], exclude_circles=exclude)
    assert len(merged) == 4

    racks = fit_clean_racks(merged)
    assert len(racks) == 1
    r = racks[0]
    assert r.name == 'A'
    assert abs(r.length_m - 1.35) < 0.04
    assert abs(r.width_m - 0.62) < 0.04
    assert abs(r.cx - 2.0) < 0.04 and abs(r.cy - 1.5) < 0.04

    reg = RackNameRegistry()
    grid = SemanticObstacleGrid(resolution=0.05)
    grid.update_rack_geometry(merged, name_registry=reg)
    assert len(grid.detected_racks) == 1
    assert grid.detected_racks[0].name == 'A'
