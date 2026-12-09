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

"""Unit tests for 2D LiDAR clustering, dynamic obstacle tracking, and scan masking."""

import math

from builtin_interfaces.msg import Time
from grab_perception.dynamic_obstacle_tracker import (
    cluster_scan_points,
    DynamicObstacleTracker,
    flag_occluded_clusters,
    mask_dynamic_beams,
    predict_track_poses,
    ScanCluster,
    TrackedObject,
)
from grab_perception.dynamic_obstacle_tracker_node import (
    _make_dynamic_markers,
    _make_dynamic_pointcloud2,
)
import numpy as np
from visualization_msgs.msg import Marker


def _make_arc_cluster(
    cx: float, cy: float, radius: float, n_pts: int = 7
) -> np.ndarray:
    """Generate a front-facing semicircular scan arc centered at (cx, cy)."""
    angles = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_pts)
    return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])


def test_cluster_scan_points_rejects_walls_and_noise() -> None:
    """Verify walls (>1.25 m) and tiny noise are rejected while compact objects pass."""
    # Long 3.0 m wall spaced by 0.08 m (must be rejected as > 1.25 m).
    wall_pts = np.column_stack([np.full(38, 4.0), np.linspace(-1.5, 1.5, 38)])
    wall_beams = np.arange(0, 38, dtype=np.int64)

    # Compact moving bot (diameter ~0.36 m, 7 points, must be accepted).
    bot_pts = _make_arc_cluster(2.0, 0.0, radius=0.18, n_pts=7)
    bot_beams = np.arange(80, 87, dtype=np.int64)

    # Tiny 2-point noise speck (must be rejected as < min_points).
    noise_pts = np.array([[1.2, -1.0], [1.22, -1.0]], dtype=np.float64)
    noise_beams = np.arange(150, 152, dtype=np.int64)

    pts = np.vstack([wall_pts, bot_pts, noise_pts])
    beams = np.concatenate([wall_beams, bot_beams, noise_beams])

    clusters = cluster_scan_points(pts, beams)
    assert len(clusters) == 1
    assert clusters[0].point_indices == tuple(range(80, 87))
    assert abs(clusters[0].centroid_xy[0] - 2.11) < 0.15
    assert abs(clusters[0].centroid_xy[1] - 0.0) < 0.05


def test_static_rack_posts_stay_non_dynamic_over_ten_frames() -> None:
    """Verify static rack posts with realistic LiDAR jitter remain non-dynamic."""
    tracker = DynamicObstacleTracker()
    post_a_base = _make_arc_cluster(1.5, 1.0, radius=0.06, n_pts=5)
    post_b_base = _make_arc_cluster(2.4, 1.0, radius=0.06, n_pts=5)
    beams_a = np.arange(10, 15, dtype=np.int64)
    beams_b = np.arange(40, 45, dtype=np.int64)

    rng = np.random.default_rng(42)
    for frame in range(10):
        jitter = rng.normal(0.0, 0.004, size=(1, 2))
        pts = np.vstack([post_a_base + jitter, post_b_base - jitter])
        beams = np.concatenate([beams_a, beams_b])
        clusters = cluster_scan_points(pts, beams)
        tracks = tracker.update(clusters, stamp_sec=frame * 0.1)
        assert len(tracks) == 2
        assert all(not tr.is_dynamic for tr in tracks)

    assert tracker.confirmed_dynamic_tracks() == []


def test_moving_bot_confirmed_with_velocity_and_predicted_footprints() -> None:
    """Verify a 0.30 m/s moving bot is confirmed within 4 frames with accurate predictions."""
    tracker = DynamicObstacleTracker()
    static_post = _make_arc_cluster(1.5, -1.2, radius=0.06, n_pts=5)
    static_beams = np.arange(10, 15, dtype=np.int64)
    bot_beams = np.arange(90, 97, dtype=np.int64)

    vx_true = 0.30
    dt = 0.1
    confirmed = []
    for frame in range(4):
        t = frame * dt
        bot_pts = _make_arc_cluster(2.0 + vx_true * t, 0.4, radius=0.18, n_pts=7)
        pts = np.vstack([static_post, bot_pts])
        beams = np.concatenate([static_beams, bot_beams])
        clusters = cluster_scan_points(pts, beams)
        tracker.update(clusters, stamp_sec=t)
        confirmed = tracker.confirmed_dynamic_tracks()

    assert len(confirmed) == 1
    tr = confirmed[0]
    assert tr.is_dynamic is True
    assert tr.hits == 4
    # Pure EMA from 0 after 3 dt steps with alpha=0.45 yields ~0.25 m/s along +X.
    assert 0.20 <= tr.vx <= 0.35
    assert abs(tr.vy) < 0.05

    footprint_pts = tracker.predict_footprint_points(horizons_sec=(0.0, 0.5, 1.0))
    assert len(footprint_pts) >= 27
    xs = [p[0] for p in footprint_pts]
    # Predicted +1.0 s horizon should extend noticeably ahead of current x.
    assert max(xs) > tr.x + 0.30

    # Verify beam masking clears only moving-bot beams (+margin) and keeps static rack beams.
    raw_ranges = [2.5] * 120
    masked = mask_dynamic_beams(raw_ranges, confirmed, margin_beams=2)
    for idx in range(88, 99):
        assert math.isinf(masked[idx])
    for idx in range(10, 15):
        assert masked[idx] == 2.5

    # Verify RViz marker and PointCloud2 builders for the confirmed track.
    cloud = _make_dynamic_pointcloud2(footprint_pts, 'odom', Time())
    assert cloud.width == len(footprint_pts)
    markers = _make_dynamic_markers(confirmed, 'odom', Time())
    assert markers.markers[0].action == Marker.DELETEALL
    types = [m.type for m in markers.markers[1:]]
    assert Marker.CYLINDER in types
    assert Marker.ARROW in types
    assert Marker.TEXT_VIEW_FACING in types
    text_markers = [m for m in markers.markers if m.type == Marker.TEXT_VIEW_FACING]
    assert f'MOVING #{tr.track_id}' in text_markers[0].text


def test_missing_tracks_expire_after_max_misses() -> None:
    """Verify lost tracks are dropped once misses exceed max_misses."""
    tracker = DynamicObstacleTracker(max_misses=4)
    bot_pts = _make_arc_cluster(2.0, 0.0, radius=0.18, n_pts=7)
    bot_beams = np.arange(50, 57, dtype=np.int64)
    clusters = cluster_scan_points(bot_pts, bot_beams)

    tracks = tracker.update(clusters, stamp_sec=0.0)
    assert len(tracks) == 1

    for miss_step in range(1, 5):
        tracks = tracker.update([], stamp_sec=miss_step * 0.1)
        assert len(tracks) == 1
        assert tracks[0].misses == miss_step

    # 5th consecutive miss exceeds max_misses=4 -> track dropped.
    tracks = tracker.update([], stamp_sec=0.5)
    assert tracks == []


def test_stationary_demotion_reexposes_parked_obstacle_as_static() -> None:
    """Verify moving obstacle survives a 1.0 s pause, then demotes to static after >= 2.5 s."""
    tracker = DynamicObstacleTracker(stationary_demote_sec=2.5, stationary_speed_mps=0.05)
    bot_beams = np.arange(50, 57, dtype=np.int64)
    dt = 0.2

    # Move at 0.30 m/s for 0.8 s (5 frames) -> confirmed dynamic.
    for frame in range(5):
        t = frame * dt
        pts = _make_arc_cluster(2.0 + 0.30 * t, 0.0, radius=0.18, n_pts=7)
        tracker.update(cluster_scan_points(pts, bot_beams), stamp_sec=t)
    assert len(tracker.confirmed_dynamic_tracks()) == 1

    # Park at x=2.36; brief 1.0 s pause stays dynamic, >= 2.5 s stationary demotes to static.
    parked_pts = _make_arc_cluster(2.36, 0.0, radius=0.18, n_pts=7)
    t_park_start = 1.0
    demoted_at = None
    for step in range(1, 25):
        t = t_park_start + step * dt
        tracker.update(cluster_scan_points(parked_pts, bot_beams), stamp_sec=t)
        confirmed = tracker.confirmed_dynamic_tracks()
        if step <= 5:
            assert len(confirmed) == 1
        elif not confirmed and demoted_at is None:
            demoted_at = t

    assert demoted_at is not None
    assert tracker.confirmed_dynamic_tracks() == []
    raw_ranges = [2.5] * 80
    masked = mask_dynamic_beams(raw_ranges, tracker.confirmed_dynamic_tracks(), margin_beams=2)
    assert masked[53] == 2.5


def test_still_object_with_slow_centroid_drift_stays_static() -> None:
    """Slow centroid creep and oversized wall clusters never classify as dynamic."""
    tracker = DynamicObstacleTracker(
        min_hits=4,
        min_moving_hits=3,
        min_displacement_m=0.20,
        min_speed_mps=0.12,
        max_dynamic_radius_m=0.45,
    )
    for k in range(30):
        t = k * 0.3
        # Slow 0.03 m/s centroid drift reaching > 0.25 m total displacement
        drift_cluster = ScanCluster(
            centroid_xy=(2.0 + 0.009 * k, 0.5),
            radius_m=0.18,
            point_indices=(10, 11, 12),
            points_xy=np.array([[2.0 + 0.009 * k, 0.5]], dtype=float),
        )
        # Fast-shifting oversized wall/rack cluster exceeding max_dynamic_radius_m
        wall_cluster = ScanCluster(
            centroid_xy=(3.5 + 0.06 * k, -1.5),
            radius_m=0.48,
            point_indices=(40, 41, 42, 43),
            points_xy=np.array([[3.5 + 0.06 * k, -1.5]], dtype=float),
        )
        tracks = tracker.update([drift_cluster, wall_cluster], t)
        assert all(not tr.is_dynamic for tr in tracks)
    assert tracker.confirmed_dynamic_tracks() == []


def test_occluded_background_wall_fragment_never_promotes_to_dynamic() -> None:
    """Occluded background wall fragments and grazing walls stay static."""
    raw_ranges = [8.0] * 100
    for b in range(20, 26):
        raw_ranges[b] = 1.5
    for b in range(26, 32):
        raw_ranges[b] = 5.0

    fg = ScanCluster(
        centroid_xy=(1.5, 0.0),
        radius_m=0.18,
        point_indices=tuple(range(20, 26)),
        points_xy=np.full((6, 2), [1.5, 0.0], dtype=float),
    )
    bg_wall = ScanCluster(
        centroid_xy=(5.0, 0.5),
        radius_m=0.15,
        point_indices=tuple(range(26, 32)),
        points_xy=np.full((6, 2), [5.0, 0.5], dtype=float),
    )
    flagged = flag_occluded_clusters([fg, bg_wall], raw_ranges)
    assert flagged[0].is_occluded is False
    assert flagged[1].is_occluded is True

    tracker = DynamicObstacleTracker(
        min_hits=4,
        min_moving_hits=3,
        min_displacement_m=0.20,
        min_speed_mps=0.12,
        max_dynamic_radius_m=0.45,
    )
    for k in range(10):
        shifted_bg = ScanCluster(
            centroid_xy=(5.0 - 0.11 * k, 0.5),
            radius_m=0.15,
            point_indices=tuple(range(26, 32)),
            points_xy=np.full((6, 2), [5.0 - 0.11 * k, 0.5], dtype=float),
            is_occluded=True,
        )
        tracks = tracker.update([shifted_bg], k * 0.2)
        assert all(not tr.is_dynamic for tr in tracks)
    assert tracker.confirmed_dynamic_tracks() == []

    # 5 m grazing wall (0.22 m spacing, 2.2 m total span) merges under range_jump_scale=0.05
    wall_pts = np.column_stack([np.full(11, 5.0), np.linspace(-1.1, 1.1, 11)])
    bot_pts = np.column_stack([np.full(5, 2.0), np.linspace(1.6, 2.0, 5)])
    scan_pts = np.vstack([wall_pts, bot_pts])
    beam_idx = np.arange(scan_pts.shape[0], dtype=np.int64)
    ranges_mix = np.hypot(scan_pts[:, 0], scan_pts[:, 1])
    clusters = cluster_scan_points(
        scan_pts,
        beam_idx,
        jump_dist_m=0.16,
        min_points=3,
        min_diameter_m=0.14,
        max_diameter_m=1.25,
        raw_ranges=ranges_mix,
        range_jump_scale=0.05,
    )
    assert len(clusters) == 1
    assert abs(clusters[0].centroid_xy[0] - 2.0) < 0.05


def _make_dynamic_track(
    track_id: int = 1,
    x: float = 2.0,
    y: float = 0.5,
    vx: float = 0.5,
    vy: float = 0.0,
    radius_m: float = 0.18,
) -> TrackedObject:
    """Create a synthetic confirmed dynamic TrackedObject for prediction tests."""
    return TrackedObject(
        track_id=track_id,
        birth_xy=(x - 0.5, y),
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        radius_m=radius_m,
        hits=6,
        misses=0,
        last_stamp_sec=1.0,
        point_indices=(20, 21, 22),
        is_dynamic=True,
        moving_hits=4,
    )


def test_predict_track_poses_swept_corridor_with_growing_uncertainty() -> None:
    """Verify multi-horizon prediction sweeps 0.0..1.40 s with growing uncertainty radius."""
    tr = _make_dynamic_track(x=1.0, y=0.2, vx=0.6, vy=0.0, radius_m=0.18)
    poses = predict_track_poses(tr)

    assert [round(p[0], 2) for p in poses] == [0.0, 0.35, 0.70, 1.05, 1.40]
    radii = [p[3] for p in poses]
    assert radii[-1] > radii[0]
    assert all(b > a for a, b in zip(radii, radii[1:]))
    assert abs(poses[0][1] - 1.0) < 1e-6
    assert abs(poses[-1][1] - (1.0 + 0.6 * 1.40)) < 1e-6
    assert abs(poses[0][3] - (0.18 + 0.04)) < 1e-6
    assert abs(poses[-1][3] - (0.18 + 0.04 + 0.04 * 1.40)) < 1e-6


def test_predict_track_poses_caps_high_speed_spike() -> None:
    """Verify extreme velocity spikes are capped cleanly at max_prediction_dist_m."""
    tr = _make_dynamic_track(x=0.5, y=-0.3, vx=4.0, vy=3.0, radius_m=0.16)
    max_dist = 1.8
    poses = predict_track_poses(tr, max_prediction_dist_m=max_dist)

    for horizon, px, py, _ in poses:
        travel = math.hypot(px - tr.x, py - tr.y)
        assert travel <= max_dist + 1e-6
        if horizon >= 0.70:
            assert abs(travel - max_dist) < 1e-6
            assert abs((px - tr.x) - 0.8 * max_dist) < 1e-6
            assert abs((py - tr.y) - 0.6 * max_dist) < 1e-6


def test_paused_dynamic_track_stamps_only_current_pose() -> None:
    """Verify paused tracks below min_predict_speed_mps emit only t=0.0 without drift."""
    tr = _make_dynamic_track(x=2.0, y=0.0, vx=0.03, vy=0.02, radius_m=0.18)
    poses = predict_track_poses(tr, min_predict_speed_mps=0.08)

    assert len(poses) == 1
    assert poses[0][0] == 0.0
    assert abs(poses[0][1] - 2.0) < 1e-6
    assert abs(poses[0][2] - 0.0) < 1e-6
    assert abs(poses[0][3] - (0.18 + 0.04)) < 1e-6

    tracker = DynamicObstacleTracker()
    tracker._tracks[tr.track_id] = tr
    pts = tracker.predict_footprint_points()
    rad0 = poses[0][3]
    for px, py in pts:
        assert math.hypot(px - tr.x, py - tr.y) <= rad0 + 1e-6


def test_dynamic_markers_emit_translucent_prediction_cylinders() -> None:
    """Verify _make_dynamic_markers emits translucent amber prediction cones for moving tracks."""
    moving = _make_dynamic_track(track_id=3, x=1.5, y=0.0, vx=0.5, vy=0.0, radius_m=0.18)
    paused = _make_dynamic_track(track_id=4, x=3.0, y=1.0, vx=0.02, vy=0.0, radius_m=0.18)

    markers = _make_dynamic_markers([moving, paused], 'odom', Time())
    pred_markers = [m for m in markers.markers if m.ns == 'dynamic_obstacles_pred']

    # Moving track emits 4 future horizons (0.35, 0.70, 1.05, 1.40); paused emits 0.
    assert len(pred_markers) == 4
    assert [m.id for m in pred_markers] == [301, 302, 303, 304]
    assert all(m.type == Marker.CYLINDER for m in pred_markers)
    # Alpha fades monotonically from 0.45 toward 0.15 and diameters grow with uncertainty.
    alphas = [m.color.a for m in pred_markers]
    assert abs(alphas[0] - 0.45) < 1e-6
    assert abs(alphas[-1] - 0.15) < 1e-6
    assert all(b < a for a, b in zip(alphas, alphas[1:]))
    diams = [m.scale.x for m in pred_markers]
    assert all(b > a for a, b in zip(diams, diams[1:]))
