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

"""Camera + LiDAR obstacle fusion and SLAM-aligned keepout mask generation."""

from dataclasses import dataclass
import math
import os
from typing import Protocol

import cv2
import numpy as np
from PIL import Image
import yaml

KEEPOUT_PIXEL = 0
FREE_PIXEL = 254


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for projection and back-projection."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def project(self, xyz_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) points in camera optical frame to pixel (u, v)."""
        z = xyz_cam[:, 2]
        u = self.fx * (xyz_cam[:, 0] / z) + self.cx
        v = self.fy * (xyz_cam[:, 1] / z) + self.cy
        return u, v

    def pixel_ray(self, u: float, v: float) -> np.ndarray:
        """Return unit direction vector in camera optical frame for pixel (u, v)."""
        ray = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        return ray / np.linalg.norm(ray)


@dataclass(frozen=True)
class VisualDetection:
    """2D bounding box detection from a camera frame."""

    label: str
    u_min: int
    v_min: int
    u_max: int
    v_max: int
    confidence: float


@dataclass(frozen=True)
class FusedObstacleObservation:
    """Metric obstacle footprint points in map frame from one visual detection."""

    label: str
    map_points: tuple[tuple[float, float], ...]
    source: str


class ObstacleDetector(Protocol):
    """Pluggable visual obstacle detector interface (color/geometry or YOLO)."""

    def detect(self, bgr_image: np.ndarray) -> list[VisualDetection]:
        """Return visual obstacle detections for a BGR image."""


class WarehouseColorDetector:
    """Detect industrial racks, wooden pallets, and safety cones via HSV + geometry."""

    def __init__(self, min_rack_area: int = 500, min_pallet_area: int = 450,
                 min_cone_area: int = 150) -> None:
        """Initialize detector area thresholds."""
        self.min_rack_area = min_rack_area
        self.min_pallet_area = min_pallet_area
        self.min_cone_area = min_cone_area

    def detect(self, bgr_image: np.ndarray) -> list[VisualDetection]:
        """Return rack, pallet, and cone bounding boxes in image coordinates."""
        height, width = bgr_image.shape[:2]
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

        orange_mask = cv2.inRange(hsv, np.array([6, 165, 90]), np.array([20, 255, 255]))
        blue_mask = cv2.inRange(hsv, np.array([98, 70, 50]), np.array([128, 255, 255]))
        wood_mask = cv2.inRange(hsv, np.array([10, 45, 55]), np.array([21, 150, 215]))

        horizon_y = int(height * 0.48)
        detections: list[VisualDetection] = []
        rack_occupied = np.zeros((height, width), dtype=np.uint8)

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 19))
        rack_seed = cv2.bitwise_or(blue_mask, orange_mask)
        rack_merged = cv2.morphologyEx(rack_seed, cv2.MORPH_CLOSE, k_close)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            rack_merged, connectivity=8
        )
        for idx in range(1, num_labels):
            x, y, w, h, area = stats[idx]
            if area < self.min_rack_area:
                continue
            # Standing racks (0.85 m) and cones (0.50 m) always rise above the camera horizon;
            # flat painted floor markings stay strictly below horizon_y.
            if y >= horizon_y:
                continue
            comp_mask = (labels[y:y + h, x:x + w] == idx)
            blue_px = int(np.count_nonzero(blue_mask[y:y + h, x:x + w][comp_mask]))
            orange_px = int(np.count_nonzero(orange_mask[y:y + h, x:x + w][comp_mask]))
            is_rack = (blue_px >= 80 and (orange_px >= 60 or h >= 45)) or (
                orange_px >= 250 and w > h * 2.0
            )
            if is_rack:
                detections.append(VisualDetection('rack', x, y, x + w - 1, y + h - 1, 0.85))
                rack_occupied[y:y + h, x:x + w] = 255
            elif (orange_px >= self.min_cone_area and blue_px < 30
                  and y + h > int(height * 0.50) and w < h * 1.4):
                detections.append(VisualDetection('cone', x, y, x + w - 1, y + h - 1, 0.80))

        pallet_mask = wood_mask.copy()
        pallet_mask[:horizon_y, :] = 0
        pallet_mask[rack_occupied > 0] = 0
        pallet_mask[orange_mask > 0] = 0
        k_pallet = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))
        pallet_mask = cv2.morphologyEx(pallet_mask, cv2.MORPH_CLOSE, k_pallet)

        num_p, _, p_stats, _ = cv2.connectedComponentsWithStats(pallet_mask, connectivity=8)
        for idx in range(1, num_p):
            x, y, w, h, area = p_stats[idx]
            if area < self.min_pallet_area or w < 30 or h < 10:
                continue
            if y + h < int(height * 0.55):
                continue
            detections.append(VisualDetection('pallet', x, y, x + w - 1, y + h - 1, 0.75))

        return detections


def _transform_points(mat: np.ndarray, pts_3d: np.ndarray) -> np.ndarray:
    """Apply 4x4 homogeneous transform matrix to (N, 3) points."""
    return (mat[:3, :3] @ pts_3d.T).T + mat[:3, 3]


def _stamp_extruded_strip(
    front_xy: np.ndarray,
    cam_map_xy: np.ndarray,
    depth_m: float,
    step_m: float = 0.05,
) -> tuple[tuple[float, float], ...]:
    """Interpolate a front segment and extrude it away from the camera by depth_m."""
    if len(front_xy) == 0:
        return ()

    p0 = front_xy[0]
    p1 = front_xy[-1]
    span = float(np.linalg.norm(p1 - p0))
    n_along = max(1, int(math.ceil(span / step_m)))
    n_depth = max(1, int(math.ceil(depth_m / step_m)))

    mid = 0.5 * (p0 + p1)
    view_vec = mid - cam_map_xy
    view_norm = float(np.linalg.norm(view_vec))
    if view_norm < 1e-6:
        return ()
    view_dir = view_vec / view_norm

    out: list[tuple[float, float]] = []
    for i in range(n_along + 1):
        alpha = i / float(n_along)
        base_pt = (1.0 - alpha) * p0 + alpha * p1
        for j in range(n_depth + 1):
            pt = base_pt + (j * step_m) * view_dir
            out.append((float(pt[0]), float(pt[1])))
    return tuple(out)


def fuse_rack_with_lidar(
    det: VisualDetection,
    intrinsics: CameraIntrinsics,
    t_cam_from_laser: np.ndarray,
    t_map_from_laser: np.ndarray,
    scan_xy: np.ndarray,
    nominal_depth_m: float = 0.45,
    max_range_m: float = 5.5,
    pad_px: int = 16,
) -> FusedObstacleObservation | None:
    """Project 2D LiDAR points into a rack bbox and stamp its filled map footprint."""
    if len(scan_xy) == 0:
        return None

    pts_laser = np.column_stack([scan_xy, np.zeros(len(scan_xy), dtype=np.float64)])
    pts_cam = _transform_points(t_cam_from_laser, pts_laser)
    in_front = (pts_cam[:, 2] > 0.25) & (pts_cam[:, 2] < max_range_m)
    if not np.any(in_front):
        return None

    pts_laser_f = pts_laser[in_front]
    pts_cam_f = pts_cam[in_front]
    u, v = intrinsics.project(pts_cam_f)

    v_hi = min(intrinsics.height - 1, det.v_max + 90)
    in_box = (
        (u >= det.u_min - pad_px)
        & (u <= det.u_max + pad_px)
        & (v >= max(0, det.v_min - 20))
        & (v <= v_hi)
    )
    if not np.any(in_box):
        return None

    box_cam = pts_cam_f[in_box]
    box_laser = pts_laser_f[in_box]
    box_u = u[in_box]

    ref_depth = float(np.percentile(box_cam[:, 2], 25))
    near_mask = np.abs(box_cam[:, 2] - ref_depth) <= 0.55
    if not np.any(near_mask):
        return None

    near_laser = box_laser[near_mask]
    near_u = box_u[near_mask]
    order = np.argsort(near_u)
    near_map = _transform_points(t_map_from_laser, near_laser[order])[:, :2]

    # Split adjacent LiDAR hits separated by > 1.10 m so we never bridge across a 1.95 m aisle.
    segments: list[np.ndarray] = []
    seg_start = 0
    for i in range(1, len(near_map)):
        if float(np.linalg.norm(near_map[i] - near_map[i - 1])) > 1.10:
            segments.append(near_map[seg_start:i])
            seg_start = i
    segments.append(near_map[seg_start:])
    best_seg = max(segments, key=len)

    span = float(np.linalg.norm(best_seg[-1] - best_seg[0]))
    if span > 2.2:
        return None

    t_map_from_cam = t_map_from_laser @ np.linalg.inv(t_cam_from_laser)
    cam_map_xy = t_map_from_cam[:2, 3]
    stamped = _stamp_extruded_strip(best_seg, cam_map_xy, nominal_depth_m)
    if not stamped:
        return None
    return FusedObstacleObservation(det.label, stamped, 'camera_lidar')


def project_ground_bbox_to_map(
    det: VisualDetection,
    intrinsics: CameraIntrinsics,
    t_base_from_cam: np.ndarray,
    t_map_from_base: np.ndarray,
    depth_m: float = 0.50,
    max_range_m: float = 4.2,
    samples: int = 7,
) -> FusedObstacleObservation | None:
    """Intersect bottom-edge bbox rays with Z=0 floor plane and project to map frame."""
    if det.v_max >= intrinsics.height - 3:
        return None

    cam_origin_base = t_base_from_cam[:3, 3]
    rot_base_from_cam = t_base_from_cam[:3, :3]

    ground_pts_base: list[np.ndarray] = []
    us = np.linspace(det.u_min, det.u_max, max(2, samples))
    for u_val in us:
        ray_cam = intrinsics.pixel_ray(float(u_val), float(det.v_max))
        ray_base = rot_base_from_cam @ ray_cam
        if ray_base[2] >= -0.025:
            continue
        t = -cam_origin_base[2] / ray_base[2]
        if t < 0.25 or t > max_range_m:
            continue
        hit_base = cam_origin_base + t * ray_base
        hit_base[2] = 0.0
        ground_pts_base.append(hit_base)

    if len(ground_pts_base) < 2:
        return None

    pts_map = _transform_points(t_map_from_base, np.vstack(ground_pts_base))[:, :2]
    t_map_from_cam = t_map_from_base @ t_base_from_cam
    cam_map_xy = t_map_from_cam[:2, 3]
    stamped = _stamp_extruded_strip(pts_map, cam_map_xy, depth_m)
    if not stamped:
        return None
    return FusedObstacleObservation(det.label, stamped, 'camera_ground_plane')


def extract_post_centroids(
    occ_grid: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    max_post_extent_m: float = 0.40,
    wall_buffer_m: float = 0.30,
) -> list[tuple[float, float]]:
    """Extract (x, y) map centroids of isolated rack posts, rejecting walls and wall pillars."""
    occ = (occ_grid >= 65).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(occ, connectivity=8)

    # Build a dilated wall mask so wall-mounted pilasters/trim are never treated as rack legs.
    wall_mask = np.zeros_like(occ)
    candidate_posts: list[tuple[int, float, float]] = []
    for lbl in range(1, num_labels):
        w_m = float(stats[lbl, cv2.CC_STAT_WIDTH]) * resolution
        h_m = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * resolution
        if max(w_m, h_m) > max_post_extent_m:
            wall_mask[labels == lbl] = 1
        else:
            cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])
            candidate_posts.append((lbl, cx, cy))

    buf_px = max(1, int(round(wall_buffer_m / resolution)))
    if np.any(wall_mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * buf_px + 1, 2 * buf_px + 1))
        wall_zone = cv2.dilate(wall_mask, kernel)
    else:
        wall_zone = wall_mask

    h_grid, w_grid = occ.shape
    posts: list[tuple[float, float]] = []
    for _, cx, cy in candidate_posts:
        ix = min(w_grid - 1, max(0, int(round(cx))))
        iy = min(h_grid - 1, max(0, int(round(cy))))
        if wall_zone[iy, ix] > 0:
            continue
        posts.append((origin_x + (cx + 0.5) * resolution, origin_y + (cy + 0.5) * resolution))
    return posts


def match_rack_detection_to_posts(
    det: VisualDetection,
    intrinsics: CameraIntrinsics,
    t_cam_from_laser: np.ndarray,
    t_map_from_laser: np.ndarray,
    scan_xy: np.ndarray,
    post_centroids: list[tuple[float, float]],
    match_radius_m: float = 0.25,
    max_range_m: float = 6.0,
) -> list[tuple[float, float]]:
    """Match LiDAR rays inside a camera rack bbox to isolated SLAM rack posts."""
    if scan_xy.shape[0] == 0 or not post_centroids:
        return []

    scan_xyz = np.column_stack([scan_xy, np.zeros(scan_xy.shape[0], dtype=np.float64)])
    pts_cam = _transform_points(t_cam_from_laser, scan_xyz)
    in_front = (pts_cam[:, 2] > 0.35) & (pts_cam[:, 2] < max_range_m)
    if not np.any(in_front):
        return []

    idx_front = np.nonzero(in_front)[0]
    u, v = intrinsics.project(pts_cam[idx_front])
    pad_u = 8.0
    in_box = (
        (u >= det.u_min - pad_u)
        & (u <= det.u_max + pad_u)
        & (v >= det.v_min)
        & (v <= det.v_max + 20.0)
    )
    if not np.any(in_box):
        return []

    hits_map = _transform_points(t_map_from_laser, scan_xyz[idx_front[in_box]])[:, :2]
    posts_arr = np.asarray(post_centroids, dtype=np.float64)
    matched: set[int] = set()
    r2 = match_radius_m * match_radius_m
    for hx, hy in hits_map:
        d2 = (posts_arr[:, 0] - hx) ** 2 + (posts_arr[:, 1] - hy) ** 2
        best = int(np.argmin(d2))
        if float(d2[best]) <= r2:
            matched.add(best)
    return [post_centroids[i] for i in sorted(matched)]


@dataclass(frozen=True)
class RackCalibration:
    """Optional first-run warehouse rack dimensions (0.0 disables snapping/filtering)."""

    width_m: float = 0.0
    length_m: float = 0.0
    tolerance_m: float = 0.22
    allow_back_to_back: bool = True

    @property
    def enabled(self) -> bool:
        """Return True when both width and length calibration dimensions are set."""
        return self.width_m > 0.0 and self.length_m > 0.0


def _match_calibrated_rack(
    rw: float, rh: float, cal: RackCalibration
) -> tuple[float, float] | None:
    """Validate fitted (rw, rh) against calibrated rack size and return snapped (rw, rh)."""
    short_is_w = rw <= rh
    short_s = rw if short_is_w else rh
    long_s = rh if short_is_w else rw

    # Check single rack depth or back-to-back paired rack depth (2 * width + ~0.10 m gap).
    snapped_short: float | None = None
    if abs(short_s - cal.width_m) <= cal.tolerance_m:
        snapped_short = cal.width_m
    elif cal.allow_back_to_back:
        paired = 2.0 * cal.width_m + 0.10
        if abs(short_s - paired) <= cal.tolerance_m + 0.12:
            snapped_short = paired
    if snapped_short is None:
        return None

    # Check single rack length or contiguous multi-bay rack row (1x, 2x, 3x length).
    k = max(1, min(3, int(round(long_s / cal.length_m))))
    target_long = k * cal.length_m
    if abs(long_s - target_long) > cal.tolerance_m * (1.0 + 0.25 * (k - 1)):
        return None

    return (snapped_short, target_long) if short_is_w else (target_long, snapped_short)


def _fit_rack_rect(
    comp_pts: np.ndarray,
    cal: RackCalibration | None,
    pad_m: float,
) -> tuple[tuple[tuple[float, float], tuple[float, float], float], float] | None:
    """Fit a rotated rectangle to post centroids and validate against rack dimensions."""
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(comp_pts.astype(np.float32))
    if cal is not None:
        snapped = _match_calibrated_rack(float(rw), float(rh), cal)
        if snapped is None:
            return None
        final_w, final_h = snapped
        err = abs(float(rw) - final_w) + abs(float(rh) - final_h)
    else:
        min_side, max_side = min(rw, rh), max(rw, rh)
        if min_side < 0.25 or min_side > 1.50 or max_side < 0.40 or max_side > 5.0:
            return None
        final_w, final_h = float(rw) + 2.0 * pad_m, float(rh) + 2.0 * pad_m
        err = float(min_side)
    return (((cx, cy), (final_w, final_h), angle), err)


def _split_merged_rack_cluster(
    comp_pts: np.ndarray,
    cal: RackCalibration | None,
    eff_gap: float,
    min_required: int,
    pad_m: float,
) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Decompose an oversized merged post cluster into individual rack rectangles."""
    if len(comp_pts) < 2 * min_required or _fit_rack_rect(comp_pts, cal, pad_m) is not None:
        return []

    width_budgets = (
        [cal.width_m + cal.tolerance_m, 2.0 * cal.width_m + cal.tolerance_m]
        if cal is not None
        else [0.75, 1.50]
    )
    remaining = list(range(len(comp_pts)))
    rects: list[tuple[tuple[float, float], tuple[float, float], float]] = []

    while len(remaining) >= min_required:
        rem_pts = comp_pts[remaining]
        best: (
            tuple[
                tuple[float | int, float | int],
                tuple[tuple[float, float], tuple[float, float], float],
                list[int],
            ]
            | None
        ) = None

        for max_w in width_budgets:
            for a in range(len(remaining)):
                idx_a = remaining[a]
                for b in range(a + 1, len(remaining)):
                    idx_b = remaining[b]
                    vec = comp_pts[idx_b] - comp_pts[idx_a]
                    dist = float(np.hypot(vec[0], vec[1]))
                    if dist < 0.20:
                        continue
                    u = vec / dist
                    n = np.array([-u[1], u[0]], dtype=np.float64)
                    s = rem_pts @ u
                    t = rem_pts @ n

                    for t0 in t:
                        mask = (t >= t0 - 1e-6) & (t <= t0 + max_w + 1e-6)
                        local_idx = np.nonzero(mask)[0]
                        if len(local_idx) < min_required:
                            continue
                        order = np.argsort(s[local_idx])
                        sorted_local = local_idx[order]
                        sorted_s = s[sorted_local]

                        run_start = 0
                        for k in range(len(sorted_local)):
                            is_end = (
                                k == len(sorted_local) - 1
                                or (sorted_s[k + 1] - sorted_s[k]) > eff_gap
                            )
                            if not is_end:
                                continue
                            if k - run_start + 1 >= min_required:
                                run = [remaining[int(li)] for li in sorted_local[run_start:k + 1]]
                                fit = _fit_rack_rect(comp_pts[run], cal, pad_m)
                                if fit is not None:
                                    rect, err = fit
                                    score = (
                                        (-err, len(run)) if cal is not None else (len(run), -err)
                                    )
                                    if best is None or score > best[0]:
                                        best = (score, rect, run)
                            run_start = k + 1

            if best is not None:
                break

        if best is None:
            break
        rects.append(best[1])
        used = set(best[2])
        remaining = [idx for idx in remaining if idx not in used]

    return rects


def reconstruct_rack_rectangles(
    post_centroids: list[tuple[float, float]],
    confirmed_post_keys: set[tuple[int, int]] | None = None,
    max_leg_gap_m: float = 1.05,
    pad_m: float = 0.04,
    resolution: float = 0.05,
    key_bin_m: float = 0.15,
    require_camera_confirmation: bool = False,
    min_posts: int = 4,
    calibration: RackCalibration | None = None,
) -> set[tuple[int, int]]:
    """Group isolated SLAM rack posts into crisp rotated-rectangle keepout cells."""
    n = len(post_centroids)
    min_required = 3 if require_camera_confirmation else max(4, int(min_posts))
    if n < min_required:
        return set()
    if require_camera_confirmation and not confirmed_post_keys:
        return set()

    cal = calibration if (calibration is not None and calibration.enabled) else None
    eff_gap = max_leg_gap_m
    if cal is not None:
        eff_gap = min(1.50, max(max_leg_gap_m, max(cal.width_m, cal.length_m * 0.55) + 0.15))

    pts = np.asarray(post_centroids, dtype=np.float64)
    visited = [False] * n
    cells: set[tuple[int, int]] = set()
    gap2 = eff_gap * eff_gap

    for i in range(n):
        if visited[i]:
            continue
        comp_idx: list[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp_idx.append(cur)
            dx = pts[:, 0] - pts[cur, 0]
            dy = pts[:, 1] - pts[cur, 1]
            nbrs = np.nonzero((dx * dx + dy * dy) <= gap2)[0]
            for nb in nbrs:
                inb = int(nb)
                if not visited[inb]:
                    visited[inb] = True
                    stack.append(inb)

        if len(comp_idx) < min_required:
            continue

        if require_camera_confirmation:
            confirmed = False
            for idx in comp_idx:
                kx = int(round(pts[idx, 0] / key_bin_m))
                ky = int(round(pts[idx, 1] / key_bin_m))
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        if (kx + ox, ky + oy) in confirmed_post_keys:
                            confirmed = True
                            break
                    if confirmed:
                        break
                if confirmed:
                    break
            if not confirmed:
                continue

        comp_pts = pts[comp_idx]
        fit = _fit_rack_rect(comp_pts, cal, pad_m)
        if fit is not None:
            rects = [fit[0]]
        elif len(comp_pts) >= 2 * min_required:
            rects = _split_merged_rack_cluster(comp_pts, cal, eff_gap, min_required, pad_m)
        else:
            continue

        for expanded in rects:
            box = cv2.boxPoints(expanded)
            gx_min = int(math.floor(float(np.min(box[:, 0])) / resolution))
            gx_max = int(math.floor(float(np.max(box[:, 0])) / resolution))
            gy_min = int(math.floor(float(np.min(box[:, 1])) / resolution))
            gy_max = int(math.floor(float(np.max(box[:, 1])) / resolution))
            w_cells = gx_max - gx_min + 1
            h_cells = gy_max - gy_min + 1
            if w_cells <= 0 or h_cells <= 0 or w_cells > 200 or h_cells > 200:
                continue

            poly_px = np.column_stack([
                (box[:, 0] / resolution) - gx_min,
                (box[:, 1] / resolution) - gy_min,
            ]).astype(np.int32)
            raster = np.zeros((h_cells, w_cells), dtype=np.uint8)
            cv2.fillConvexPoly(raster, poly_px, 1)
            ys, xs = np.nonzero(raster)
            for lx, ly in zip(xs, ys):
                cells.add((gx_min + int(lx), gy_min + int(ly)))

    return cells


class SemanticObstacleGrid:
    """Persistent map-frame accumulator for fused semantic obstacles and camera coverage."""

    def __init__(self, resolution: float = 0.05) -> None:
        """Initialize sparse grid accumulator."""
        self.resolution = resolution
        self.hits: dict[tuple[int, int], int] = {}
        self.rack_post_hits: dict[tuple[int, int], int] = {}
        self.reconstructed_rack_cells: set[tuple[int, int]] = set()
        self.coverage: set[tuple[int, int]] = set()
        self.lidar_rack_obs = 0
        self.ground_obs = 0

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.resolution)), int(math.floor(y / self.resolution)))

    def add_rack_post_evidence(
        self, matched_posts: list[tuple[float, float]], key_bin_m: float = 0.15
    ) -> None:
        """Record camera-confirmed rack evidence on matched isolated SLAM posts."""
        if not matched_posts:
            return
        unique_keys = {
            (int(round(px / key_bin_m)), int(round(py / key_bin_m)))
            for px, py in matched_posts
        }
        for key in unique_keys:
            self.rack_post_hits[key] = self.rack_post_hits.get(key, 0) + 1
        self.lidar_rack_obs += 1

    def update_rack_geometry(
        self,
        post_centroids: list[tuple[float, float]],
        min_hits: int = 2,
        require_camera_confirmation: bool = False,
        calibration: RackCalibration | None = None,
    ) -> None:
        """Recompute exact rectangular rack footprints from live SLAM posts."""
        confirmed_keys = (
            {k for k, v in self.rack_post_hits.items() if v >= min_hits}
            if require_camera_confirmation
            else None
        )
        self.reconstructed_rack_cells = reconstruct_rack_rectangles(
            post_centroids,
            confirmed_keys,
            resolution=self.resolution,
            require_camera_confirmation=require_camera_confirmation,
            calibration=calibration,
        )

    def add_observation(self, obs: FusedObstacleObservation) -> None:
        """Accumulate hit counts for one observation (unique cells per frame)."""
        unique_cells = {self._cell(x, y) for x, y in obs.map_points}
        for cell in unique_cells:
            self.hits[cell] = self.hits.get(cell, 0) + 1
        if obs.source == 'camera_lidar':
            self.lidar_rack_obs += 1
        else:
            self.ground_obs += 1

    def mark_camera_frustum(
        self,
        cam_x: float,
        cam_y: float,
        cam_yaw: float,
        half_fov_rad: float = 0.50,
        min_range_m: float = 0.40,
        max_range_m: float = 3.80,
    ) -> None:
        """Mark map cells inside the camera horizontal frustum as visually inspected."""
        angles = np.linspace(cam_yaw - half_fov_rad, cam_yaw + half_fov_rad, 15)
        dists = np.arange(min_range_m, max_range_m + 1e-6, self.resolution * 2.0)
        for ang in angles:
            ca, sa = math.cos(float(ang)), math.sin(float(ang))
            for r in dists:
                self.coverage.add(self._cell(cam_x + float(r) * ca, cam_y + float(r) * sa))

    def confirmed_points(self, min_hits: int = 2) -> list[tuple[float, float]]:
        """Return (x, y) world centers for reconstructed racks and confirmed ground obstacles."""
        res = self.resolution
        all_cells = set(self.reconstructed_rack_cells)
        for cell, count in self.hits.items():
            if count >= min_hits:
                all_cells.add(cell)
        return [((gx + 0.5) * res, (gy + 0.5) * res) for gx, gy in all_cells]

    def export_keepout_mask(
        self,
        slam_yaml_path: str,
        output_prefix: str,
        inflation_m: float = 0.20,
        min_hits: int = 2,
    ) -> tuple[str, str, int]:
        """Rasterize confirmed semantic obstacles onto the exact SLAM map grid atomically."""
        with open(slam_yaml_path, 'r') as f:
            slam_meta = yaml.safe_load(f)

        slam_img_path = os.path.join(os.path.dirname(slam_yaml_path), slam_meta['image'])
        with Image.open(slam_img_path) as img:
            width, height = img.size

        res = float(slam_meta['resolution'])
        ox = float(slam_meta['origin'][0])
        oy = float(slam_meta['origin'][1])

        mask = np.full((height, width), FREE_PIXEL, dtype=np.uint8)
        pts = self.confirmed_points(min_hits=min_hits)
        for mx, my in pts:
            col = int((mx - ox) / res)
            row = height - 1 - int((my - oy) / res)
            if 0 <= col < width and 0 <= row < height:
                mask[row, col] = KEEPOUT_PIXEL

        inflate_px = max(1, int(round(inflation_m / res)))
        if pts and inflate_px > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * inflate_px + 1, 2 * inflate_px + 1)
            )
            occupied = (mask == KEEPOUT_PIXEL).astype(np.uint8)
            dilated = cv2.dilate(occupied, kernel)
            mask[dilated > 0] = KEEPOUT_PIXEL

        abs_prefix = os.path.abspath(output_prefix)
        os.makedirs(os.path.dirname(abs_prefix), exist_ok=True)
        pgm_path = abs_prefix + '.pgm'
        yaml_path = abs_prefix + '.yaml'
        staging_pgm = abs_prefix + '.staging.pgm'
        staging_yaml = abs_prefix + '.staging.yaml'

        Image.fromarray(mask, mode='L').save(staging_pgm)
        meta_text = (
            f'image: {os.path.basename(pgm_path)}\n'
            'mode: trinary\n'
            f'resolution: {res:.3f}\n'
            f'origin: [{ox}, {oy}, 0]\n'
            'negate: 0\n'
            'occupied_thresh: 0.65\n'
            'free_thresh: 0.196\n'
        )
        with open(staging_yaml, 'w') as f:
            f.write(meta_text)

        # Atomic promotion only after staging files are written cleanly.
        os.replace(staging_pgm, pgm_path)
        os.replace(staging_yaml, yaml_path)
        keepout_cells = int(np.count_nonzero(mask == KEEPOUT_PIXEL))
        return pgm_path, yaml_path, keepout_cells
