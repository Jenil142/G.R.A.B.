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


def rack_index_to_name(index: int) -> str:
    """Convert a 1-based rack index to Excel-style alphabetic name (1->A, 27->AA)."""
    if index < 1:
        raise ValueError(f'rack index must be >= 1, got {index}')
    chars: list[str] = []
    n = index
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord('A') + rem))
    return ''.join(reversed(chars))


@dataclass(frozen=True)
class DetectedRack:
    """Clean measured warehouse rack rectangle in map frame."""

    rack_id: int
    cx: float
    cy: float
    length_m: float   # longer side (outer physical extent)
    width_m: float    # shorter side (outer physical extent)
    yaw_rad: float    # orientation of the length axis in [-pi/2, pi/2)
    height_m: float
    num_posts: int
    source: str       # 'post_grid' or 'solid_block'
    name: str = ''

    def to_min_area_rect(self) -> tuple[tuple[float, float], tuple[float, float], float]:
        """Return OpenCV minAreaRect tuple ((cx, cy), (length_m, width_m), yaw_deg)."""
        return ((self.cx, self.cy), (self.length_m, self.width_m), math.degrees(self.yaw_rad))

    def corners_xy(self) -> np.ndarray:
        """Return (4, 2) counter-clockwise rectangle corners in map frame."""
        c = math.cos(self.yaw_rad)
        s = math.sin(self.yaw_rad)
        hl = 0.5 * self.length_m
        hw = 0.5 * self.width_m
        local = np.array(
            [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]],
            dtype=np.float64,
        )
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return (local @ rot.T) + np.array([self.cx, self.cy], dtype=np.float64)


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


def _normalize_yaw_half_pi(yaw: float) -> float:
    """Normalize a line orientation angle to [-pi/2, pi/2)."""
    wrapped = ((yaw + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    if wrapped >= 0.5 * math.pi - 1e-9:
        wrapped -= math.pi
    return float(wrapped)


def _detect_wall_segments(
    wall_mask: np.ndarray, resolution: float
) -> list[tuple[float, float, float, float]]:
    """Detect and merge collinear room-wall line segments in grid pixel coordinates."""
    if not np.any(wall_mask):
        return []
    binary = (wall_mask > 0).astype(np.uint8)
    edges = binary - cv2.erode(binary, np.ones((3, 3), dtype=np.uint8))
    lines = cv2.HoughLinesP(
        edges * 255,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(10, int(0.8 / resolution)),
        minLineLength=max(8, int(0.6 / resolution)),
        maxLineGap=max(10, int(1.6 / resolution)),
    )
    if lines is None:
        return []

    raw_segs: list[tuple[float, float, float, float]] = [
        (float(x1), float(y1), float(x2), float(y2))
        for x1, y1, x2, y2 in lines[:, 0, :]
    ]
    ang_tol = math.radians(5.0)
    perp_tol_px = 0.18 / resolution
    gap_tol_px = 3.0 / resolution

    merged: list[tuple[float, float, float, float]] = []
    used = [False] * len(raw_segs)
    order = sorted(
        range(len(raw_segs)),
        key=lambda i: math.hypot(
            raw_segs[i][2] - raw_segs[i][0], raw_segs[i][3] - raw_segs[i][1]
        ),
        reverse=True,
    )
    for idx in order:
        if used[idx]:
            continue
        used[idx] = True
        x1, y1, x2, y2 = raw_segs[idx]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        base_ang = math.atan2(dy, dx) % math.pi
        pts = [(x1, y1), (x2, y2)]

        changed = True
        while changed:
            changed = False
            s_vals = [px * ux + py * uy for px, py in pts]
            t_vals = [px * nx + py * ny for px, py in pts]
            s_min, s_max = min(s_vals), max(s_vals)
            t_mean = sum(t_vals) / len(t_vals)

            for j in order:
                if used[j]:
                    continue
                ax1, ay1, ax2, ay2 = raw_segs[j]
                adx, ady = ax2 - ax1, ay2 - ay1
                if math.hypot(adx, ady) < 1e-6:
                    continue
                ang = math.atan2(ady, adx) % math.pi
                adiff = abs(((ang - base_ang + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
                if adiff > ang_tol:
                    continue
                t1 = ax1 * nx + ay1 * ny
                t2 = ax2 * nx + ay2 * ny
                if max(abs(t1 - t_mean), abs(t2 - t_mean)) > perp_tol_px:
                    continue
                sa1 = ax1 * ux + ay1 * uy
                sa2 = ax2 * ux + ay2 * uy
                if max(sa1, sa2) < s_min - gap_tol_px or min(sa1, sa2) > s_max + gap_tol_px:
                    continue
                used[j] = True
                pts.extend([(ax1, ay1), (ax2, ay2)])
                changed = True

        s_vals = [px * ux + py * uy for px, py in pts]
        t_vals = [px * nx + py * ny for px, py in pts]
        s_min, s_max = min(s_vals), max(s_vals)
        t_mean = sum(t_vals) / len(t_vals)
        merged.append((
            s_min * ux + t_mean * nx,
            s_min * uy + t_mean * ny,
            s_max * ux + t_mean * nx,
            s_max * uy + t_mean * ny,
        ))
    return merged


def _build_extended_wall_mask(
    wall_mask: np.ndarray,
    resolution: float,
    buffer_m: float,
    min_wall_span_m: float = 1.8,
    end_extension_m: float = 4.0,
) -> np.ndarray:
    """Extend long Hough room-wall lines and dilate by buffer_m to suppress wall specks."""
    h_grid, w_grid = wall_mask.shape[:2]
    line_mask = np.zeros((h_grid, w_grid), dtype=np.uint8)
    segs = _detect_wall_segments(wall_mask, resolution)
    if not segs:
        return line_mask

    ext_px = end_extension_m / resolution
    drew = False
    for x1, y1, x2, y2 in segs:
        span_px = math.hypot(x2 - x1, y2 - y1)
        if span_px * resolution < min_wall_span_m or span_px < 1e-6:
            continue
        ux = (x2 - x1) / span_px
        uy = (y2 - y1) / span_px
        p1 = (int(round(x1 - ux * ext_px)), int(round(y1 - uy * ext_px)))
        p2 = (int(round(x2 + ux * ext_px)), int(round(y2 + uy * ext_px)))
        ok, cp1, cp2 = cv2.clipLine((0, 0, w_grid, h_grid), p1, p2)
        if ok:
            cv2.line(line_mask, cp1, cp2, 1, thickness=1)
            drew = True

    if not drew:
        return line_mask
    buf_px = max(1, int(round(buffer_m / resolution)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * buf_px + 1, 2 * buf_px + 1))
    return cv2.dilate(line_mask, kernel)


def estimate_dominant_wall_yaw(
    occ_grid: np.ndarray,
    resolution: float,
    max_post_extent_m: float = 0.22,
    min_wall_span_m: float = 1.8,
) -> float | None:
    """Estimate dominant Manhattan wall orientation in [-pi/2, pi/2) from long SLAM walls."""
    occ = (occ_grid >= 65).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    wall_mask = np.zeros_like(occ)
    for lbl in range(1, num_labels):
        w_m = float(stats[lbl, cv2.CC_STAT_WIDTH]) * resolution
        h_m = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * resolution
        if max(w_m, h_m) > max_post_extent_m:
            wall_mask[labels == lbl] = 1

    segs = _detect_wall_segments(wall_mask, resolution)
    sum_cos = 0.0
    sum_sin = 0.0
    total_len_m = 0.0
    for x1, y1, x2, y2 in segs:
        span_m = math.hypot(x2 - x1, y2 - y1) * resolution
        if span_m < min_wall_span_m:
            continue
        ang = math.atan2(y2 - y1, x2 - x1)
        sum_cos += span_m * math.cos(4.0 * ang)
        sum_sin += span_m * math.sin(4.0 * ang)
        total_len_m += span_m

    if total_len_m < min_wall_span_m:
        return None
    if (math.hypot(sum_cos, sum_sin) / total_len_m) < 0.65:
        return None
    return _normalize_yaw_half_pi(0.25 * math.atan2(sum_sin, sum_cos))


def extract_post_centroids(
    occ_grid: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    max_post_extent_m: float = 0.22,
    wall_buffer_m: float = 0.30,
    exclude_circles: list[tuple[float, float, float]] | None = None,
    extend_wall_lines: bool = True,
    wall_line_buffer_m: float = 0.28,
) -> list[tuple[float, float]]:
    """Extract (x, y) map centroids of isolated rack posts, rejecting walls and dynamic tracks."""
    occ = (occ_grid >= 65).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(occ, connectivity=8)

    # Build a dilated wall mask so wall-mounted pilasters/trim and occluded wall specks
    # are never treated as rack legs.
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
        if extend_wall_lines:
            ext_zone = _build_extended_wall_mask(wall_mask, resolution, wall_line_buffer_m)
            wall_zone = np.maximum(wall_zone, ext_zone)
    else:
        wall_zone = wall_mask

    h_grid, w_grid = occ.shape
    posts: list[tuple[float, float]] = []
    for _, cx, cy in candidate_posts:
        ix = min(w_grid - 1, max(0, int(round(cx))))
        iy = min(h_grid - 1, max(0, int(round(cy))))
        if wall_zone[iy, ix] > 0:
            continue
        px = origin_x + (cx + 0.5) * resolution
        py = origin_y + (cy + 0.5) * resolution
        if exclude_circles and any(
            (px - ex) * (px - ex) + (py - ey) * (py - ey) <= er * er
            for ex, ey, er in exclude_circles
        ):
            continue
        posts.append((px, py))
    return posts


def extract_scan_post_centroids(
    scan_xy: np.ndarray,
    max_cluster_gap_m: float = 0.08,
    min_cluster_points: int = 2,
    min_post_span_m: float = 0.005,
    max_post_span_m: float = 0.18,
    min_isolation_m: float = 0.15,
) -> np.ndarray:
    """Extract isolated rack post centroids from angle-ordered 2D laser scan points."""
    pts = np.asarray(scan_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    pts = pts[:, :2]
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    if pts.shape[0] == 1:
        clusters = [pts]
    else:
        diffs = np.diff(pts, axis=0)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        breaks = np.nonzero(dists > max_cluster_gap_m)[0] + 1
        clusters = np.split(pts, breaks)

    candidate_centroids: list[np.ndarray] = []
    wall_clusters: list[np.ndarray] = []
    for cluster in clusters:
        n_pts = cluster.shape[0]
        if n_pts <= 1:
            span = 0.0
        elif n_pts <= 64:
            delta = cluster[:, None, :] - cluster[None, :, :]
            span = float(np.sqrt(np.max(np.sum(delta * delta, axis=-1))))
        else:
            span = float(np.hypot(np.ptp(cluster[:, 0]), np.ptp(cluster[:, 1])))

        if span > max_post_span_m:
            wall_clusters.append(cluster)
        elif n_pts >= min_cluster_points and min_post_span_m <= span <= max_post_span_m:
            candidate_centroids.append(np.mean(cluster, axis=0))

    if not candidate_centroids:
        return np.empty((0, 2), dtype=np.float64)

    if wall_clusters:
        wall_pts = np.vstack(wall_clusters)
        min_iso2 = min_isolation_m * min_isolation_m
        kept = [
            c for c in candidate_centroids
            if float(np.min(
                (wall_pts[:, 0] - c[0]) ** 2 + (wall_pts[:, 1] - c[1]) ** 2
            )) >= min_iso2
        ]
    else:
        kept = candidate_centroids

    if not kept:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(kept, dtype=np.float64).reshape((-1, 2))


def _in_exclude_circles(
    px: float,
    py: float,
    exclude_circles: list[tuple[float, float, float]] | None,
) -> bool:
    """Return True if (px, py) lies inside any (cx, cy, radius) exclusion circle."""
    if not exclude_circles:
        return False
    return any(
        (px - ex) * (px - ex) + (py - ey) * (py - ey) <= er * er
        for ex, ey, er in exclude_circles
    )


class LivePostAccumulator:
    """Grid-binned map-frame accumulator for live LiDAR post detections."""

    def __init__(
        self,
        bin_m: float = 0.12,
        min_hits: int = 3,
        merge_radius_m: float = 0.15,
    ) -> None:
        """Initialize accumulator grid bin size, confirmation threshold, and merge radius."""
        self.bin_m = float(bin_m)
        self.min_hits = int(min_hits)
        self.merge_radius_m = float(merge_radius_m)
        self._bins: dict[tuple[int, int], tuple[float, float, int]] = {}

    def add_points(
        self,
        map_points_xy: np.ndarray,
        exclude_circles: list[tuple[float, float, float]] | None = None,
    ) -> None:
        """Accumulate map-frame post points, skipping any inside exclude_circles."""
        pts = np.asarray(map_points_xy, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return
        for row in pts:
            px, py = float(row[0]), float(row[1])
            if not (math.isfinite(px) and math.isfinite(py)):
                continue
            if _in_exclude_circles(px, py, exclude_circles):
                continue
            bx = int(math.floor(px / self.bin_m))
            by = int(math.floor(py / self.bin_m))
            best_key = (bx, by)
            best_d2 = self.bin_m * self.bin_m
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cand = (bx + dx, by + dy)
                    entry = self._bins.get(cand)
                    if entry is None:
                        continue
                    mx = entry[0] / float(entry[2])
                    my = entry[1] / float(entry[2])
                    d2 = (px - mx) * (px - mx) + (py - my) * (py - my)
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_key = cand
            sx, sy, cnt = self._bins.get(best_key, (0.0, 0.0, 0))
            self._bins[best_key] = (sx + px, sy + py, cnt + 1)

    def confirmed_centroids(
        self,
        exclude_circles: list[tuple[float, float, float]] | None = None,
    ) -> list[tuple[float, float]]:
        """Return mean centroids for bins with at least min_hits outside exclude_circles."""
        out: list[tuple[float, float]] = []
        for sx, sy, cnt in self._bins.values():
            if cnt < self.min_hits:
                continue
            cx = sx / float(cnt)
            cy = sy / float(cnt)
            if _in_exclude_circles(cx, cy, exclude_circles):
                continue
            out.append((cx, cy))
        return out

    def merge_with_map_posts(
        self,
        map_posts: list[tuple[float, float]],
        exclude_circles: list[tuple[float, float, float]] | None = None,
    ) -> list[tuple[float, float]]:
        """Return map_posts plus confirmed live posts farther than merge_radius_m from any map."""
        merged = list(map_posts)
        r2 = self.merge_radius_m * self.merge_radius_m
        for lx, ly in self.confirmed_centroids(exclude_circles=exclude_circles):
            if all(
                (lx - mx) * (lx - mx) + (ly - my) * (ly - my) > r2
                for mx, my in map_posts
            ):
                merged.append((lx, ly))
        return merged


class RackNameRegistry:
    """Stateful map-frame registry assigning persistent A/B/C... names to detected racks."""

    def __init__(self, match_radius_m: float = 0.60) -> None:
        """Initialize registry with centroid matching radius in meters."""
        self.match_radius_m = float(match_radius_m)
        self._entries: list[tuple[str, float, float]] = []
        self._next_index = 1

    def assign_names(self, racks: list[DetectedRack]) -> list[DetectedRack]:
        """Match racks to existing names by proximity and assign new letters deterministically."""
        if not racks:
            return []

        pairs: list[tuple[float, int, int]] = []
        for r_idx, rack in enumerate(racks):
            for e_idx, (_, ex, ey) in enumerate(self._entries):
                dist = math.hypot(rack.cx - ex, rack.cy - ey)
                if dist <= self.match_radius_m:
                    pairs.append((dist, r_idx, e_idx))
        pairs.sort(key=lambda item: item[0])

        assigned: dict[int, str] = {}
        used_entries: set[int] = set()
        for _, r_idx, e_idx in pairs:
            if r_idx in assigned or e_idx in used_entries:
                continue
            name = self._entries[e_idx][0]
            self._entries[e_idx] = (name, racks[r_idx].cx, racks[r_idx].cy)
            assigned[r_idx] = name
            used_entries.add(e_idx)

        unmatched = [i for i in range(len(racks)) if i not in assigned]
        unmatched.sort(
            key=lambda i: (
                round(racks[i].cy, 1),
                round(racks[i].cx, 1),
                racks[i].cy,
                racks[i].cx,
            )
        )
        for r_idx in unmatched:
            name = rack_index_to_name(self._next_index)
            self._next_index += 1
            self._entries.append((name, racks[r_idx].cx, racks[r_idx].cy))
            assigned[r_idx] = name

        return [
            DetectedRack(
                rack_id=r.rack_id,
                cx=r.cx,
                cy=r.cy,
                length_m=r.length_m,
                width_m=r.width_m,
                yaw_rad=r.yaw_rad,
                height_m=r.height_m,
                num_posts=r.num_posts,
                source=r.source,
                name=assigned[i],
            )
            for i, r in enumerate(racks)
        ]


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


def _snap_yaw_mod90(yaw_rad: float, dominant_yaw_rad: float | None) -> float:
    """Snap yaw to dominant_yaw_rad or dominant_yaw_rad + pi/2 if within 10 degrees."""
    if dominant_yaw_rad is None:
        return _normalize_yaw_half_pi(yaw_rad)
    half_pi = 0.5 * math.pi
    best = _normalize_yaw_half_pi(yaw_rad)
    for offset in (0.0, half_pi):
        cand = _normalize_yaw_half_pi(dominant_yaw_rad + offset)
        diff = abs(((best - cand + half_pi) % math.pi) - half_pi)
        if diff <= math.radians(10.0):
            return cand
    return best


def _estimate_cluster_axes(
    pts: np.ndarray,
    dominant_yaw_rad: float | None = None,
    pair_max_dist_m: float = 1.05,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate orthogonal rack axes (yaw90, u, v) via nearby post-pair histogram."""
    n = len(pts)
    half_pi = 0.5 * math.pi
    angles: list[float] = []
    weights: list[float] = []
    max_d = max(1.0, pair_max_dist_m)
    for i in range(n):
        for j in range(i + 1, n):
            dx = float(pts[j, 0] - pts[i, 0])
            dy = float(pts[j, 1] - pts[i, 1])
            dist = math.hypot(dx, dy)
            if 0.12 <= dist <= max_d:
                angles.append(math.atan2(dy, dx) % half_pi)
                weights.append(1.0)

    if angles:
        hist = np.zeros(90, dtype=np.float64)
        for ang, w in zip(angles, weights):
            b = int(round(math.degrees(ang))) % 90
            hist[b] += w
        kernel = np.array([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25], dtype=np.float64)
        padded = np.concatenate([hist[-3:], hist, hist[:3]])
        smoothed = np.convolve(padded, kernel, mode='valid')
        peak_rad = math.radians(float(np.argmax(smoothed)))

        win = math.radians(8.0)
        sc = 0.0
        ss = 0.0
        for ang, w in zip(angles, weights):
            diff = abs(((ang - peak_rad + 0.25 * math.pi) % half_pi) - 0.25 * math.pi)
            if diff <= win:
                sc += w * math.cos(4.0 * ang)
                ss += w * math.sin(4.0 * ang)
        yaw90 = (0.25 * math.atan2(ss, sc)) % half_pi if (sc != 0.0 or ss != 0.0) else peak_rad
    else:
        centered = pts - np.mean(pts, axis=0, keepdims=True)
        cov = centered.T @ centered
        _, vecs = np.linalg.eigh(cov)
        major = vecs[:, 1]
        yaw90 = math.atan2(float(major[1]), float(major[0])) % half_pi

    if dominant_yaw_rad is not None:
        dom90 = dominant_yaw_rad % half_pi
        diff = abs(((yaw90 - dom90 + 0.25 * math.pi) % half_pi) - 0.25 * math.pi)
        if diff <= math.radians(10.0):
            yaw90 = dom90

    u = np.array([math.cos(yaw90), math.sin(yaw90)], dtype=np.float64)
    v = np.array([-math.sin(yaw90), math.cos(yaw90)], dtype=np.float64)
    return float(yaw90), u, v


def _group_1d_bands(
    vals: np.ndarray, gap_tol: float = 0.07, max_band_span: float = 0.10
) -> list[np.ndarray]:
    """Cluster sorted 1D coordinates into narrow aligned rail bands."""
    order = np.argsort(vals)
    bands: list[list[int]] = [[int(order[0])]]
    band_start = float(vals[order[0]])
    for idx in order[1:]:
        v = float(vals[idx])
        prev = float(vals[bands[-1][-1]])
        if (v - prev) <= gap_tol and (v - band_start) <= max_band_span:
            bands[-1].append(int(idx))
        else:
            bands.append([int(idx)])
            band_start = v
    return [np.asarray(b, dtype=np.int64) for b in bands]


def _try_depth_split(
    pts: np.ndarray,
    coords: np.ndarray,
    min_required: int,
    depth_trigger_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split a back-to-back rack pair along its depth projection if clean halves exist."""
    span = float(np.max(coords) - np.min(coords))
    if span <= depth_trigger_m or len(pts) < 2 * min_required:
        return None

    bands = _group_1d_bands(coords, gap_tol=0.07, max_band_span=0.10)
    thresholds: list[tuple[float, bool]] = []
    if len(bands) >= 4:
        split_indices = [2]
        if len(bands) > 4:
            mid_k = len(bands) // 2
            if mid_k not in split_indices and 2 <= mid_k <= len(bands) - 2:
                split_indices.append(mid_k)
        for k in split_indices:
            left_hi = float(np.max(coords[bands[k - 1]]))
            right_lo = float(np.min(coords[bands[k]]))
            thresholds.append((0.5 * (left_hi + right_lo), len(bands) >= 6))

    mid = 0.5 * (float(np.min(coords)) + float(np.max(coords)))
    thresholds.append((mid, False))

    for thresh, allow_multi_right in thresholds:
        left_mask = coords < thresh
        right_mask = ~left_mask
        if (
            int(np.count_nonzero(left_mask)) < min_required
            or int(np.count_nonzero(right_mask)) < min_required
        ):
            continue
        left_vals = coords[left_mask]
        right_vals = coords[right_mask]
        if (float(np.min(right_vals)) - float(np.max(left_vals))) < 0.06:
            continue
        left_span = float(np.max(left_vals) - np.min(left_vals))
        right_span = float(np.max(right_vals) - np.min(right_vals))
        left_ok = 0.24 <= left_span <= 0.68
        right_ok = (0.24 <= right_span <= 0.68) or (allow_multi_right and right_span > 0.72)
        if left_ok and right_ok:
            return pts[left_mask], pts[right_mask]
    return None


def _try_length_split(
    pts: np.ndarray,
    coords: np.ndarray,
    min_required: int,
    cal: RackCalibration | None,
    post_width_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split end-to-end racks along their length axis when span exceeds one rack."""
    span = float(np.max(coords) - np.min(coords))
    trigger = (cal.length_m + cal.tolerance_m) if cal is not None else 2.30
    if span <= trigger or len(pts) < 2 * min_required:
        return None

    bands = _group_1d_bands(coords, gap_tol=0.09, max_band_span=0.14)
    if len(bands) < 4:
        return None

    gaps = [
        float(np.min(coords[bands[k + 1]]) - np.max(coords[bands[k]]))
        for k in range(len(bands) - 1)
    ]
    median_gap = float(np.median(gaps))

    best_k: int | None = None
    best_score = -1.0
    for k, gap in enumerate(gaps):
        left_idx = np.concatenate(bands[:k + 1])
        right_idx = np.concatenate(bands[k + 1:])
        if len(left_idx) < min_required or len(right_idx) < min_required:
            continue
        left_span = float(np.max(coords[left_idx]) - np.min(coords[left_idx]))
        right_span = float(np.max(coords[right_idx]) - np.min(coords[right_idx]))
        if left_span < 0.60 or right_span < 0.60:
            continue
        if gap > 0.98:
            score = 100.0 + gap
        elif gap < 0.45 and median_gap > 0.60:
            score = 50.0 + (median_gap - gap)
        elif cal is not None and abs((left_span + post_width_m) - cal.length_m) <= cal.tolerance_m:
            score = 20.0 - abs((left_span + post_width_m) - cal.length_m)
        else:
            continue
        if score > best_score:
            best_score = score
            best_k = k

    if best_k is None:
        return None
    left_idx = np.concatenate(bands[:best_k + 1])
    right_idx = np.concatenate(bands[best_k + 1:])
    return pts[left_idx], pts[right_idx]


def _split_parallel_cluster(
    pts: np.ndarray,
    min_required: int,
    cal: RackCalibration | None,
    dominant_yaw_rad: float | None,
    eff_gap: float,
    post_width_m: float,
    depth: int = 0,
) -> list[np.ndarray]:
    """Recursively split back-to-back and end-to-end parallel rack clusters."""
    if depth >= 6 or len(pts) < 2 * min_required:
        return [pts]

    _, u0, v0 = _estimate_cluster_axes(
        pts, dominant_yaw_rad=dominant_yaw_rad, pair_max_dist_m=max(1.05, eff_gap)
    )
    c0 = pts @ u0
    c1 = pts @ v0
    span0 = float(np.max(c0) - np.min(c0))
    span1 = float(np.max(c1) - np.min(c1))
    if span0 >= span1:
        major_c, minor_c = c0, c1
    else:
        major_c, minor_c = c1, c0

    depth_trigger = (
        min(0.72, cal.width_m + cal.tolerance_m) if cal is not None else 0.72
    )
    # Try minor axis first, then major axis (handles partial 8-post back-to-back pairs
    # where total pair depth ~0.97 m exceeds partial rack length ~0.88 m).
    for axis_c in (minor_c, major_c):
        split = _try_depth_split(pts, axis_c, min_required, depth_trigger)
        if split is not None:
            left_pts, right_pts = split
            return (
                _split_parallel_cluster(
                    left_pts, min_required, cal, dominant_yaw_rad, eff_gap,
                    post_width_m, depth + 1,
                )
                + _split_parallel_cluster(
                    right_pts, min_required, cal, dominant_yaw_rad, eff_gap,
                    post_width_m, depth + 1,
                )
            )

    len_split = _try_length_split(pts, major_c, min_required, cal, post_width_m)
    if len_split is not None:
        left_pts, right_pts = len_split
        return (
            _split_parallel_cluster(
                left_pts, min_required, cal, dominant_yaw_rad, eff_gap,
                post_width_m, depth + 1,
            )
            + _split_parallel_cluster(
                right_pts, min_required, cal, dominant_yaw_rad, eff_gap,
                post_width_m, depth + 1,
            )
        )

    return [pts]


def _fit_single_rack(
    cluster_pts: np.ndarray,
    cal: RackCalibration | None,
    post_width_m: float,
    min_required: int,
    dominant_yaw_rad: float | None = None,
    pair_max_dist_m: float = 1.05,
    default_height_m: float = 0.85,
    rail_tol_m: float = 0.11,
) -> tuple[DetectedRack, float] | None:
    """Fit and validate a single clean rectangular rack from one post sub-cluster."""
    m = len(cluster_pts)
    if m < min_required:
        return None

    yaw90, u, v = _estimate_cluster_axes(
        cluster_pts, dominant_yaw_rad=dominant_yaw_rad, pair_max_dist_m=pair_max_dist_m
    )
    s = cluster_pts @ u
    t = cluster_pts @ v
    s_min, s_max = float(np.min(s)), float(np.max(s))
    t_min, t_max = float(np.min(t)), float(np.max(t))
    span_s = s_max - s_min
    span_t = t_max - t_min

    yaw_rad = yaw90
    if span_t > span_s:
        u, v = v, -u
        s, t = t, -s
        s_min, s_max = float(np.min(s)), float(np.max(s))
        t_min, t_max = float(np.min(t)), float(np.max(t))
        span_s = s_max - s_min
        span_t = t_max - t_min
        yaw_rad = yaw90 + 0.5 * math.pi
    yaw_rad = _normalize_yaw_half_pi(yaw_rad)

    # Edge-alignment check: every post must lie near either the front rail or back rail.
    d_front = np.abs(t - t_min)
    d_back = np.abs(t - t_max)
    min_rail_err = np.minimum(d_front, d_back)
    if float(np.max(min_rail_err)) > rail_tol_m:
        return None

    near_front = d_front <= d_back
    near_back = ~near_front
    front_count = int(np.count_nonzero(near_front))
    back_count = int(np.count_nonzero(near_back))
    if m >= 4:
        if front_count < 2 or back_count < 2:
            return None
        s_front = s[near_front]
        s_back = s[near_back]
        overlap = min(float(np.max(s_front)), float(np.max(s_back))) - max(
            float(np.min(s_front)), float(np.min(s_back))
        )
        if span_s > 1e-6 and overlap < 0.25 * span_s:
            return None
    elif front_count < 1 or back_count < 1:
        return None

    # Use rail/end medians so per-post SLAM quantization jitter averages out cleanly.
    t_lo = float(np.median(t[near_front]))
    t_hi = float(np.median(t[near_back]))
    s_lo = float(np.median(s[s <= s_min + rail_tol_m]))
    s_hi = float(np.median(s[s >= s_max - rail_tol_m]))

    raw_len = (s_hi - s_lo) + post_width_m
    raw_wid = (t_hi - t_lo) + post_width_m
    if raw_wid > raw_len:
        raw_len, raw_wid = raw_wid, raw_len
        yaw_rad = _normalize_yaw_half_pi(yaw_rad + 0.5 * math.pi)

    if cal is not None:
        if abs(raw_wid - cal.width_m) > cal.tolerance_m:
            return None
        snapped = _match_calibrated_rack(raw_wid, raw_len, cal)
        if snapped is None:
            return None
        width_m = min(snapped[0], snapped[1])
        length_m = max(snapped[0], snapped[1])
        fit_err = abs(raw_wid - width_m) + abs(raw_len - length_m) + float(np.mean(min_rail_err))
    else:
        if raw_wid < 0.28 or raw_wid > 0.75 or raw_len < 0.65 or raw_len > 2.40:
            return None
        width_m = raw_wid
        length_m = raw_len
        fit_err = float(np.mean(min_rail_err))

    s_mid = 0.5 * (s_lo + s_hi)
    t_mid = 0.5 * (t_lo + t_hi)
    center = s_mid * u + t_mid * v
    rack = DetectedRack(
        rack_id=0,
        cx=float(center[0]),
        cy=float(center[1]),
        length_m=float(length_m),
        width_m=float(width_m),
        yaw_rad=float(yaw_rad),
        height_m=float(default_height_m),
        num_posts=m,
        source='post_grid',
    )
    return (rack, fit_err)


def _split_merged_rack_cluster(
    comp_pts: np.ndarray,
    cal: RackCalibration | None,
    eff_gap: float,
    min_required: int,
    post_width_m: float,
    dominant_yaw_rad: float | None = None,
    default_height_m: float = 0.85,
) -> list[tuple[DetectedRack, np.ndarray]]:
    """Decompose an oversized merged post cluster (e.g. L-corner) into individual racks."""
    if len(comp_pts) < 2 * min_required:
        return []

    max_w = (cal.width_m + cal.tolerance_m) if cal is not None else 0.75
    remaining = list(range(len(comp_pts)))
    results: list[tuple[DetectedRack, np.ndarray]] = []

    while len(remaining) >= min_required:
        rem_pts = comp_pts[remaining]
        best: tuple[tuple[float | int, float | int], DetectedRack, list[int]] | None = None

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
                            fit = _fit_single_rack(
                                comp_pts[run],
                                cal=cal,
                                post_width_m=post_width_m,
                                min_required=min_required,
                                dominant_yaw_rad=dominant_yaw_rad,
                                pair_max_dist_m=max(1.05, eff_gap),
                                default_height_m=default_height_m,
                                rail_tol_m=0.08 if cal is None else 0.11,
                            )
                            if fit is not None:
                                rack, err = fit
                                score = (
                                    (-err, len(run)) if cal is not None else (len(run), -err)
                                )
                                if best is None or score > best[0]:
                                    best = (score, rack, run)
                        run_start = k + 1

        if best is None:
            break
        results.append((best[1], comp_pts[best[2]]))
        used = set(best[2])
        remaining = [idx for idx in remaining if idx not in used]

    return results


def _cluster_is_confirmed(
    cluster_pts: np.ndarray,
    confirmed_post_keys: set[tuple[int, int]] | None,
    key_bin_m: float,
) -> bool:
    """Return True if any post in cluster_pts matches a camera-confirmed post bin."""
    if not confirmed_post_keys:
        return False
    for px, py in cluster_pts:
        kx = int(round(float(px) / key_bin_m))
        ky = int(round(float(py) / key_bin_m))
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                if (kx + ox, ky + oy) in confirmed_post_keys:
                    return True
    return False


def _detect_solid_block_racks(
    occ_grid: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    existing_racks: list[DetectedRack],
    cal: RackCalibration | None,
    dominant_yaw_rad: float | None,
    confirmed_post_keys: set[tuple[int, int]] | None,
    key_bin_m: float,
    require_camera_confirmation: bool,
    default_height_m: float,
    exclude_circles: list[tuple[float, float, float]] | None = None,
) -> list[DetectedRack]:
    """Detect solid-sided warehouse racks in an occupancy grid away from room walls."""
    occ = (occ_grid >= 65).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    if num_labels <= 1:
        return []

    wall_seed_mask = np.zeros_like(occ)
    long_wall_mask = np.zeros_like(occ)
    for lbl in range(1, num_labels):
        w_m = float(stats[lbl, cv2.CC_STAT_WIDTH]) * resolution
        h_m = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * resolution
        if max(w_m, h_m) > 2.50:
            wall_seed_mask[labels == lbl] = 1
            long_wall_mask[labels == lbl] = 1
        elif max(w_m, h_m) > 0.22:
            if min(w_m, h_m) <= 0.25:
                wall_seed_mask[labels == lbl] = 1
            else:
                ys, xs = np.nonzero(labels == lbl)
                pts_px = np.column_stack([xs, ys]).astype(np.float32)
                _, (rw_px, rh_px), _ = cv2.minAreaRect(pts_px)
                if (min(float(rw_px), float(rh_px)) + 1.0) * resolution <= 0.25:
                    wall_seed_mask[labels == lbl] = 1

    room_wall_zone = _build_extended_wall_mask(
        wall_seed_mask, resolution, buffer_m=0.25, min_wall_span_m=2.60
    )
    if np.any(long_wall_mask):
        buf_px = max(1, int(round(0.20 / resolution)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * buf_px + 1, 2 * buf_px + 1))
        room_wall_zone = np.maximum(room_wall_zone, cv2.dilate(long_wall_mask, kernel))

    racks: list[DetectedRack] = []
    for lbl in range(1, num_labels):
        w_m = float(stats[lbl, cv2.CC_STAT_WIDTH]) * resolution
        h_m = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * resolution
        if max(w_m, h_m) < 0.95 or max(w_m, h_m) > 2.50 or min(w_m, h_m) < 0.25:
            continue

        comp_mask = (labels == lbl)
        comp_area = int(np.count_nonzero(comp_mask))
        if comp_area < 12:
            continue
        if int(np.count_nonzero(comp_mask & (room_wall_zone > 0))) > 0.15 * comp_area:
            continue

        ys, xs = np.nonzero(comp_mask)
        world_pts = np.column_stack([
            origin_x + (xs.astype(np.float64) + 0.5) * resolution,
            origin_y + (ys.astype(np.float64) + 0.5) * resolution,
        ])
        (cx, cy), (rw, rh), angle_deg = cv2.minAreaRect(world_pts.astype(np.float32))
        yaw_rad = math.radians(float(angle_deg))
        raw_len = float(rw) + resolution
        raw_wid = float(rh) + resolution
        if raw_wid > raw_len:
            raw_len, raw_wid = raw_wid, raw_len
            yaw_rad += 0.5 * math.pi
        yaw_rad = _snap_yaw_mod90(yaw_rad, dominant_yaw_rad)

        if cal is not None:
            if abs(raw_wid - cal.width_m) > cal.tolerance_m:
                continue
            snapped = _match_calibrated_rack(raw_wid, raw_len, cal)
            if snapped is None:
                continue
            width_m = min(snapped[0], snapped[1])
            length_m = max(snapped[0], snapped[1])
        else:
            if (
                raw_wid < 0.30
                or raw_wid > 0.72
                or raw_len < 1.00
                or raw_len > 2.40
                or (raw_len / max(raw_wid, 1e-6)) < 2.0
            ):
                continue
            width_m = raw_wid
            length_m = raw_len

        hull = cv2.convexHull(world_pts.astype(np.float32))
        hull_area = float(cv2.contourArea(hull))
        rect_area = max(1e-6, float(rw) * float(rh))
        if (hull_area / rect_area) < 0.78:
            continue

        cx_f, cy_f = float(cx), float(cy)
        if exclude_circles and any(
            (cx_f - ex) ** 2 + (cy_f - ey) ** 2 <= er * er
            for ex, ey, er in exclude_circles
        ):
            continue
        if any(
            math.hypot(cx_f - r.cx, cy_f - r.cy) < 0.5 * max(length_m, r.length_m)
            and abs(cy_f - r.cy) < 0.5 * (width_m + r.width_m) + 0.10
            for r in existing_racks
        ):
            continue
        if require_camera_confirmation and not _cluster_is_confirmed(
            world_pts, confirmed_post_keys, key_bin_m
        ):
            continue

        racks.append(
            DetectedRack(
                rack_id=0,
                cx=cx_f,
                cy=cy_f,
                length_m=float(length_m),
                width_m=float(width_m),
                yaw_rad=float(yaw_rad),
                height_m=float(default_height_m),
                num_posts=0,
                source='solid_block',
            )
        )
    return racks


def fit_clean_racks(
    post_centroids: list[tuple[float, float]],
    occ_grid: np.ndarray | None = None,
    resolution: float = 0.05,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    confirmed_post_keys: set[tuple[int, int]] | None = None,
    max_leg_gap_m: float = 1.45,
    post_width_m: float = 0.04,
    require_camera_confirmation: bool = False,
    calibration: RackCalibration | None = None,
    dominant_yaw_rad: float | None = None,
    key_bin_m: float = 0.15,
    min_posts: int = 4,
    default_height_m: float = 0.85,
    exclude_circles: list[tuple[float, float, float]] | None = None,
) -> list[DetectedRack]:
    """Cluster, split, validate, and measure warehouse racks into DetectedRack objects."""
    cal = calibration if (calibration is not None and calibration.enabled) else None
    min_required = 3 if require_camera_confirmation else max(4, int(min_posts))

    if dominant_yaw_rad is None and occ_grid is not None:
        dominant_yaw_rad = estimate_dominant_wall_yaw(occ_grid, resolution)

    eff_gap = max_leg_gap_m
    if cal is not None:
        eff_gap = min(1.50, max(max_leg_gap_m, max(cal.width_m, cal.length_m * 0.55) + 0.15))

    detected: list[DetectedRack] = []
    n = len(post_centroids)
    if n >= min_required and (not require_camera_confirmation or confirmed_post_keys):
        pts = np.asarray(post_centroids, dtype=np.float64)
        visited = [False] * n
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

            comp_pts = pts[comp_idx]
            sub_clusters = _split_parallel_cluster(
                comp_pts,
                min_required=min_required,
                cal=cal,
                dominant_yaw_rad=dominant_yaw_rad,
                eff_gap=eff_gap,
                post_width_m=post_width_m,
            )

            comp_racks: list[tuple[DetectedRack, np.ndarray]] = []
            for sub in sub_clusters:
                fit = _fit_single_rack(
                    sub,
                    cal=cal,
                    post_width_m=post_width_m,
                    min_required=min_required,
                    dominant_yaw_rad=dominant_yaw_rad,
                    pair_max_dist_m=max(1.05, eff_gap),
                    default_height_m=default_height_m,
                )
                if fit is not None:
                    comp_racks.append((fit[0], sub))
                elif len(sub) >= 2 * min_required:
                    comp_racks.extend(
                        _split_merged_rack_cluster(
                            sub,
                            cal=cal,
                            eff_gap=eff_gap,
                            min_required=min_required,
                            post_width_m=post_width_m,
                            dominant_yaw_rad=dominant_yaw_rad,
                            default_height_m=default_height_m,
                        )
                    )

            if not comp_racks and len(sub_clusters) > 1 and len(comp_pts) >= 2 * min_required:
                comp_racks = _split_merged_rack_cluster(
                    comp_pts,
                    cal=cal,
                    eff_gap=eff_gap,
                    min_required=min_required,
                    post_width_m=post_width_m,
                    dominant_yaw_rad=dominant_yaw_rad,
                    default_height_m=default_height_m,
                )

            for rack, rack_pts in comp_racks:
                if require_camera_confirmation and not _cluster_is_confirmed(
                    rack_pts, confirmed_post_keys, key_bin_m
                ):
                    continue
                detected.append(rack)

    if occ_grid is not None:
        detected.extend(
            _detect_solid_block_racks(
                occ_grid=occ_grid,
                resolution=resolution,
                origin_x=origin_x,
                origin_y=origin_y,
                existing_racks=detected,
                cal=cal,
                dominant_yaw_rad=dominant_yaw_rad,
                confirmed_post_keys=confirmed_post_keys,
                key_bin_m=key_bin_m,
                require_camera_confirmation=require_camera_confirmation,
                default_height_m=default_height_m,
                exclude_circles=exclude_circles,
            )
        )

    detected.sort(key=lambda r: (round(r.cy, 1), round(r.cx, 1), r.cy, r.cx))
    return [
        DetectedRack(
            rack_id=idx,
            cx=r.cx,
            cy=r.cy,
            length_m=r.length_m,
            width_m=r.width_m,
            yaw_rad=r.yaw_rad,
            height_m=r.height_m,
            num_posts=r.num_posts,
            source=r.source,
            name=rack_index_to_name(idx),
        )
        for idx, r in enumerate(detected, start=1)
    ]


def reconstruct_rack_rects(
    post_centroids: list[tuple[float, float]],
    confirmed_post_keys: set[tuple[int, int]] | None = None,
    max_leg_gap_m: float = 0.98,
    pad_m: float = 0.04,
    key_bin_m: float = 0.15,
    require_camera_confirmation: bool = False,
    min_posts: int = 4,
    calibration: RackCalibration | None = None,
    dominant_yaw_rad: float | None = None,
) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Group isolated SLAM rack posts into crisp rotated rectangles ((cx, cy), (w, h), deg)."""
    racks = fit_clean_racks(
        post_centroids=post_centroids,
        confirmed_post_keys=confirmed_post_keys,
        max_leg_gap_m=max_leg_gap_m,
        post_width_m=pad_m,
        require_camera_confirmation=require_camera_confirmation,
        calibration=calibration,
        dominant_yaw_rad=dominant_yaw_rad,
        key_bin_m=key_bin_m,
        min_posts=min_posts,
    )
    return [rack.to_min_area_rect() for rack in racks]


def _rasterize_detected_racks(
    racks: list[DetectedRack],
    resolution: float,
) -> set[tuple[int, int]]:
    """Rasterize DetectedRack footprints onto discrete grid cell indices."""
    cells: set[tuple[int, int]] = set()
    for rack in racks:
        corners = rack.corners_xy()
        gx_min = int(math.floor(float(np.min(corners[:, 0])) / resolution))
        gx_max = int(math.floor(float(np.max(corners[:, 0])) / resolution))
        gy_min = int(math.floor(float(np.min(corners[:, 1])) / resolution))
        gy_max = int(math.floor(float(np.max(corners[:, 1])) / resolution))
        w_cells = gx_max - gx_min + 1
        h_cells = gy_max - gy_min + 1
        if w_cells <= 0 or h_cells <= 0 or w_cells > 200 or h_cells > 200:
            continue

        xs = (np.arange(gx_min, gx_max + 1, dtype=np.float64) + 0.5) * resolution - rack.cx
        ys = (np.arange(gy_min, gy_max + 1, dtype=np.float64) + 0.5) * resolution - rack.cy
        xx, yy = np.meshgrid(xs, ys)
        c = math.cos(rack.yaw_rad)
        s = math.sin(rack.yaw_rad)
        local_s = xx * c + yy * s
        local_t = -xx * s + yy * c
        inside = (
            (np.abs(local_s) <= 0.5 * rack.length_m + 1e-9)
            & (np.abs(local_t) <= 0.5 * rack.width_m + 1e-9)
        )
        iy, ix = np.nonzero(inside)
        for lx, ly in zip(ix, iy):
            cells.add((gx_min + int(lx), gy_min + int(ly)))
    return cells


def reconstruct_rack_rectangles(
    post_centroids: list[tuple[float, float]],
    confirmed_post_keys: set[tuple[int, int]] | None = None,
    max_leg_gap_m: float = 0.98,
    pad_m: float = 0.04,
    resolution: float = 0.05,
    key_bin_m: float = 0.15,
    require_camera_confirmation: bool = False,
    min_posts: int = 4,
    calibration: RackCalibration | None = None,
    dominant_yaw_rad: float | None = None,
) -> set[tuple[int, int]]:
    """Group isolated SLAM rack posts into crisp rotated-rectangle keepout cells."""
    racks = fit_clean_racks(
        post_centroids=post_centroids,
        confirmed_post_keys=confirmed_post_keys,
        max_leg_gap_m=max_leg_gap_m,
        post_width_m=pad_m,
        require_camera_confirmation=require_camera_confirmation,
        calibration=calibration,
        dominant_yaw_rad=dominant_yaw_rad,
        key_bin_m=key_bin_m,
        min_posts=min_posts,
    )
    return _rasterize_detected_racks(racks, resolution)


class SemanticObstacleGrid:
    """Persistent map-frame accumulator for fused semantic obstacles and camera coverage."""

    def __init__(self, resolution: float = 0.05) -> None:
        """Initialize sparse grid accumulator."""
        self.resolution = resolution
        self.hits: dict[tuple[int, int], int] = {}
        self.rack_post_hits: dict[tuple[int, int], int] = {}
        self.detected_racks: list[DetectedRack] = []
        self.reconstructed_rack_rects: list[
            tuple[tuple[float, float], tuple[float, float], float]
        ] = []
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
        dominant_yaw_rad: float | None = None,
        occ_grid: np.ndarray | None = None,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        exclude_circles: list[tuple[float, float, float]] | None = None,
        name_registry: RackNameRegistry | None = None,
    ) -> None:
        """Recompute exact rectangular rack footprints from live SLAM posts."""
        confirmed_keys = (
            {k for k, v in self.rack_post_hits.items() if v >= min_hits}
            if require_camera_confirmation
            else None
        )
        detected = fit_clean_racks(
            post_centroids,
            occ_grid=occ_grid,
            resolution=self.resolution,
            origin_x=origin_x,
            origin_y=origin_y,
            confirmed_post_keys=confirmed_keys,
            require_camera_confirmation=require_camera_confirmation,
            calibration=calibration,
            dominant_yaw_rad=dominant_yaw_rad,
            exclude_circles=exclude_circles,
        )
        if name_registry is not None:
            detected = name_registry.assign_names(detected)
        self.detected_racks = detected
        self.reconstructed_rack_rects = [
            rack.to_min_area_rect() for rack in self.detected_racks
        ]
        self.reconstructed_rack_cells = _rasterize_detected_racks(
            self.detected_racks, self.resolution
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
