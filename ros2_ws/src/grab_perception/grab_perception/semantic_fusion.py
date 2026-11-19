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


class SemanticObstacleGrid:
    """Persistent map-frame accumulator for fused semantic obstacles and camera coverage."""

    def __init__(self, resolution: float = 0.05) -> None:
        """Initialize sparse grid accumulator."""
        self.resolution = resolution
        self.hits: dict[tuple[int, int], int] = {}
        self.coverage: set[tuple[int, int]] = set()
        self.lidar_rack_obs = 0
        self.ground_obs = 0

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.resolution)), int(math.floor(y / self.resolution)))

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
        """Return (x, y) world centers for all cells meeting min_hits."""
        res = self.resolution
        return [
            ((gx + 0.5) * res, (gy + 0.5) * res)
            for (gx, gy), count in self.hits.items()
            if count >= min_hits
        ]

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
