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

"""Lightweight 2D LiDAR clustering and dynamic obstacle tracking in odom frame."""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass
class ScanCluster:
    """Contiguous 2D LiDAR scan cluster in tracking frame."""

    centroid_xy: tuple[float, float]
    radius_m: float
    point_indices: tuple[int, ...]
    points_xy: np.ndarray
    is_occluded: bool = False


@dataclass
class TrackedObject:
    """Multi-frame tracked 2D cluster with EMA velocity and motion classification."""

    track_id: int
    birth_xy: tuple[float, float]
    x: float
    y: float
    vx: float
    vy: float
    radius_m: float
    hits: int
    misses: int
    last_stamp_sec: float
    point_indices: tuple[int, ...]
    is_dynamic: bool
    stationary_since_sec: float | None = None
    moving_hits: int = 0


def cluster_scan_points(
    points_xy: np.ndarray,
    beam_indices: np.ndarray,
    jump_dist_m: float = 0.16,
    min_points: int = 3,
    min_diameter_m: float = 0.08,
    max_diameter_m: float = 1.25,
    raw_ranges: Sequence[float] | None = None,
    range_jump_scale: float = 0.0,
) -> list[ScanCluster]:
    """Segment ordered 2D scan points by jump distance and filter noise/walls."""
    pts = np.asarray(points_xy, dtype=np.float64)
    beams = np.asarray(beam_indices, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 2:
        return []
    if len(beams) != pts.shape[0]:
        raise ValueError('beam_indices length must match points_xy rows')

    if pts.shape[0] == 1:
        segments: list[tuple[np.ndarray, np.ndarray]] = [(pts, beams)]
    else:
        diffs = np.diff(pts, axis=0)
        jumps = np.hypot(diffs[:, 0], diffs[:, 1])
        if raw_ranges is not None and range_jump_scale > 0.0:
            ranges_arr = np.asarray(raw_ranges, dtype=np.float64)
            r0 = np.where(np.isfinite(ranges_arr[beams[:-1]]), ranges_arr[beams[:-1]], 0.0)
            r1 = np.where(np.isfinite(ranges_arr[beams[1:]]), ranges_arr[beams[1:]], 0.0)
            thresh = np.maximum(jump_dist_m, float(range_jump_scale) * np.maximum(r0, r1))
            split_at = np.nonzero(jumps > thresh)[0] + 1
        else:
            split_at = np.nonzero(jumps > jump_dist_m)[0] + 1
        pts_splits = np.split(pts, split_at)
        beam_splits = np.split(beams, split_at)
        segments = list(zip(pts_splits, beam_splits))

        # Merge wrap-around cluster straddling the 360-degree scan seam.
        if len(segments) > 1:
            seam_dist = float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]))
            seam_thresh = jump_dist_m
            if raw_ranges is not None and range_jump_scale > 0.0:
                rb0 = float(raw_ranges[int(beams[0])])
                rb1 = float(raw_ranges[int(beams[-1])])
                r_seam = max(
                    rb0 if math.isfinite(rb0) else 0.0,
                    rb1 if math.isfinite(rb1) else 0.0,
                )
                seam_thresh = max(jump_dist_m, float(range_jump_scale) * r_seam)
            if seam_dist <= seam_thresh:
                merged_pts = np.vstack([segments[-1][0], segments[0][0]])
                merged_beams = np.concatenate([segments[-1][1], segments[0][1]])
                segments[0] = (merged_pts, merged_beams)
                segments.pop()

    clusters: list[ScanCluster] = []
    for seg_pts, seg_beams in segments:
        if seg_pts.shape[0] < min_points:
            continue
        centroid = np.mean(seg_pts, axis=0)
        dists = np.hypot(seg_pts[:, 0] - centroid[0], seg_pts[:, 1] - centroid[1])
        radius_m = float(np.max(dists))
        diameter_m = 2.0 * radius_m
        if diameter_m < min_diameter_m or diameter_m > max_diameter_m:
            continue
        clusters.append(
            ScanCluster(
                centroid_xy=(float(centroid[0]), float(centroid[1])),
                radius_m=radius_m,
                point_indices=tuple(int(i) for i in seg_beams),
                points_xy=seg_pts,
            )
        )
    return clusters


def flag_occluded_clusters(
    clusters: Sequence[ScanCluster],
    raw_ranges: Sequence[float],
    occlusion_margin_m: float = 0.25,
    neighbor_beams: int = 3,
) -> list[ScanCluster]:
    """Mark background clusters adjacent to a closer foreground occluder beam."""
    out = list(clusters)
    n_beams = len(raw_ranges)
    if n_beams == 0 or neighbor_beams <= 0:
        return out

    margin = float(occlusion_margin_m)
    steps = int(neighbor_beams)
    for cluster in out:
        c_ranges = [
            float(raw_ranges[b])
            for b in cluster.point_indices
            if 0 <= b < n_beams
            and math.isfinite(float(raw_ranges[b]))
            and float(raw_ranges[b]) > 0.0
        ]
        if not c_ranges:
            continue
        r_c = float(np.median(c_ranges))
        idx_set = set(cluster.point_indices)
        occluded = False
        for b in cluster.point_indices:
            for side in (-1, 1):
                if (b + side) % n_beams not in idx_set:
                    for k in range(1, steps + 1):
                        nb = (b + side * k) % n_beams
                        r_nb = float(raw_ranges[nb])
                        if math.isfinite(r_nb) and 0.0 < r_nb < r_c - margin:
                            occluded = True
                            break
                if occluded:
                    break
            if occluded:
                break
        if occluded:
            cluster.is_occluded = True
    return out


def mask_dynamic_beams(
    ranges: Sequence[float] | np.ndarray,
    confirmed_tracks: Sequence[TrackedObject],
    margin_beams: int = 2,
) -> list[float]:
    """Return a copy of LaserScan ranges with confirmed dynamic-object beams set to inf."""
    out = [float(r) for r in ranges]
    n_beams = len(out)
    if n_beams == 0 or not confirmed_tracks:
        return out

    margin = max(0, int(margin_beams))
    for track in confirmed_tracks:
        for beam_idx in track.point_indices:
            lo = max(0, int(beam_idx) - margin)
            hi = min(n_beams - 1, int(beam_idx) + margin)
            for idx in range(lo, hi + 1):
                out[idx] = float('inf')
    return out


def predict_track_poses(
    track: TrackedObject,
    horizons_sec: Sequence[float] = (0.0, 0.35, 0.70, 1.05, 1.40),
    pad_m: float = 0.04,
    uncertainty_growth_mps: float = 0.04,
    max_prediction_dist_m: float = 1.8,
    min_predict_speed_mps: float = 0.08,
) -> list[tuple[float, float, float, float]]:
    """Project a tracked obstacle along its velocity vector with growing uncertainty."""
    speed = math.hypot(track.vx, track.vy)
    pad = float(pad_m)
    if speed < float(min_predict_speed_mps):
        rad0 = max(0.05, float(track.radius_m) + pad)
        return [(0.0, float(track.x), float(track.y), rad0)]

    max_dist = max(0.0, float(max_prediction_dist_m))
    growth = max(0.0, float(uncertainty_growth_mps))
    ux = float(track.vx) / speed if speed > 1e-6 else 0.0
    uy = float(track.vy) / speed if speed > 1e-6 else 0.0

    poses: list[tuple[float, float, float, float]] = []
    for horizon in sorted(float(h) for h in horizons_sec if float(h) >= 0.0):
        dist = min(speed * horizon, max_dist)
        dx = ux * dist
        dy = uy * dist
        rad = max(0.05, float(track.radius_m) + pad + growth * horizon)
        poses.append((horizon, float(track.x + dx), float(track.y + dy), rad))
    return poses


class DynamicObstacleTracker:
    """Nearest-neighbor multi-object tracker classifying moving 2D LiDAR obstacles."""

    mask_dynamic_beams = staticmethod(mask_dynamic_beams)

    def __init__(
        self,
        max_assoc_dist_m: float = 0.45,
        min_hits: int = 3,
        max_misses: int = 4,
        min_displacement_m: float = 0.08,
        min_speed_mps: float = 0.10,
        vel_alpha: float = 0.45,
        stationary_demote_sec: float = 2.5,
        stationary_speed_mps: float = 0.06,
        max_dynamic_radius_m: float = 0.45,
        min_moving_hits: int = 2,
    ) -> None:
        """Initialize tracker association, velocity smoothing, and lifecycle thresholds."""
        self.max_assoc_dist_m = float(max_assoc_dist_m)
        self.min_hits = int(min_hits)
        self.max_misses = int(max_misses)
        self.min_displacement_m = float(min_displacement_m)
        self.min_speed_mps = float(min_speed_mps)
        self.vel_alpha = float(vel_alpha)
        self.stationary_demote_sec = float(stationary_demote_sec)
        self.stationary_speed_mps = float(stationary_speed_mps)
        self.max_dynamic_radius_m = float(max_dynamic_radius_m)
        self.min_moving_hits = int(min_moving_hits)
        self._tracks: dict[int, TrackedObject] = {}
        self._next_id = 1

    def update(self, clusters: list[ScanCluster], stamp_sec: float) -> list[TrackedObject]:
        """Associate scan clusters, update velocities, classify motion, and prune stale tracks."""
        stamp = float(stamp_sec)
        track_ids = list(self._tracks.keys())
        candidates: list[tuple[float, int, int]] = []

        for tid in track_ids:
            tr = self._tracks[tid]
            dt_pred = max(0.0, min(0.5, stamp - tr.last_stamp_sec)) if tr.is_dynamic else 0.0
            pred_x = tr.x + tr.vx * dt_pred
            pred_y = tr.y + tr.vy * dt_pred
            for c_idx, cluster in enumerate(clusters):
                cx, cy = cluster.centroid_xy
                dist = math.hypot(cx - pred_x, cy - pred_y)
                if dist <= self.max_assoc_dist_m:
                    candidates.append((dist, tid, c_idx))

        candidates.sort(key=lambda item: item[0])
        matched_tracks: set[int] = set()
        matched_clusters: set[int] = set()

        for _, tid, c_idx in candidates:
            if tid in matched_tracks or c_idx in matched_clusters:
                continue
            matched_tracks.add(tid)
            matched_clusters.add(c_idx)

            tr = self._tracks[tid]
            cluster = clusters[c_idx]
            cx, cy = cluster.centroid_xy
            dt = stamp - tr.last_stamp_sec
            if dt > 1e-3:
                inst_vx = (cx - tr.x) / dt
                inst_vy = (cy - tr.y) / dt
                alpha = self.vel_alpha
                tr.vx = alpha * inst_vx + (1.0 - alpha) * tr.vx
                tr.vy = alpha * inst_vy + (1.0 - alpha) * tr.vy

            tr.x = cx
            tr.y = cy
            tr.radius_m = cluster.radius_m
            tr.hits += 1
            tr.misses = 0
            tr.last_stamp_sec = stamp
            tr.point_indices = cluster.point_indices

            disp = math.hypot(tr.x - tr.birth_xy[0], tr.y - tr.birth_xy[1])
            speed = math.hypot(tr.vx, tr.vy)
            if cluster.is_occluded:
                tr.moving_hits = 0
            else:
                tr.moving_hits = tr.moving_hits + 1 if speed >= self.min_speed_mps else 0
            if tr.is_dynamic:
                if speed < self.stationary_speed_mps:
                    if tr.stationary_since_sec is None:
                        tr.stationary_since_sec = stamp
                    elif (stamp - tr.stationary_since_sec) >= self.stationary_demote_sec:
                        tr.is_dynamic = False
                        tr.birth_xy = (tr.x, tr.y)
                        tr.stationary_since_sec = None
                        tr.moving_hits = 0
                else:
                    tr.stationary_since_sec = None
            elif (
                not cluster.is_occluded
                and tr.hits >= self.min_hits
                and tr.moving_hits >= self.min_moving_hits
                and disp >= self.min_displacement_m
                and speed >= self.min_speed_mps
                and tr.radius_m <= self.max_dynamic_radius_m
            ):
                tr.is_dynamic = True
                tr.stationary_since_sec = None

        for tid in track_ids:
            if tid in matched_tracks:
                continue
            tr = self._tracks[tid]
            tr.misses += 1
            tr.point_indices = ()
            if tr.misses > self.max_misses:
                del self._tracks[tid]

        for c_idx, cluster in enumerate(clusters):
            if c_idx in matched_clusters:
                continue
            tid = self._next_id
            self._next_id += 1
            cx, cy = cluster.centroid_xy
            self._tracks[tid] = TrackedObject(
                track_id=tid,
                birth_xy=(cx, cy),
                x=cx,
                y=cy,
                vx=0.0,
                vy=0.0,
                radius_m=cluster.radius_m,
                hits=1,
                misses=0,
                last_stamp_sec=stamp,
                point_indices=cluster.point_indices,
                is_dynamic=False,
            )

        return list(self._tracks.values())

    def confirmed_dynamic_tracks(self) -> list[TrackedObject]:
        """Return active tracks confirmed as moving obstacles."""
        return [
            tr
            for tr in self._tracks.values()
            if tr.is_dynamic and tr.misses <= 1
        ]

    def predict_footprint_points(
        self,
        horizons_sec: Sequence[float] = (0.0, 0.35, 0.70, 1.05, 1.40),
        ring_step_m: float = 0.06,
        pad_m: float = 0.04,
        uncertainty_growth_mps: float = 0.04,
        max_prediction_dist_m: float = 1.8,
        min_predict_speed_mps: float = 0.08,
    ) -> list[tuple[float, float]]:
        """Stamp center and perimeter points at future horizons for Nav2 costmaps."""
        pts: list[tuple[float, float]] = []
        step = max(1e-3, float(ring_step_m))
        for tr in self.confirmed_dynamic_tracks():
            poses = predict_track_poses(
                tr,
                horizons_sec=horizons_sec,
                pad_m=pad_m,
                uncertainty_growth_mps=uncertainty_growth_mps,
                max_prediction_dist_m=max_prediction_dist_m,
                min_predict_speed_mps=min_predict_speed_mps,
            )
            for _, px, py, rad in poses:
                n_ring = max(8, int(math.ceil(2.0 * math.pi * rad / step)))
                angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
                cos_a = np.cos(angles)
                sin_a = np.sin(angles)
                pts.append((float(px), float(py)))
                for ca, sa in zip(cos_a, sin_a):
                    pts.append((float(px + rad * float(ca)), float(py + rad * float(sa))))
        return pts
