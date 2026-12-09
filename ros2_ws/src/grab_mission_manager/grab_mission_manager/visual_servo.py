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

"""Pure visual-servoing QR micro-alignment helper for mast yaw and lift height."""

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class VisualServoConfig:
    """Pinhole camera and step-clamping parameters for QR visual servoing."""

    img_width: int = 1280
    img_height: int = 720
    hfov_rad: float = 1.0856
    pixel_tol_x: float = 15.0
    pixel_tol_y: float = 15.0
    max_mast_step_rad: float = 0.15
    max_lift_step_m: float = 0.05
    gain: float = 0.8


@dataclass(frozen=True)
class VisualServoResult:
    """Computed mast yaw and lift height micro-alignment deltas."""

    converged: bool
    delta_mast_rad: float
    delta_lift_m: float
    err_px_x: float
    err_px_y: float


def extract_qr_center_px(cand: dict[str, Any]) -> tuple[float, float] | None:
    """Extract finite (cx, cy) pixel coordinates from a /grab/qr_detection dict."""
    if not isinstance(cand, dict):
        return None
    center = cand.get('center_px')
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        try:
            cx, cy = float(center[0]), float(center[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(cx) and math.isfinite(cy):
            return (cx, cy)
    if 'bbox_cx' in cand and 'bbox_cy' in cand:
        try:
            cx, cy = float(cand['bbox_cx']), float(cand['bbox_cy'])
        except (TypeError, ValueError):
            return None
        if math.isfinite(cx) and math.isfinite(cy):
            return (cx, cy)
    return None


def compute_qr_alignment_deltas(
    bbox_cx: float,
    bbox_cy: float,
    dist_m: float,
    cfg: VisualServoConfig | None = None,
) -> VisualServoResult:
    """Compute signed mast yaw and vertical lift deltas to center a QR in the camera.

    Conventions (camera optical frame: +u right, +v down):
    - QR right of center (bbox_cx > img_width / 2): err_px_x > 0 -> delta_mast_rad < 0
      (rotates mast clockwise / right around +Z up).
    - QR above center (bbox_cy < img_height / 2): err_px_y < 0 -> delta_lift_m > 0
      (raises lift carriage upward).
    """
    config = cfg if cfg is not None else VisualServoConfig()
    if config.img_width <= 0 or config.img_height <= 0:
        raise ValueError(
            f'Image dimensions must be positive, got {config.img_width}x{config.img_height}'
        )
    if not (0.0 < config.hfov_rad < math.pi):
        raise ValueError(f'hfov_rad must be in (0, pi), got {config.hfov_rad}')

    cx_f = float(bbox_cx)
    cy_f = float(bbox_cy)
    dist_f = float(dist_m)
    if not (math.isfinite(cx_f) and math.isfinite(cy_f) and math.isfinite(dist_f)):
        return VisualServoResult(
            converged=False,
            delta_mast_rad=0.0,
            delta_lift_m=0.0,
            err_px_x=0.0,
            err_px_y=0.0,
        )

    err_px_x = cx_f - (float(config.img_width) * 0.5)
    err_px_y = cy_f - (float(config.img_height) * 0.5)

    if abs(err_px_x) <= config.pixel_tol_x and abs(err_px_y) <= config.pixel_tol_y:
        return VisualServoResult(
            converged=True,
            delta_mast_rad=0.0,
            delta_lift_m=0.0,
            err_px_x=err_px_x,
            err_px_y=err_px_y,
        )

    dist_safe = max(0.05, dist_f)
    focal_px = (float(config.img_width) * 0.5) / math.tan(float(config.hfov_rad) * 0.5)

    dx_cam = (err_px_x / focal_px) * dist_safe
    dy_cam = (err_px_y / focal_px) * dist_safe

    raw_mast = -float(config.gain) * math.atan2(dx_cam, dist_safe)
    raw_lift = -float(config.gain) * dy_cam

    mast_limit = abs(float(config.max_mast_step_rad))
    lift_limit = abs(float(config.max_lift_step_m))
    delta_mast = max(-mast_limit, min(mast_limit, raw_mast))
    delta_lift = max(-lift_limit, min(lift_limit, raw_lift))

    return VisualServoResult(
        converged=False,
        delta_mast_rad=delta_mast,
        delta_lift_m=delta_lift,
        err_px_x=err_px_x,
        err_px_y=err_px_y,
    )
