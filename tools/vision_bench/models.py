"""Domain models and pinhole geometry helpers for standalone vision benchmarking."""

from dataclasses import dataclass
import math
import re

import numpy as np

BOX_QR_PATTERN = re.compile(r"^BOX-([A-Z])(\d{3})$")


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera model used to project QR pixel size into metric pose."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    hfov_deg: float | None = None

    @classmethod
    def from_hfov(
        cls,
        width: int,
        height: int,
        hfov_deg: float = 62.2,
    ) -> "CameraModel":
        """Build isotropic pinhole intrinsics from image size and horizontal FOV."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
        if not (0.0 < hfov_deg < 180.0):
            raise ValueError(f"Horizontal FOV must be in (0, 180) degrees, got {hfov_deg}")

        fx = (float(width) * 0.5) / math.tan(math.radians(float(hfov_deg) * 0.5))
        return cls(
            width=int(width),
            height=int(height),
            fx=fx,
            fy=fx,
            cx=float(width) * 0.5,
            cy=float(height) * 0.5,
            hfov_deg=float(hfov_deg),
        )


@dataclass(frozen=True)
class QrPayload:
    """Parsed warehouse QR payload conforming to BOX-[A-Z][000-999]."""

    raw_text: str
    valid: bool
    rack_id: str | None
    box_number: int | None


@dataclass(frozen=True)
class QrDetection:
    """Decoded QR target with 2D corners and estimated camera-frame pose."""

    payload: QrPayload
    corners_px: np.ndarray
    center_px: tuple[float, float]
    pixel_width: float
    estimated_distance_m: float | None
    lateral_offset_m: float | None
    backend: str


@dataclass(frozen=True)
class BoxDetection:
    """2D bounding box detection from a box detector backend."""

    label: str
    u_min: int
    v_min: int
    u_max: int
    v_max: int
    confidence: float
    backend: str


@dataclass(frozen=True)
class FrameBenchmark:
    """Per-frame latency and detection count measurements."""

    capture_ms: float
    qr_ms: float
    box_ms: float
    total_ms: float
    qr_count: int
    box_count: int


def parse_qr_payload(raw_text: str) -> QrPayload:
    """Parse and validate a raw QR string against BOX-[A-Z]NNN."""
    match = BOX_QR_PATTERN.match(raw_text)
    if not match:
        return QrPayload(raw_text=raw_text, valid=False, rack_id=None, box_number=None)
    return QrPayload(
        raw_text=raw_text,
        valid=True,
        rack_id=match.group(1),
        box_number=int(match.group(2)),
    )


def estimate_qr_pose(
    corners_px: np.ndarray,
    camera: CameraModel,
    qr_size_m: float = 0.06,
) -> tuple[float, float, float]:
    """Estimate (pixel_width, distance_m, lateral_offset_m) from a 4-corner QR quad."""
    if qr_size_m <= 0.0:
        raise ValueError(f"qr_size_m must be positive, got {qr_size_m}")
    if camera.fx <= 0.0:
        raise ValueError(f"camera.fx must be positive, got {camera.fx}")

    pts = np.asarray(corners_px, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected 4 corner points (4, 2), got {pts.shape}")

    side_lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    pixel_width = float(np.mean(side_lengths))
    if pixel_width <= 1e-6:
        raise ValueError(f"Degenerate QR quad with near-zero pixel width: {pixel_width}")

    u_center = float(np.mean(pts[:, 0]))
    distance_m = float((camera.fx * float(qr_size_m)) / pixel_width)
    lateral_offset_m = float(((u_center - camera.cx) * distance_m) / camera.fx)
    return pixel_width, distance_m, lateral_offset_m
