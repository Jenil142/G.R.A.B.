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

"""OpenCV + optional ZBar QR code decoding and pinhole pose estimation for GRAB-ROBOT."""

from dataclasses import dataclass
import math
import re
from typing import Any

import cv2
import numpy as np

BOX_QR_PATTERN = re.compile(r'^BOX-([A-Z])-?(\d{3})$')
GRAB_BOX_QR_PATTERN = re.compile(r'^GRAB-BOX-(\d+)\|([^|]+)\|L\d+\|S\d+$')
SUPPORTED_QR_BACKENDS: tuple[str, ...] = ('auto', 'opencv', 'pyzbar')


@dataclass(frozen=True)
class QrDetection:
    """Decoded QR code with payload validation and camera-frame pose estimate."""

    raw_text: str
    valid: bool
    rack_id: str | None
    box_number: int | None
    distance_m: float | None
    lateral_offset_m: float | None
    corners_px: tuple[tuple[float, float], ...]
    vertical_offset_m: float | None = None

    @property
    def center_px(self) -> tuple[float, float] | None:
        """Return mean pixel center (u, v) from corners_px, if available."""
        if not self.corners_px:
            return None
        pts = np.asarray(self.corners_px, dtype=np.float64).reshape(-1, 2)
        if pts.size == 0:
            return None
        return (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))

    def to_dict(self, stamp_sec: float | None = None) -> dict[str, Any]:
        """Serialize detection fields for JSON publishing on /grab/qr_detection."""
        center = self.center_px
        payload: dict[str, Any] = {
            'raw_text': self.raw_text,
            'valid': self.valid,
            'rack_id': self.rack_id,
            'box_number': self.box_number,
            'distance_m': self.distance_m,
            'lateral_offset_m': self.lateral_offset_m,
            'vertical_offset_m': self.vertical_offset_m,
            'center_px': ([center[0], center[1]] if center is not None else None),
        }
        if stamp_sec is not None:
            payload['stamp_sec'] = float(stamp_sec)
        return payload


def parse_qr_payload(raw_text: str) -> tuple[bool, str | None, int | None]:
    """Validate warehouse QR payload against BOX-[A-Z][000-999], BOX-[A-Z]-[000-999], or GRAB-BOX-<N>|<rack>|L<n>|S<n>."""
    if not isinstance(raw_text, str):
        return False, None, None
    match = BOX_QR_PATTERN.match(raw_text)
    if match:
        return True, match.group(1), int(match.group(2))
    grab_match = GRAB_BOX_QR_PATTERN.match(raw_text)
    if grab_match:
        return True, grab_match.group(2), int(grab_match.group(1))
    return False, None, None


def estimate_qr_pose_3d(
    corners: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float = 62.2,
    qr_size_m: float = 0.06,
    fx: float | None = None,
    cx: float | None = None,
    fy: float | None = None,
    cy: float | None = None,
) -> tuple[float, float, float]:
    """Estimate (distance_m, lateral_offset_m, vertical_offset_m) in camera_optical_frame."""
    if width <= 0 or height <= 0:
        raise ValueError(f'Image dimensions must be positive, got {width}x{height}')
    if not (0.0 < hfov_deg < 180.0):
        raise ValueError(f'Horizontal FOV must be in (0, 180) degrees, got {hfov_deg}')
    if qr_size_m <= 0.0:
        raise ValueError(f'qr_size_m must be positive, got {qr_size_m}')

    fx_val = (
        float(fx)
        if (fx is not None and fx > 0.0)
        else (float(width) * 0.5) / math.tan(math.radians(float(hfov_deg) * 0.5))
    )
    fy_val = float(fy) if (fy is not None and fy > 0.0) else fx_val
    cx_val = (
        float(cx)
        if (cx is not None and cx >= 0.0)
        else float(width) * 0.5
    )
    cy_val = (
        float(cy)
        if (cy is not None and cy >= 0.0)
        else float(height) * 0.5
    )

    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError(f'Expected 4 corner points (4, 2), got {pts.shape}')

    side_lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    pixel_width = float(np.mean(side_lengths))
    if pixel_width <= 1e-6:
        raise ValueError(f'Degenerate QR quad with near-zero pixel width: {pixel_width}')

    u_center = float(np.mean(pts[:, 0]))
    v_center = float(np.mean(pts[:, 1]))
    distance_m = float((fx_val * float(qr_size_m)) / pixel_width)
    lateral_offset_m = float(((u_center - cx_val) * distance_m) / fx_val)
    vertical_offset_m = float(((v_center - cy_val) * distance_m) / fy_val)
    return distance_m, lateral_offset_m, vertical_offset_m


def estimate_qr_pose(
    corners: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float = 62.2,
    qr_size_m: float = 0.06,
    fx: float | None = None,
    cx: float | None = None,
) -> tuple[float, float]:
    """Estimate (distance_m, lateral_offset_m) from a 4-corner QR quad."""
    distance_m, lateral_offset_m, _ = estimate_qr_pose_3d(
        corners,
        width=width,
        height=height,
        hfov_deg=hfov_deg,
        qr_size_m=qr_size_m,
        fx=fx,
        cx=cx,
    )
    return distance_m, lateral_offset_m


def normalize_rack_id(rack_id: str | None) -> str | None:
    """Normalize rack identifiers such as 'rack_a' or 'a' to uppercase 'A'."""
    if not isinstance(rack_id, str):
        return None
    cleaned = rack_id.strip().upper()
    if not cleaned:
        return None
    if cleaned.startswith('RACK_') or cleaned.startswith('RACK-'):
        cleaned = cleaned[5:]
    return cleaned or None


def _load_pyzbar() -> Any | None:
    try:
        from pyzbar import pyzbar
        return pyzbar
    except (ImportError, OSError):
        return None


def is_pyzbar_available() -> bool:
    """Return True when optional pyzbar + libzbar0 runtime dependencies are importable."""
    return _load_pyzbar() is not None


def _normalize_quad(quad: Any) -> np.ndarray | None:
    if quad is None:
        return None
    pts = np.asarray(quad, dtype=np.float64)
    if pts.size != 8:
        return None
    pts = pts.reshape(4, 2)
    if not np.all(np.isfinite(pts)):
        return None
    return pts


def _quad_side_px(corners_px: tuple[tuple[float, float], ...]) -> float:
    if len(corners_px) != 4:
        return 0.0
    pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    side_lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    return float(np.mean(side_lengths))


def _build_detection(
    raw_text: str,
    quad: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    qr_size_m: float,
    fx: float | None,
    cx: float | None,
    fy: float | None = None,
    cy: float | None = None,
) -> QrDetection | None:
    pts = _normalize_quad(quad)
    if pts is None:
        return None
    valid, rack_id, box_number = parse_qr_payload(raw_text)
    try:
        distance_m, lateral_offset_m, vertical_offset_m = estimate_qr_pose_3d(
            pts,
            width=width,
            height=height,
            hfov_deg=hfov_deg,
            qr_size_m=qr_size_m,
            fx=fx,
            cx=cx,
            fy=fy,
            cy=cy,
        )
    except ValueError:
        distance_m = None
        lateral_offset_m = None
        vertical_offset_m = None

    corners_tuple = tuple((float(p[0]), float(p[1])) for p in pts)
    return QrDetection(
        raw_text=raw_text,
        valid=valid,
        rack_id=rack_id,
        box_number=box_number,
        distance_m=distance_m,
        lateral_offset_m=lateral_offset_m,
        corners_px=corners_tuple,
        vertical_offset_m=vertical_offset_m,
    )


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to uint8 grayscale, or return a 2D image as-is."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def preprocess_qr_adaptive(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generate (clahe_gray, adaptive_thresh) fallback images for glare/shadow recovery."""
    gray = _to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    # Size Gaussian window (~15% of short edge, odd >= 15) so QR finder patterns stay solid.
    block_size = max(15, int(min(gray.shape[:2]) * 0.15) | 1)
    adaptive = cv2.adaptiveThreshold(
        clahe,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        5,
    )
    return clahe, adaptive


def _decode_opencv_single(
    image: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    qr_size_m: float,
    fx: float | None,
    cx: float | None,
    qr_det: cv2.QRCodeDetector,
    fy: float | None = None,
    cy: float | None = None,
) -> list[QrDetection]:
    detections: list[QrDetection] = []

    try:
        ok, decoded_info, points, _ = qr_det.detectAndDecodeMulti(image)
    except cv2.error:
        ok, decoded_info, points = False, (), None

    if ok and points is not None and decoded_info is not None:
        pts_arr = np.asarray(points, dtype=np.float64)
        if pts_arr.ndim == 2 and pts_arr.shape == (4, 2):
            quads: list[Any] = [pts_arr]
        elif pts_arr.ndim >= 3:
            quads = list(pts_arr)
        else:
            quads = []
        for raw_text, quad in zip(decoded_info, quads):
            if not isinstance(raw_text, str) or not raw_text:
                continue
            det = _build_detection(
                raw_text, quad, width, height, hfov_deg, qr_size_m, fx, cx, fy, cy
            )
            if det is not None:
                detections.append(det)

    if detections:
        return detections

    try:
        raw_text, pts, _ = qr_det.detectAndDecode(image)
    except cv2.error:
        raw_text, pts = '', None

    if isinstance(raw_text, str) and raw_text and pts is not None:
        det = _build_detection(
            raw_text, pts, width, height, hfov_deg, qr_size_m, fx, cx, fy, cy
        )
        if det is not None:
            detections.append(det)
    return detections


def _decode_opencv(
    bgr_image: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    qr_size_m: float,
    fx: float | None,
    cx: float | None,
    detector: cv2.QRCodeDetector | None,
    fy: float | None = None,
    cy: float | None = None,
) -> list[QrDetection]:
    qr_det = detector if detector is not None else cv2.QRCodeDetector()
    gray = _to_grayscale(bgr_image)

    detections = _decode_opencv_single(
        gray, width, height, hfov_deg, qr_size_m, fx, cx, qr_det, fy, cy
    )
    if detections:
        return detections

    clahe, adaptive = preprocess_qr_adaptive(gray)
    detections = _decode_opencv_single(
        clahe, width, height, hfov_deg, qr_size_m, fx, cx, qr_det, fy, cy
    )
    if detections:
        return detections

    return _decode_opencv_single(
        adaptive, width, height, hfov_deg, qr_size_m, fx, cx, qr_det, fy, cy
    )


def _decode_pyzbar(
    bgr_image: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    qr_size_m: float,
    fx: float | None,
    cx: float | None,
    fy: float | None = None,
    cy: float | None = None,
) -> list[QrDetection]:
    pyzbar = _load_pyzbar()
    if pyzbar is None:
        return []

    gray = _to_grayscale(bgr_image)
    symbols_arg = (
        [pyzbar.ZBarSymbol.QRCODE]
        if hasattr(pyzbar, 'ZBarSymbol')
        else None
    )
    decoded = (
        pyzbar.decode(gray, symbols=symbols_arg)
        if symbols_arg is not None
        else pyzbar.decode(gray)
    )
    if not decoded:
        clahe, adaptive = preprocess_qr_adaptive(gray)
        decoded = (
            pyzbar.decode(clahe, symbols=symbols_arg)
            if symbols_arg is not None
            else pyzbar.decode(clahe)
        )
        if not decoded:
            decoded = (
                pyzbar.decode(adaptive, symbols=symbols_arg)
                if symbols_arg is not None
                else pyzbar.decode(adaptive)
            )

    detections: list[QrDetection] = []
    for sym in decoded:
        if getattr(sym, 'type', 'QRCODE') != 'QRCODE':
            continue
        raw_data = getattr(sym, 'data', b'')
        if isinstance(raw_data, bytes):
            raw_text = raw_data.decode('utf-8', errors='replace')
        elif isinstance(raw_data, str):
            raw_text = raw_data
        else:
            continue
        if not raw_text:
            continue

        poly = getattr(sym, 'polygon', ()) or ()
        if len(poly) == 4:
            quad = np.array([(p.x, p.y) for p in poly], dtype=np.float64)
        else:
            rect = getattr(sym, 'rect', None)
            if rect is None:
                continue
            quad = np.array(
                [
                    (rect.left, rect.top),
                    (rect.left + rect.width, rect.top),
                    (rect.left + rect.width, rect.top + rect.height),
                    (rect.left, rect.top + rect.height),
                ],
                dtype=np.float64,
            )

        det = _build_detection(
            raw_text, quad, width, height, hfov_deg, qr_size_m, fx, cx, fy, cy
        )
        if det is not None:
            detections.append(det)
    return detections


def _is_duplicate_detection(cand: QrDetection, existing: QrDetection) -> bool:
    if cand.raw_text != existing.raw_text:
        return False
    c1 = cand.center_px
    c2 = existing.center_px
    if c1 is None or c2 is None:
        return c1 is None and c2 is None
    side = max(_quad_side_px(cand.corners_px), _quad_side_px(existing.corners_px))
    dedup_radius_px = max(24.0, 0.4 * side)
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1]) <= dedup_radius_px


def _merge_detections(
    primary_list: list[QrDetection],
    secondary_list: list[QrDetection],
) -> list[QrDetection]:
    merged: list[QrDetection] = []
    for cand in (*primary_list, *secondary_list):
        dup_idx = next(
            (i for i, existing in enumerate(merged) if _is_duplicate_detection(cand, existing)),
            None,
        )
        if dup_idx is None:
            merged.append(cand)
        elif merged[dup_idx].distance_m is None and cand.distance_m is not None:
            merged[dup_idx] = cand
    return merged


def decode_qr_frame(
    bgr_image: np.ndarray,
    hfov_deg: float = 62.2,
    qr_size_m: float = 0.06,
    fx: float | None = None,
    cx: float | None = None,
    detector: cv2.QRCodeDetector | None = None,
    backend: str = 'auto',
    fy: float | None = None,
    cy: float | None = None,
) -> list[QrDetection]:
    """Decode QR codes in a BGR image and estimate camera-frame metric pose."""
    backend_norm = backend.strip().lower() if isinstance(backend, str) else ''
    if backend_norm not in SUPPORTED_QR_BACKENDS:
        raise ValueError(
            f'Unsupported QR backend {backend!r}; expected one of {SUPPORTED_QR_BACKENDS}'
        )

    if bgr_image is None or bgr_image.size == 0 or min(bgr_image.shape[:2]) < 16:
        return []

    height, width = bgr_image.shape[:2]
    if backend_norm == 'opencv':
        return _decode_opencv(
            bgr_image, width, height, hfov_deg, qr_size_m, fx, cx, detector, fy, cy
        )
    if backend_norm == 'pyzbar':
        return _decode_pyzbar(
            bgr_image, width, height, hfov_deg, qr_size_m, fx, cx, fy, cy
        )

    pyzbar_dets = _decode_pyzbar(
        bgr_image, width, height, hfov_deg, qr_size_m, fx, cx, fy, cy
    )
    opencv_dets = _decode_opencv(
        bgr_image, width, height, hfov_deg, qr_size_m, fx, cx, detector, fy, cy
    )
    if not pyzbar_dets:
        return opencv_dets
    if not opencv_dets:
        return pyzbar_dets
    return _merge_detections(pyzbar_dets, opencv_dets)


def _detection_sort_key(det: QrDetection) -> tuple[bool, float]:
    return (
        not det.valid,
        det.distance_m if det.distance_m is not None else float('inf'),
    )


def select_primary_detection(detections: list[QrDetection]) -> QrDetection | None:
    """Select the highest-priority QR detection (valid payload first, then nearest)."""
    if not detections:
        return None
    return min(detections, key=_detection_sort_key)


def select_target_detection(
    detections: list[QrDetection],
    target_qr: str | None = None,
    target_rack_id: str | None = None,
) -> QrDetection | None:
    """Select matching detection by target QR text, target rack ID, or primary priority."""
    if not detections:
        return None

    norm_qr = target_qr.strip().upper() if isinstance(target_qr, str) else ''
    if norm_qr:
        matches = [
            d
            for d in detections
            if isinstance(d.raw_text, str) and d.raw_text.strip().upper() == norm_qr
        ]
        return min(matches, key=_detection_sort_key) if matches else None

    norm_rack = normalize_rack_id(target_rack_id)
    if norm_rack:
        matches = [
            d
            for d in detections
            if d.valid
            and isinstance(d.rack_id, str)
            and d.rack_id.strip().upper() == norm_rack
        ]
        return min(matches, key=_detection_sort_key) if matches else None

    return select_primary_detection(detections)


def draw_qr_overlay(
    bgr_image: np.ndarray,
    detections: list[QrDetection],
    target_qr: str | None = None,
) -> np.ndarray:
    """Draw QR quad outlines and decoded telemetry onto a copy of bgr_image."""
    vis = bgr_image.copy()
    norm_target = (
        target_qr.strip().upper()
        if isinstance(target_qr, str) and target_qr.strip()
        else None
    )
    for det in detections:
        is_target = (
            norm_target is not None
            and isinstance(det.raw_text, str)
            and det.raw_text.strip().upper() == norm_target
        )
        if norm_target is not None:
            color = (0, 255, 0) if is_target else (160, 160, 160)
            thickness = 3 if is_target else 1
        else:
            color = (0, 220, 0) if det.valid else (0, 140, 255)
            thickness = 2
        pts = np.round(np.asarray(det.corners_px, dtype=np.float64)).astype(np.int32)
        if pts.shape == (4, 2):
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=thickness)
            x0 = int(np.min(pts[:, 0]))
            y0 = max(20, int(np.min(pts[:, 1])) - 8)
            if is_target:
                cu, cv_y = int(round(det.center_px[0])), int(round(det.center_px[1]))
                cv2.drawMarker(vis, (cu, cv_y), color, cv2.MARKER_CROSS, 16, 2)
        else:
            x0, y0 = 10, 24

        prefix = '[TARGET] ' if is_target else ''
        if det.distance_m is not None and det.lateral_offset_m is not None:
            label = (
                f'{prefix}{det.raw_text} '
                f'({det.distance_m:.2f}m, {det.lateral_offset_m:+.2f}m)'
            )
        else:
            label = f'{prefix}{det.raw_text}'
        cv2.putText(vis, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
    return vis
