"""Pluggable QR detection backends with pose estimation."""

from typing import Protocol

import cv2
import numpy as np

from .models import (
    CameraModel,
    QrDetection,
    estimate_qr_pose,
    parse_qr_payload,
)


class QrScanner(Protocol):
    """Interface for QR code detection and pose estimation backends."""

    def scan(
        self,
        bgr: np.ndarray,
        camera: CameraModel,
        qr_size_m: float = 0.06,
    ) -> list[QrDetection]:
        """Detect QR codes in a BGR frame and estimate metric pose."""
        ...


def _build_qr_detection(
    raw_text: str,
    corners_px: np.ndarray,
    camera: CameraModel,
    qr_size_m: float,
    backend: str,
) -> QrDetection:
    corners = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    center_px = (float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1])))
    payload = parse_qr_payload(raw_text)

    try:
        pixel_width, dist_m, lat_m = estimate_qr_pose(
            corners, camera=camera, qr_size_m=qr_size_m
        )
    except ValueError:
        pixel_width = 0.0
        dist_m = None
        lat_m = None

    return QrDetection(
        payload=payload,
        corners_px=corners,
        center_px=center_px,
        pixel_width=pixel_width,
        estimated_distance_m=dist_m,
        lateral_offset_m=lat_m,
        backend=backend,
    )


class OpenCvQrScanner:
    """Zero-dependency QR scanner using OpenCV's built-in QRCodeDetector."""

    def __init__(self) -> None:
        """Initialize OpenCV QRCodeDetector."""
        self._detector = cv2.QRCodeDetector()

    def scan(
        self,
        bgr: np.ndarray,
        camera: CameraModel,
        qr_size_m: float = 0.06,
    ) -> list[QrDetection]:
        """Run multi-QR detection with single-QR fallback when multi yields no decode."""
        if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 16:
            return []

        detections: list[QrDetection] = []
        ok, decoded_info, points, _ = self._detector.detectAndDecodeMulti(bgr)
        if ok and points is not None:
            for raw_text, quad in zip(decoded_info, points):
                if not raw_text:
                    continue
                detections.append(
                    _build_qr_detection(raw_text, quad, camera, qr_size_m, backend="opencv")
                )

        if detections:
            return detections

        # Multi-QR detector occasionally misses single codes at oblique angles; fall back once.
        raw_text, pts, _ = self._detector.detectAndDecode(bgr)
        if raw_text and pts is not None:
            detections.append(
                _build_qr_detection(raw_text, pts, camera, qr_size_m, backend="opencv")
            )
        return detections


class PyzbarQrScanner:
    """Optional ZBar-based QR scanner (lazy-imported for Pi/ARMv7 deployments)."""

    def __init__(self) -> None:
        """Lazy-import pyzbar.pyzbar or raise a clear setup error."""
        try:
            from pyzbar import pyzbar
        except ImportError as exc:
            raise RuntimeError(
                "pyzbar is not installed. Install libzbar0 + pyzbar "
                "(e.g. 'sudo apt install libzbar0 && pip install pyzbar') "
                "or use --qr-backend opencv."
            ) from exc
        self._pyzbar = pyzbar

    def scan(
        self,
        bgr: np.ndarray,
        camera: CameraModel,
        qr_size_m: float = 0.06,
    ) -> list[QrDetection]:
        """Decode QR codes using ZBar on a grayscale copy of the BGR frame."""
        if bgr is None or bgr.size == 0:
            return []

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        symbols_arg = (
            [self._pyzbar.ZBarSymbol.QRCODE]
            if hasattr(self._pyzbar, "ZBarSymbol")
            else None
        )
        decoded = (
            self._pyzbar.decode(gray, symbols=symbols_arg)
            if symbols_arg is not None
            else self._pyzbar.decode(gray)
        )

        detections: list[QrDetection] = []
        for sym in decoded:
            if getattr(sym, "type", "QRCODE") != "QRCODE":
                continue
            raw_text = sym.data.decode("utf-8", errors="replace")
            if not raw_text:
                continue
            poly = getattr(sym, "polygon", ())
            if len(poly) == 4:
                quad = np.array([(p.x, p.y) for p in poly], dtype=np.float32)
            else:
                rect = sym.rect
                quad = np.array(
                    [
                        (rect.left, rect.top),
                        (rect.left + rect.width, rect.top),
                        (rect.left + rect.width, rect.top + rect.height),
                        (rect.left, rect.top + rect.height),
                    ],
                    dtype=np.float32,
                )
            detections.append(
                _build_qr_detection(raw_text, quad, camera, qr_size_m, backend="pyzbar")
            )
        return detections


QR_SCANNERS: dict[str, type[QrScanner]] = {
    "opencv": OpenCvQrScanner,
    "pyzbar": PyzbarQrScanner,
}


def create_qr_scanner(backend: str = "opencv") -> QrScanner:
    """Create a QR scanner backend from the registered backend table."""
    cls = QR_SCANNERS.get(backend)
    if cls is None:
        supported = ", ".join(sorted(QR_SCANNERS))
        raise ValueError(f"Unknown QR backend '{backend}'. Supported: {supported}")
    return cls()
