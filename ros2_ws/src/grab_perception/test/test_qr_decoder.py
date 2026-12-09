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

"""Unit tests for grab_perception QR payload parsing, pinhole pose math, and decoding."""

import math
import sys
import types

import cv2
from grab_perception.qr_decoder import (
    decode_qr_frame,
    draw_qr_overlay,
    estimate_qr_pose,
    is_pyzbar_available,
    normalize_rack_id,
    parse_qr_payload,
    preprocess_qr_adaptive,
    QrDetection,
    select_primary_detection,
    select_target_detection,
)
import numpy as np
import pytest


def _encode_qr_bgr(text: str, qr_size_px: int) -> np.ndarray:
    encoder = cv2.QRCodeEncoder_create()
    qr_gray = encoder.encode(text)
    qr_resized = cv2.resize(
        qr_gray, (qr_size_px, qr_size_px), interpolation=cv2.INTER_NEAREST
    )
    return cv2.cvtColor(qr_resized, cv2.COLOR_GRAY2BGR)


def _make_qr_frame(
    text: str,
    width: int = 640,
    height: int = 480,
    qr_size_px: int = 180,
    offset_x_px: int = 0,
    offset_y_px: int = 0,
) -> np.ndarray:
    qr_bgr = _encode_qr_bgr(text, qr_size_px)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    x0 = (width - qr_size_px) // 2 + offset_x_px
    y0 = (height - qr_size_px) // 2 + offset_y_px
    canvas[y0:y0 + qr_size_px, x0:x0 + qr_size_px] = qr_bgr
    return canvas


def _make_multi_qr_frame(
    items: list[tuple[str, int, int, int]],
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    for text, x0, y0, qr_size_px in items:
        canvas[y0:y0 + qr_size_px, x0:x0 + qr_size_px] = _encode_qr_bgr(
            text, qr_size_px
        )
    return canvas


def test_parse_qr_payload_valid_and_invalid() -> None:
    """Verify strict BOX-[A-Z][000-999] regex parsing."""
    assert parse_qr_payload('BOX-A001') == (True, 'A', 1)
    assert parse_qr_payload('BOX-Z999') == (True, 'Z', 999)
    assert parse_qr_payload('BOX-B000') == (True, 'B', 0)
    assert parse_qr_payload('BOX-C-005') == (True, 'C', 5)
    assert parse_qr_payload('BOX-C--05') == (False, None, None)

    for bad in ('', 'box-a001', 'BOX-A01', 'BOX-A1000', 'BOX-1001', 'BOX-A001 ', 'OTHER'):
        assert parse_qr_payload(bad) == (False, None, None)


def test_estimate_qr_pose_pinhole_geometry() -> None:
    """Verify pinhole Z distance and X lateral offset recovery from 4 corners."""
    width, height = 640, 480
    hfov_deg = 62.2
    qr_size_m = 0.06
    fx = (width * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    cx = width * 0.5

    target_z = 0.60
    target_x = 0.12
    px_width = (fx * qr_size_m) / target_z
    u_center = cx + (fx * target_x) / target_z
    half = px_width * 0.5

    corners = np.array(
        [
            [u_center - half, 240.0 - half],
            [u_center + half, 240.0 - half],
            [u_center + half, 240.0 + half],
            [u_center - half, 240.0 + half],
        ],
        dtype=np.float64,
    )
    dist_m, lat_m = estimate_qr_pose(
        corners, width=width, height=height, hfov_deg=hfov_deg, qr_size_m=qr_size_m
    )
    assert dist_m == pytest.approx(target_z, rel=1e-4)
    assert lat_m == pytest.approx(target_x, rel=1e-4)

    with pytest.raises(ValueError):
        estimate_qr_pose(np.zeros((4, 2), dtype=np.float64), width=width, height=height)
    with pytest.raises(ValueError):
        estimate_qr_pose(corners, width=0, height=height)


def test_decode_qr_frame_synthetic_images() -> None:
    """Verify OpenCV decoding on synthetic valid/invalid QR images and blank frames."""
    frame = _make_qr_frame('BOX-A007', offset_x_px=70)
    raw_copy = frame.copy()
    dets = decode_qr_frame(frame, hfov_deg=62.2, qr_size_m=0.06)
    assert len(dets) == 1
    det = dets[0]
    assert det.raw_text == 'BOX-A007'
    assert det.valid is True
    assert det.rack_id == 'A'
    assert det.box_number == 7
    assert det.distance_m is not None and det.distance_m > 0.0
    assert det.lateral_offset_m is not None and det.lateral_offset_m > 0.0
    payload = det.to_dict(stamp_sec=12.5)
    assert payload['stamp_sec'] == pytest.approx(12.5)
    assert payload['valid'] is True

    vis = draw_qr_overlay(frame, dets)
    assert np.array_equal(frame, raw_copy)
    assert not np.array_equal(vis, frame)

    invalid_frame = _make_qr_frame('UNEXPECTED-TAG')
    invalid_dets = decode_qr_frame(invalid_frame)
    assert len(invalid_dets) == 1
    assert invalid_dets[0].valid is False
    assert invalid_dets[0].raw_text == 'UNEXPECTED-TAG'

    assert decode_qr_frame(np.full((240, 320, 3), 255, dtype=np.uint8)) == []
    assert decode_qr_frame(np.zeros((8, 8, 3), dtype=np.uint8)) == []


def test_select_primary_detection_prefers_valid_nearest() -> None:
    """Verify valid QR codes take precedence over invalid ones, then nearest distance."""
    invalid_near = QrDetection('BAD', False, None, None, 0.2, 0.0, ())
    valid_far = QrDetection('BOX-B002', True, 'B', 2, 0.9, 0.0, ())
    valid_near = QrDetection('BOX-A001', True, 'A', 1, 0.5, 0.0, ())

    assert select_primary_detection([]) is None
    assert select_primary_detection([invalid_near, valid_far, valid_near]) == valid_near


@pytest.mark.parametrize('backend', ['opencv', 'auto'])
def test_decode_multi_qr_side_by_side(backend: str) -> None:
    """Verify simultaneous multi-QR decoding and left/right lateral offset signs."""
    frame = _make_multi_qr_frame([
        ('BOX-A001', 60, 150, 180),
        ('BOX-A002', 400, 150, 180),
    ])
    dets = decode_qr_frame(frame, hfov_deg=62.2, qr_size_m=0.06, backend=backend)
    assert len(dets) == 2

    by_text = {d.raw_text: d for d in dets}
    assert set(by_text) == {'BOX-A001', 'BOX-A002'}

    left = by_text['BOX-A001']
    right = by_text['BOX-A002']
    assert left.valid is True and left.rack_id == 'A' and left.box_number == 1
    assert right.valid is True and right.rack_id == 'A' and right.box_number == 2
    assert left.distance_m is not None and left.distance_m > 0.0
    assert right.distance_m is not None and right.distance_m > 0.0
    assert left.lateral_offset_m is not None and left.lateral_offset_m < -0.05
    assert right.lateral_offset_m is not None and right.lateral_offset_m > 0.05
    assert left.center_px is not None and left.center_px[0] < 320.0
    assert right.center_px is not None and right.center_px[0] > 320.0
    assert left.to_dict()['center_px'] is not None


def test_select_target_detection_exact_rack_and_fallback() -> None:
    """Verify target_qr override, rack_id normalization, missing target, and fallback."""
    invalid_near = QrDetection('BAD', False, None, None, 0.25, 0.0, ())
    box_a_near = QrDetection('BOX-A001', True, 'A', 1, 0.45, -0.12, ())
    box_a_far = QrDetection('BOX-A002', True, 'A', 2, 0.85, 0.16, ())
    box_a_dup = QrDetection('BOX-A002', True, 'A', 2, 0.65, 0.14, ())
    box_b = QrDetection('BOX-B003', True, 'B', 3, 0.95, 0.05, ())
    detections = [invalid_near, box_a_near, box_a_far, box_a_dup, box_b]

    assert select_target_detection([], target_qr='BOX-A002') is None
    assert select_target_detection(detections, target_qr='BOX-A002') == box_a_dup
    assert select_target_detection(detections, target_qr='  box-a002 ') == box_a_dup
    assert select_target_detection(detections, target_qr='BOX-A999') is None

    assert normalize_rack_id('rack_b') == 'B'
    assert normalize_rack_id(' c ') == 'C'
    assert normalize_rack_id('') is None

    assert select_target_detection(detections, target_rack_id='rack_b') == box_b
    assert select_target_detection(detections, target_rack_id='B') == box_b
    assert select_target_detection(detections, target_rack_id='rack_c') is None
    assert select_target_detection(detections, target_qr='  ') == box_a_near
    assert select_target_detection(detections) == box_a_near


def test_pyzbar_backend_optional_and_auto_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify missing pyzbar fails gracefully and mocked pyzbar merges/dedups in auto."""
    frame = _make_qr_frame('BOX-A001', offset_x_px=-120)

    monkeypatch.setitem(sys.modules, 'pyzbar', None)
    assert is_pyzbar_available() is False
    assert decode_qr_frame(frame, backend='pyzbar') == []

    with pytest.raises(ValueError):
        decode_qr_frame(frame, backend='invalid_backend')

    Point = types.SimpleNamespace
    Rect = types.SimpleNamespace

    def _fake_decode(_gray, symbols=None):
        del symbols
        # Overlapping BOX-A001 (slightly shifted center) + extra BOX-A003 only ZBar finds.
        return [
            types.SimpleNamespace(
                type='QRCODE',
                data=b'BOX-A001',
                polygon=[
                    Point(x=126, y=166),
                    Point(x=274, y=166),
                    Point(x=274, y=314),
                    Point(x=126, y=314),
                ],
                rect=Rect(left=126, top=166, width=148, height=148),
            ),
            types.SimpleNamespace(
                type='QRCODE',
                data=b'BOX-A003',
                polygon=[],
                rect=Rect(left=400, top=150, width=160, height=160),
            ),
        ]

    fake_pyzbar_mod = types.ModuleType('pyzbar.pyzbar')
    fake_pyzbar_mod.ZBarSymbol = types.SimpleNamespace(QRCODE='QRCODE')
    fake_pyzbar_mod.decode = _fake_decode
    fake_pkg = types.ModuleType('pyzbar')
    fake_pkg.pyzbar = fake_pyzbar_mod
    monkeypatch.setitem(sys.modules, 'pyzbar', fake_pkg)
    monkeypatch.setitem(sys.modules, 'pyzbar.pyzbar', fake_pyzbar_mod)

    assert is_pyzbar_available() is True
    pyzbar_only = decode_qr_frame(frame, backend='pyzbar')
    assert {d.raw_text for d in pyzbar_only} == {'BOX-A001', 'BOX-A003'}

    merged = decode_qr_frame(frame, backend='auto')
    assert len(merged) == 2
    assert {d.raw_text for d in merged} == {'BOX-A001', 'BOX-A003'}


def test_decode_qr_frame_survives_opencv_error():
    """Verify degenerate OpenCV QR contours raising cv2.error do not crash decoding."""
    class _BrokenDetector:

        def detectAndDecodeMulti(self, _img):
            raise cv2.error('zero contourArea')

        def detectAndDecode(self, _img):
            raise cv2.error('zero contourArea')

    blank = np.full((120, 120, 3), 255, dtype=np.uint8)
    assert decode_qr_frame(blank, backend='opencv', detector=_BrokenDetector()) == []


def test_adaptive_qr_preprocessing_low_contrast_and_shadow() -> None:
    """Verify CLAHE + adaptive Gaussian threshold fallback decodes shadowed low-contrast QRs."""
    clean = _make_qr_frame('BOX-B042', width=640, height=480, qr_size_px=200)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Compress contrast and overlay a steep diagonal shelf shadow / glare gradient.
    yy, xx = np.mgrid[0:480, 0:640].astype(np.float32)
    shadow = 22.0 + 180.0 * (0.65 * (xx / 640.0) + 0.35 * (yy / 480.0))
    degraded_gray = np.clip(shadow + (gray - 127.5) * 0.12, 0.0, 255.0).astype(np.uint8)
    degraded_bgr = cv2.cvtColor(degraded_gray, cv2.COLOR_GRAY2BGR)

    clahe, adaptive = preprocess_qr_adaptive(degraded_bgr)
    assert clahe.shape == degraded_gray.shape and clahe.dtype == np.uint8
    assert adaptive.shape == degraded_gray.shape and adaptive.dtype == np.uint8
    assert set(np.unique(adaptive)).issubset({0, 255})

    # Both preprocessed fallback passes should independently decode the shadowed QR.
    assert decode_qr_frame(clahe, backend='opencv')[0].raw_text == 'BOX-B042'
    assert decode_qr_frame(adaptive, backend='opencv')[0].raw_text == 'BOX-B042'

    # Also verify fallback passes execute when primary pass returns empty.
    real_det = cv2.QRCodeDetector()
    calls = {'n': 0}

    class _FallbackOnlyDetector:

        def detectAndDecodeMulti(self, img):
            calls['n'] += 1
            if calls['n'] <= 2:
                return False, (), None, None
            return real_det.detectAndDecodeMulti(img)

        def detectAndDecode(self, img):
            if calls['n'] <= 2:
                return '', None, None
            return real_det.detectAndDecode(img)

    dets = decode_qr_frame(
        degraded_bgr, backend='opencv', detector=_FallbackOnlyDetector()
    )
    assert calls['n'] >= 3
    assert len(dets) == 1
    assert dets[0].raw_text == 'BOX-B042'
    assert dets[0].valid is True
    assert dets[0].rack_id == 'B'
    assert dets[0].box_number == 42
