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

"""Unit tests for OpenCV DNN YOLO11/YOLOv8 ONNX detector decoding and letterbox."""

from grab_perception.yolo_detector import (
    decode_yolo_output,
    letterbox_image,
    YoloOnnxDetector,
)
import numpy as np
import pytest


def test_letterbox_preserves_aspect_ratio():
    """640x480 image letterboxed into 416x416 must pad vertically by 52 px."""
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    canvas, scale, pad_x, pad_y = letterbox_image(img, target_size=416)
    assert canvas.shape == (416, 416, 3)
    assert abs(scale - (416.0 / 640.0)) < 1e-6
    assert pad_x == 0
    assert pad_y == 52
    assert int(canvas[0, 0, 0]) == 114
    assert int(canvas[208, 208, 0]) == 200


def test_decode_yolo_output_unletterboxes_and_applies_nms():
    """Standard (1, 4+C, N) tensor decodes rack/pallet boxes and suppresses duplicates."""
    scale = 416.0 / 640.0
    pad_x, pad_y = 0, 52

    # Anchor 0: strong rack centered at original (200, 240), size (160, 200).
    # Anchor 1: overlapping duplicate rack with lower confidence (must be suppressed by NMS).
    # Anchor 2: strong pallet centered at original (500, 360), size (100, 60).
    # Anchor 3: weak cone below threshold (must be filtered out).
    preds_n_by_c = np.array([
        [200 * scale + pad_x, 240 * scale + pad_y, 160 * scale, 200 * scale, 0.91, 0.02, 0.01],
        [204 * scale + pad_x, 242 * scale + pad_y, 158 * scale, 198 * scale, 0.72, 0.03, 0.01],
        [500 * scale + pad_x, 360 * scale + pad_y, 100 * scale, 60 * scale, 0.05, 0.84, 0.02],
        [320 * scale + pad_x, 300 * scale + pad_y, 40 * scale, 40 * scale, 0.05, 0.05, 0.20],
    ], dtype=np.float32)

    # Ultralytics ONNX export shape is (1, 4 + num_classes, num_anchors).
    raw = preds_n_by_c.T[np.newaxis, :, :]
    dets = decode_yolo_output(
        raw, img_w=640, img_h=480, scale=scale, pad_x=pad_x, pad_y=pad_y,
        conf_threshold=0.35, iou_threshold=0.45,
    )
    assert len(dets) == 2
    by_label = {d.label: d for d in dets}
    assert set(by_label.keys()) == {'rack', 'pallet'}

    rack = by_label['rack']
    assert abs(rack.u_min - 120) <= 2 and abs(rack.u_max - 280) <= 2
    assert abs(rack.v_min - 140) <= 2 and abs(rack.v_max - 340) <= 2
    assert rack.confidence > 0.90

    pallet = by_label['pallet']
    assert abs(pallet.u_min - 450) <= 2 and abs(pallet.u_max - 550) <= 2
    assert abs(pallet.v_min - 330) <= 2 and abs(pallet.v_max - 390) <= 2


def test_yolo_onnx_detector_missing_model_raises():
    """Requesting a nonexistent ONNX file must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        YoloOnnxDetector('/tmp/does_not_exist_warehouse_yolo11n.onnx')


def test_decode_yolo_output_rejects_full_frame_false_positive():
    """Degenerate boxes covering >85% of the frame (blank-wall FP) must be dropped."""
    scale = 416.0 / 640.0
    pad_x, pad_y = 0, 52
    preds = np.array([
        [320 * scale + pad_x, 240 * scale + pad_y, 636 * scale, 476 * scale, 0.92, 0.01, 0.01],
        [200 * scale + pad_x, 240 * scale + pad_y, 160 * scale, 200 * scale, 0.65, 0.01, 0.01],
    ], dtype=np.float32)
    dets = decode_yolo_output(
        preds.T[np.newaxis, :, :],
        img_w=640, img_h=480, scale=scale, pad_x=pad_x, pad_y=pad_y,
        conf_threshold=0.50, max_box_area_ratio=0.85,
    )
    assert len(dets) == 1
    assert dets[0].label == 'rack'
    assert abs(dets[0].u_min - 120) <= 2
