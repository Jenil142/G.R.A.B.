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

"""OpenCV DNN YOLO11/YOLOv8 ONNX detector for warehouse racks, pallets, and cones."""

import os

import cv2
from grab_perception.semantic_fusion import VisualDetection
import numpy as np

DEFAULT_CLASS_NAMES: tuple[str, ...] = ('rack', 'pallet', 'cone')


def letterbox_image(
    bgr: np.ndarray, target_size: int = 416, pad_value: int = 114
) -> tuple[np.ndarray, float, int, int]:
    """Resize BGR image preserving aspect ratio and return (canvas, scale, pad_x, pad_y)."""
    h, w = bgr.shape[:2]
    scale = min(float(target_size) / float(w), float(target_size) / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def decode_yolo_output(
    raw_output: np.ndarray,
    img_w: int,
    img_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    class_names: tuple[str, ...] = DEFAULT_CLASS_NAMES,
    conf_threshold: float = 0.50,
    iou_threshold: float = 0.45,
    max_box_area_ratio: float = 0.85,
) -> list[VisualDetection]:
    """Decode Ultralytics YOLOv8/YOLO11 ONNX output tensor into VisualDetections."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return []

    expected_cols = 4 + len(class_names)
    if arr.shape[0] == expected_cols and arr.shape[1] != expected_cols:
        preds = arr.T
    elif arr.shape[1] == expected_cols:
        preds = arr
    else:
        return []

    if preds.shape[0] == 0:
        return []

    scores_mat = preds[:, 4:]
    cls_ids = np.argmax(scores_mat, axis=1)
    confs = scores_mat[np.arange(preds.shape[0]), cls_ids]

    keep = confs >= conf_threshold
    if not np.any(keep):
        return []

    preds = preds[keep]
    cls_ids = cls_ids[keep]
    confs = confs[keep]

    cx = preds[:, 0]
    cy = preds[:, 1]
    bw = preds[:, 2]
    bh = preds[:, 3]

    x1 = (cx - 0.5 * bw - float(pad_x)) / scale
    y1 = (cy - 0.5 * bh - float(pad_y)) / scale
    x2 = (cx + 0.5 * bw - float(pad_x)) / scale
    y2 = (cy + 0.5 * bh - float(pad_y)) / scale

    x1 = np.clip(x1, 0.0, float(img_w - 1))
    y1 = np.clip(y1, 0.0, float(img_h - 1))
    x2 = np.clip(x2, 0.0, float(img_w - 1))
    y2 = np.clip(y2, 0.0, float(img_h - 1))

    boxes_xywh: list[list[int]] = []
    conf_list: list[float] = []
    valid_indices: list[int] = []
    img_area = max(1.0, float(img_w * img_h))
    for idx in range(preds.shape[0]):
        w_box = int(round(float(x2[idx] - x1[idx])))
        h_box = int(round(float(y2[idx] - y1[idx])))
        if w_box < 4 or h_box < 4:
            continue
        if (float(w_box * h_box) / img_area) > max_box_area_ratio:
            continue
        boxes_xywh.append([int(round(float(x1[idx]))), int(round(float(y1[idx]))), w_box, h_box])
        conf_list.append(float(confs[idx]))
        valid_indices.append(idx)

    if not boxes_xywh:
        return []

    nms_idx = cv2.dnn.NMSBoxes(boxes_xywh, conf_list, conf_threshold, iou_threshold)
    if len(nms_idx) == 0:
        return []

    flat_idx = np.asarray(nms_idx).reshape(-1)
    detections: list[VisualDetection] = []
    for i in flat_idx:
        orig_i = valid_indices[int(i)]
        bx, by, bw_i, bh_i = boxes_xywh[int(i)]
        label = class_names[int(cls_ids[orig_i])]
        detections.append(
            VisualDetection(
                label=label,
                u_min=bx,
                v_min=by,
                u_max=min(img_w - 1, bx + bw_i),
                v_max=min(img_h - 1, by + bh_i),
                confidence=float(confs[orig_i]),
            )
        )
    return detections


class YoloOnnxDetector:
    """OpenCV DNN runtime for fine-tuned YOLO11n/YOLOv8n ONNX warehouse models."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 416,
        conf_threshold: float = 0.50,
        iou_threshold: float = 0.45,
        max_box_area_ratio: float = 0.85,
        class_names: tuple[str, ...] = DEFAULT_CLASS_NAMES,
    ) -> None:
        """Load an exported Ultralytics ONNX model into OpenCV DNN (CPU)."""
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f'YOLO ONNX model not found: {model_path}')
        self.model_path = model_path
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_box_area_ratio = float(max_box_area_ratio)
        self.class_names = tuple(class_names)
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, bgr: np.ndarray) -> list[VisualDetection]:
        """Run YOLO ONNX inference on a BGR image and return VisualDetections."""
        img_h, img_w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox_image(bgr, target_size=self.input_size)
        blob = cv2.dnn.blobFromImage(
            canvas, scalefactor=1.0 / 255.0, size=(self.input_size, self.input_size),
            swapRB=True, crop=False,
        )
        self.net.setInput(blob)
        raw = self.net.forward()
        return decode_yolo_output(
            raw,
            img_w=img_w,
            img_h=img_h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            class_names=self.class_names,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            max_box_area_ratio=self.max_box_area_ratio,
        )
