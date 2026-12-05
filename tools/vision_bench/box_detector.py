"""Pluggable box detection backends: no-op, classical contours, YOLO ONNX, and SSD."""

from pathlib import Path
import sys
from typing import Callable, Mapping, Protocol

import cv2
import numpy as np

from .models import BoxDetection

# 1-indexed COCO-91 class labels used by TensorFlow ssd_mobilenet_v3_large_coco_2020_01_14.
COCO91_CLASS_NAMES: dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    5: "airplane",
    6: "bus",
    7: "train",
    8: "truck",
    9: "boat",
    10: "traffic light",
    11: "fire hydrant",
    13: "stop sign",
    14: "parking meter",
    15: "bench",
    16: "bird",
    17: "cat",
    18: "dog",
    19: "horse",
    20: "sheep",
    21: "cow",
    22: "elephant",
    23: "bear",
    24: "zebra",
    25: "giraffe",
    27: "backpack",
    28: "umbrella",
    31: "handbag",
    32: "tie",
    33: "suitcase",
    34: "frisbee",
    35: "skis",
    36: "snowboard",
    37: "sports ball",
    38: "kite",
    39: "baseball bat",
    40: "baseball glove",
    41: "skateboard",
    42: "surfboard",
    43: "tennis racket",
    44: "bottle",
    46: "wine glass",
    47: "cup",
    48: "fork",
    49: "knife",
    50: "spoon",
    51: "bowl",
    52: "banana",
    53: "apple",
    54: "sandwich",
    55: "orange",
    56: "broccoli",
    57: "carrot",
    58: "hot dog",
    59: "pizza",
    60: "donut",
    61: "cake",
    62: "chair",
    63: "couch",
    64: "potted plant",
    65: "bed",
    67: "dining table",
    70: "toilet",
    72: "tv",
    73: "laptop",
    74: "mouse",
    75: "remote",
    76: "keyboard",
    77: "cell phone",
    78: "microwave",
    79: "oven",
    80: "toaster",
    81: "sink",
    82: "refrigerator",
    84: "book",
    85: "clock",
    86: "vase",
    87: "scissors",
    88: "teddy bear",
    89: "hair drier",
    90: "toothbrush",
}


class BoxDetector(Protocol):
    """Interface for 2D box and obstacle candidate detectors."""

    def detect(self, bgr: np.ndarray) -> list[BoxDetection]:
        """Return 2D bounding boxes detected in a BGR frame."""
        ...


class NoOpBoxDetector:
    """Disabled box detector used when benchmarking camera + QR throughput alone."""

    def detect(self, bgr: np.ndarray) -> list[BoxDetection]:
        """Return an empty detection list."""
        del bgr
        return []


class ContourBoxDetector:
    """Lightweight grayscale edge + contour filter for rectangular box candidates."""

    def __init__(
        self,
        canny_low: int = 40,
        canny_high: int = 120,
        min_area_ratio: float = 0.005,
        max_area_ratio: float = 0.80,
        min_aspect: float = 0.25,
        max_aspect: float = 4.0,
        min_extent: float = 0.40,
        min_side_px: int = 16,
    ) -> None:
        """Configure edge thresholds and geometric box filters."""
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)
        self.min_extent = float(min_extent)
        self.min_side_px = int(min_side_px)
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def detect(self, bgr: np.ndarray) -> list[BoxDetection]:
        """Detect rectangular box candidates via Canny edges and closed contours."""
        if bgr is None or bgr.size == 0:
            return []

        img_h, img_w = bgr.shape[:2]
        img_area = float(max(1, img_h * img_w))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        closed = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, self._close_kernel, iterations=2
        )
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates: list[tuple[float, BoxDetection]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < self.min_side_px or h < self.min_side_px:
                continue

            bbox_area = float(w * h)
            area_ratio = bbox_area / img_area
            if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
                continue

            aspect = float(w) / float(h)
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue

            contour_area = float(cv2.contourArea(cnt))
            extent = contour_area / bbox_area
            if extent < self.min_extent:
                continue

            conf = float(min(1.0, max(0.0, extent)))
            det = BoxDetection(
                label="box_candidate",
                u_min=int(x),
                v_min=int(y),
                u_max=min(img_w - 1, int(x + w)),
                v_max=min(img_h - 1, int(y + h)),
                confidence=conf,
                backend="contour",
            )
            candidates.append((bbox_area, det))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [det for _, det in candidates]


def _import_yolo_onnx_detector():
    try:
        from grab_perception.yolo_detector import DEFAULT_CLASS_NAMES, YoloOnnxDetector

        return YoloOnnxDetector, DEFAULT_CLASS_NAMES
    except ImportError:
        pass

    here = Path(__file__).resolve()
    for parent in here.parents:
        pkg_root = parent / "ros2_ws" / "src" / "grab_perception"
        if (pkg_root / "grab_perception" / "yolo_detector.py").is_file():
            pkg_root_str = str(pkg_root)
            if pkg_root_str not in sys.path:
                sys.path.insert(0, pkg_root_str)
            from grab_perception.yolo_detector import DEFAULT_CLASS_NAMES, YoloOnnxDetector

            return YoloOnnxDetector, DEFAULT_CLASS_NAMES

    raise RuntimeError(
        "Could not locate ros2_ws/src/grab_perception to import YoloOnnxDetector. "
        "Run from inside GRAB-ROBOT or use --box-backend contour / none."
    )


class YoloOnnxBoxDetector:
    """Adapter around grab_perception.yolo_detector.YoloOnnxDetector."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 416,
        conf_threshold: float = 0.50,
        iou_threshold: float = 0.45,
        max_box_area_ratio: float = 0.85,
        class_names: tuple[str, ...] | None = None,
    ) -> None:
        """Load the OpenCV DNN YOLO ONNX detector without requiring ROS 2."""
        yolo_cls, default_classes = _import_yolo_onnx_detector()
        resolved_classes = tuple(class_names) if class_names else default_classes
        self._detector = yolo_cls(
            model_path=model_path,
            input_size=input_size,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_box_area_ratio=max_box_area_ratio,
            class_names=resolved_classes,
        )

    def detect(self, bgr: np.ndarray) -> list[BoxDetection]:
        """Run YOLO ONNX inference and convert VisualDetections to BoxDetections."""
        if bgr is None or bgr.size == 0:
            return []
        visual_dets = self._detector.detect(bgr)
        return [
            BoxDetection(
                label=det.label,
                u_min=det.u_min,
                v_min=det.v_min,
                u_max=det.u_max,
                v_max=det.v_max,
                confidence=det.confidence,
                backend="yolo_onnx",
            )
            for det in visual_dets
        ]


class SsdBoxDetector:
    """OpenCV DNN SSD MobileNet detector (TensorFlow frozen graph + pbtxt)."""

    def __init__(
        self,
        model_path: str,
        config_path: str,
        input_size: int = 320,
        conf_threshold: float = 0.50,
        nms_threshold: float = 0.45,
        class_names: Mapping[int, str] | tuple[str, ...] | list[str] | None = None,
    ) -> None:
        """Load the OpenCV DNN DetectionModel and configure SSD preprocessing."""
        weights = Path(model_path)
        config = Path(config_path)
        if not weights.is_file():
            raise FileNotFoundError(f"SSD weights file not found: {weights}")
        if not config.is_file():
            raise FileNotFoundError(f"SSD config file not found: {config}")

        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        if class_names is None:
            self._class_names: dict[int, str] = dict(COCO91_CLASS_NAMES)
        elif isinstance(class_names, Mapping):
            self._class_names = {int(k): str(v) for k, v in class_names.items()}
        else:
            self._class_names = {
                idx + 1: str(name) for idx, name in enumerate(class_names)
            }

        self._model = cv2.dnn_DetectionModel(str(weights), str(config))
        self._model.setInputSize(self.input_size, self.input_size)
        self._model.setInputScale(1.0 / 127.5)
        self._model.setInputMean((127.5, 127.5, 127.5))
        self._model.setInputSwapRB(True)

    def detect(self, bgr: np.ndarray) -> list[BoxDetection]:
        """Run SSD inference and return clamped 2D BoxDetections."""
        if bgr is None or bgr.size == 0:
            return []

        class_ids, confidences, boxes = self._model.detect(
            bgr,
            confThreshold=self.conf_threshold,
            nmsThreshold=self.nms_threshold,
        )
        if len(class_ids) == 0:
            return []

        img_h, img_w = bgr.shape[:2]
        detections: list[BoxDetection] = []
        for cls_id, conf, box in zip(
            np.asarray(class_ids).flatten(),
            np.asarray(confidences).flatten(),
            boxes,
        ):
            x, y, w, h = (int(v) for v in box)
            u_min = max(0, min(img_w - 1, x))
            v_min = max(0, min(img_h - 1, y))
            u_max = max(0, min(img_w - 1, x + w))
            v_max = max(0, min(img_h - 1, y + h))
            if u_max <= u_min or v_max <= v_min:
                continue

            cid = int(cls_id)
            label = self._class_names.get(cid, f"class_{cid}")
            detections.append(
                BoxDetection(
                    label=label,
                    u_min=u_min,
                    v_min=v_min,
                    u_max=u_max,
                    v_max=v_max,
                    confidence=float(min(1.0, max(0.0, float(conf)))),
                    backend="ssd",
                )
            )
        return detections


def _build_none(
    *,
    model_path: str | None,
    ssd_config: str | None,
    input_size: int | None,
    conf_threshold: float,
    nms_threshold: float,
    class_names: Mapping[int, str] | tuple[str, ...] | list[str] | None,
) -> BoxDetector:
    del model_path, ssd_config, input_size, conf_threshold, nms_threshold, class_names
    return NoOpBoxDetector()


def _build_contour(
    *,
    model_path: str | None,
    ssd_config: str | None,
    input_size: int | None,
    conf_threshold: float,
    nms_threshold: float,
    class_names: Mapping[int, str] | tuple[str, ...] | list[str] | None,
) -> BoxDetector:
    del model_path, ssd_config, input_size, conf_threshold, nms_threshold, class_names
    return ContourBoxDetector()


def _build_yolo_onnx(
    *,
    model_path: str | None,
    ssd_config: str | None,
    input_size: int | None,
    conf_threshold: float,
    nms_threshold: float,
    class_names: Mapping[int, str] | tuple[str, ...] | list[str] | None,
) -> BoxDetector:
    del ssd_config
    if not model_path:
        raise ValueError("model_path is required when backend='yolo_onnx'")
    seq_classes = (
        tuple(class_names.values())
        if isinstance(class_names, Mapping)
        else (tuple(class_names) if class_names is not None else None)
    )
    return YoloOnnxBoxDetector(
        model_path=model_path,
        input_size=input_size if input_size is not None else 416,
        conf_threshold=conf_threshold,
        iou_threshold=nms_threshold,
        class_names=seq_classes,
    )


def _build_ssd(
    *,
    model_path: str | None,
    ssd_config: str | None,
    input_size: int | None,
    conf_threshold: float,
    nms_threshold: float,
    class_names: Mapping[int, str] | tuple[str, ...] | list[str] | None,
) -> BoxDetector:
    if not model_path:
        raise ValueError("model_path is required when backend='ssd'")
    if not ssd_config:
        raise ValueError("ssd_config is required when backend='ssd'")
    return SsdBoxDetector(
        model_path=model_path,
        config_path=ssd_config,
        input_size=input_size if input_size is not None else 320,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        class_names=class_names,
    )


BOX_DETECTOR_FACTORIES: dict[str, Callable[..., BoxDetector]] = {
    "none": _build_none,
    "contour": _build_contour,
    "yolo_onnx": _build_yolo_onnx,
    "ssd": _build_ssd,
}


def create_box_detector(
    backend: str = "contour",
    *,
    model_path: str | None = None,
    ssd_config: str | None = None,
    input_size: int | None = None,
    conf_threshold: float = 0.50,
    nms_threshold: float = 0.45,
    class_names: Mapping[int, str] | tuple[str, ...] | list[str] | None = None,
) -> BoxDetector:
    """Instantiate a BoxDetector by name from the registered backend table."""
    factory = BOX_DETECTOR_FACTORIES.get(backend)
    if factory is None:
        supported = ", ".join(sorted(BOX_DETECTOR_FACTORIES))
        raise ValueError(f"Unknown box backend '{backend}'. Supported: {supported}")
    return factory(
        model_path=model_path,
        ssd_config=ssd_config,
        input_size=input_size,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        class_names=class_names,
    )
