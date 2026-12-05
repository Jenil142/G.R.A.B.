"""Standalone vision benchmark and dataset capture harness for GRAB-ROBOT."""

from .box_detector import (
    COCO91_CLASS_NAMES,
    BoxDetector,
    ContourBoxDetector,
    NoOpBoxDetector,
    SsdBoxDetector,
    YoloOnnxBoxDetector,
    create_box_detector,
)
from .camera import (
    CameraSource,
    PiCamera2Source,
    ReplaySource,
    WebcamSource,
    create_camera_source,
)
from .models import (
    BOX_QR_PATTERN,
    BoxDetection,
    CameraModel,
    FrameBenchmark,
    QrDetection,
    QrPayload,
    estimate_qr_pose,
    parse_qr_payload,
)
from .qr_scanner import (
    OpenCvQrScanner,
    PyzbarQrScanner,
    QrScanner,
    create_qr_scanner,
)

__all__ = [
    "BOX_QR_PATTERN",
    "BoxDetection",
    "BoxDetector",
    "COCO91_CLASS_NAMES",
    "CameraModel",
    "CameraSource",
    "ContourBoxDetector",
    "FrameBenchmark",
    "NoOpBoxDetector",
    "OpenCvQrScanner",
    "PiCamera2Source",
    "PyzbarQrScanner",
    "QrDetection",
    "QrPayload",
    "QrScanner",
    "ReplaySource",
    "SsdBoxDetector",
    "WebcamSource",
    "YoloOnnxBoxDetector",
    "create_box_detector",
    "create_camera_source",
    "create_qr_scanner",
    "estimate_qr_pose",
    "parse_qr_payload",
]
