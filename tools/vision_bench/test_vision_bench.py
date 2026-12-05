"""Unit and integration tests for tools/vision_bench."""

import builtins
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from .bench_vision import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SSD_CONFIG_PATH,
    DEFAULT_SSD_MODEL_PATH,
    annotate_frame,
    main as cli_main,
    run_benchmark,
    save_raw_capture,
)
from .box_detector import (
    COCO91_CLASS_NAMES,
    ContourBoxDetector,
    NoOpBoxDetector,
    SsdBoxDetector,
    YoloOnnxBoxDetector,
    create_box_detector,
)
from .camera import ReplaySource, create_camera_source
from .models import (
    BoxDetection,
    CameraModel,
    FrameBenchmark,
    estimate_qr_pose,
    parse_qr_payload,
)
from .qr_scanner import OpenCvQrScanner, create_qr_scanner


def _make_qr_frame(
    text: str,
    width: int = 640,
    height: int = 480,
    qr_size_px: int = 180,
    offset_x_px: int = 0,
    offset_y_px: int = 0,
) -> np.ndarray:
    encoder = cv2.QRCodeEncoder_create()
    qr_gray = encoder.encode(text)
    qr_resized = cv2.resize(
        qr_gray, (qr_size_px, qr_size_px), interpolation=cv2.INTER_NEAREST
    )
    qr_bgr = cv2.cvtColor(qr_resized, cv2.COLOR_GRAY2BGR)

    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    x0 = (width - qr_size_px) // 2 + offset_x_px
    y0 = (height - qr_size_px) // 2 + offset_y_px
    canvas[y0 : y0 + qr_size_px, x0 : x0 + qr_size_px] = qr_bgr
    return canvas


def test_parse_qr_payload_valid_and_invalid():
    """Verify strict BOX-[A-Z]NNN validation and rack/number extraction."""
    p1 = parse_qr_payload("BOX-A001")
    assert p1.valid is True
    assert p1.raw_text == "BOX-A001"
    assert p1.rack_id == "A"
    assert p1.box_number == 1

    p2 = parse_qr_payload("BOX-Z999")
    assert p2.valid is True
    assert p2.rack_id == "Z"
    assert p2.box_number == 999

    for bad in ("", "HELLO", "box-a001", "BOX-A01", "BOX-A1000", "BOX-1001", "BOX-A001 "):
        parsed = parse_qr_payload(bad)
        assert parsed.valid is False
        assert parsed.raw_text == bad
        assert parsed.rack_id is None
        assert parsed.box_number is None


def test_camera_model_and_estimate_qr_pose():
    """Pinhole pose estimation recovers exact Z distance and X lateral offset."""
    cam = CameraModel.from_hfov(640, 480, hfov_deg=62.2)
    assert cam.cx == pytest.approx(320.0)
    assert cam.cy == pytest.approx(240.0)
    assert cam.fx == pytest.approx(530.47, abs=0.05)
    assert cam.fy == pytest.approx(cam.fx)

    qr_size_m = 0.06
    target_z = 0.60
    target_x = 0.12
    expected_px_width = (cam.fx * qr_size_m) / target_z
    u_center = cam.cx + (cam.fx * target_x) / target_z
    half = expected_px_width / 2.0

    corners = np.array(
        [
            [u_center - half, cam.cy - half],
            [u_center + half, cam.cy - half],
            [u_center + half, cam.cy + half],
            [u_center - half, cam.cy + half],
        ],
        dtype=np.float32,
    )
    px_w, dist_m, lat_m = estimate_qr_pose(corners, cam, qr_size_m=qr_size_m)
    assert px_w == pytest.approx(expected_px_width, rel=1e-4)
    assert dist_m == pytest.approx(target_z, rel=1e-4)
    assert lat_m == pytest.approx(target_x, rel=1e-4)

    with pytest.raises(ValueError):
        estimate_qr_pose(np.zeros((4, 2), dtype=np.float32), cam)


def test_opencv_qr_scanner_decodes_valid_and_invalid_payloads():
    """OpenCvQrScanner decodes synthetic QR frames and flags payload conformance."""
    cam = CameraModel.from_hfov(640, 480, hfov_deg=62.2)
    scanner = create_qr_scanner("opencv")
    assert isinstance(scanner, OpenCvQrScanner)

    valid_frame = _make_qr_frame("BOX-A001", offset_x_px=60)
    dets = scanner.scan(valid_frame, cam, qr_size_m=0.06)
    assert len(dets) == 1
    det = dets[0]
    assert det.payload.valid is True
    assert det.payload.rack_id == "A"
    assert det.payload.box_number == 1
    assert det.backend == "opencv"
    assert det.estimated_distance_m is not None and det.estimated_distance_m > 0.0
    assert det.lateral_offset_m is not None and det.lateral_offset_m > 0.0

    invalid_frame = _make_qr_frame("OTHER-LABEL")
    invalid_dets = scanner.scan(invalid_frame, cam, qr_size_m=0.06)
    assert len(invalid_dets) == 1
    assert invalid_dets[0].payload.valid is False
    assert invalid_dets[0].payload.raw_text == "OTHER-LABEL"


def test_missing_optional_backends_raise_clear_runtime_errors(monkeypatch):
    """picamera2 and pyzbar raise actionable RuntimeErrors when unavailable."""
    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in ("picamera2", "pyzbar") or name.startswith(("picamera2.", "pyzbar.")):
            raise ImportError(f"Simulated missing {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(RuntimeError, match="picamera2"):
        create_camera_source("picamera2")
    with pytest.raises(RuntimeError, match="pyzbar"):
        create_qr_scanner("pyzbar")


def test_contour_and_noop_box_detectors():
    """ContourBoxDetector locates synthetic rectangular boxes; NoOp returns empty."""
    frame = np.full((480, 640, 3), 230, dtype=np.uint8)
    cv2.rectangle(frame, (180, 120), (420, 320), (65, 95, 130), cv2.FILLED)

    contour_det = create_box_detector("contour")
    assert isinstance(contour_det, ContourBoxDetector)
    boxes = contour_det.detect(frame)
    assert len(boxes) >= 1
    top = boxes[0]
    assert top.label == "box_candidate"
    assert top.backend == "contour"
    assert abs(top.u_min - 180) <= 8 and abs(top.u_max - 420) <= 8
    assert abs(top.v_min - 120) <= 8 and abs(top.v_max - 320) <= 8
    assert top.confidence > 0.5

    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert contour_det.detect(blank) == []

    noop_det = create_box_detector("none")
    assert isinstance(noop_det, NoOpBoxDetector)
    assert noop_det.detect(frame) == []


def test_yolo_onnx_box_detector_against_real_model():
    """YoloOnnxBoxDetector loads warehouse_yolo11n.onnx and returns BoxDetections."""
    model_path = Path(DEFAULT_MODEL_PATH)
    assert model_path.is_file(), f"Missing ONNX model at {model_path}"

    detector = create_box_detector("yolo_onnx", model_path=str(model_path), conf_threshold=0.25)
    assert isinstance(detector, YoloOnnxBoxDetector)

    frame = np.full((480, 640, 3), 140, dtype=np.uint8)
    cv2.rectangle(frame, (140, 80), (340, 400), (200, 110, 40), cv2.FILLED)
    dets = detector.detect(frame)
    assert isinstance(dets, list)
    for det in dets:
        assert isinstance(det, BoxDetection)
        assert det.backend == "yolo_onnx"
        assert det.label in ("rack", "pallet", "cone")
        assert 0 <= det.u_min <= det.u_max < 640
        assert 0 <= det.v_min <= det.v_max < 480
        assert 0.0 <= det.confidence <= 1.0

    with pytest.raises(FileNotFoundError):
        create_box_detector("yolo_onnx", model_path="/tmp/missing_vision_bench_model.onnx")


def test_ssd_box_detector_against_real_model():
    """SsdBoxDetector loads MobileNetV3-SSD, maps COCO-91 labels, and clamps boxes."""
    weights = Path(DEFAULT_SSD_MODEL_PATH)
    config = Path(DEFAULT_SSD_CONFIG_PATH)
    assert weights.is_file(), f"Missing SSD weights at {weights}"
    assert config.is_file(), f"Missing SSD config at {config}"
    assert COCO91_CLASS_NAMES[1] == "person"
    assert COCO91_CLASS_NAMES[90] == "toothbrush"
    assert len(COCO91_CLASS_NAMES) == 80

    detector = create_box_detector(
        "ssd",
        model_path=str(weights),
        ssd_config=str(config),
        conf_threshold=0.05,
    )
    assert isinstance(detector, SsdBoxDetector)
    assert detector.input_size == 320

    frame = np.full((480, 640, 3), 140, dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (300, 400), (20, 200, 20), cv2.FILLED)
    dets = detector.detect(frame)
    assert isinstance(dets, list)
    assert len(dets) >= 1
    for det in dets:
        assert isinstance(det, BoxDetection)
        assert det.backend == "ssd"
        assert det.label in COCO91_CLASS_NAMES.values() or det.label.startswith("class_")
        assert 0 <= det.u_min < det.u_max < 640
        assert 0 <= det.v_min < det.v_max < 480
        assert 0.0 <= det.confidence <= 1.0

    with pytest.raises(FileNotFoundError):
        create_box_detector(
            "ssd",
            model_path="/tmp/missing_ssd_weights.pb",
            ssd_config=str(config),
        )
    with pytest.raises(FileNotFoundError):
        create_box_detector(
            "ssd",
            model_path=str(weights),
            ssd_config="/tmp/missing_ssd_config.pbtxt",
        )


def test_ssd_cli_defaults_and_benchmark(tmp_path: Path):
    """CLI --box-backend ssd defaults weights, pbtxt config, and 320x320 input size."""
    replay_dir = tmp_path / "ssd_replay"
    replay_dir.mkdir()
    for i in range(2):
        frame = _make_qr_frame("BOX-S001")
        cv2.rectangle(frame, (100, 100), (300, 400), (20, 200, 20), cv2.FILLED)
        cv2.imwrite(str(replay_dir / f"frame_{i:03d}.png"), frame)

    ssd_out = tmp_path / "ssd_out"
    rc = cli_main(
        [
            "--source",
            "replay",
            "--replay-path",
            str(replay_dir),
            "--qr-backend",
            "opencv",
            "--box-backend",
            "ssd",
            "--conf",
            "0.25",
            "--headless",
            "--frames",
            "2",
            "--save-dir",
            str(ssd_out),
        ]
    )
    assert rc == 0
    summary = json.loads((ssd_out / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["frames_processed"] == 2
    assert summary["box_backend"] == "ssd"
    assert summary["total_box_detections"] >= 2


def test_replay_source_directory_and_video(tmp_path: Path):
    """ReplaySource reads sorted images or video frames and returns None at EOF."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    frame_b = np.full((120, 160, 3), 50, dtype=np.uint8)
    frame_a = np.full((120, 160, 3), 10, dtype=np.uint8)
    frame_c = np.full((120, 160, 3), 90, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "02_mid.png"), frame_b)
    cv2.imwrite(str(img_dir / "01_first.png"), frame_a)
    cv2.imwrite(str(img_dir / "03_last.jpg"), frame_c)
    (img_dir / "notes.txt").write_text("ignored", encoding="utf-8")

    src = create_camera_source("replay", replay_path=str(img_dir))
    assert isinstance(src, ReplaySource)
    try:
        r1 = src.read()
        r2 = src.read()
        r3 = src.read()
        r4 = src.read()
    finally:
        src.close()

    assert r1 is not None and int(r1[0, 0, 0]) == 10
    assert r2 is not None and int(r2[0, 0, 0]) == 50
    assert r3 is not None and int(r3[0, 0, 0]) > 80
    assert r4 is None

    video_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120)
    )
    assert writer.isOpened()
    for val in (20, 60, 100):
        writer.write(np.full((120, 160, 3), val, dtype=np.uint8))
    writer.release()

    vid_src = ReplaySource(video_path)
    try:
        frames = [vid_src.read() for _ in range(4)]
    finally:
        vid_src.close()

    assert all(f is not None for f in frames[:3])
    assert frames[3] is None


def test_run_benchmark_headless_replay_and_artifacts(tmp_path: Path):
    """Headless run_benchmark processes replay frames, writes JSON summary + up to 5 PNGs."""
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    save_dir = tmp_path / "out"

    for i in range(6):
        frame = _make_qr_frame("BOX-B042", qr_size_px=150)
        cv2.rectangle(frame, (30, 60), (160, 260), (70, 90, 120), cv2.FILLED)
        cv2.imwrite(str(replay_dir / f"frame_{i:03d}.png"), frame)

    summary = run_benchmark(
        source="replay",
        replay_path=str(replay_dir),
        qr_backend="opencv",
        box_backend="contour",
        headless=True,
        frames=0,
        save_dir=save_dir,
    )

    assert summary["frames_processed"] == 6
    assert summary["frames_with_qr"] == 6
    assert summary["frames_with_valid_box_qr"] == 6
    assert summary["qr_hit_rate"] == pytest.approx(1.0)
    assert summary["total_box_detections"] >= 6
    assert summary["fps"] > 0.0
    for metric in ("capture_ms", "qr_ms", "box_ms", "total_ms"):
        assert {"mean", "p50", "p95"} <= set(summary[metric].keys())
        assert summary[metric]["p95"] >= summary[metric]["p50"] >= 0.0

    summary_file = save_dir / "benchmark_summary.json"
    assert summary_file.is_file()
    loaded = json.loads(summary_file.read_text(encoding="utf-8"))
    assert loaded == summary

    sample_pngs = sorted(save_dir.glob("sample_*.png"))
    assert len(sample_pngs) == 5

    yolo_out = tmp_path / "yolo_out"
    rc = cli_main(
        [
            "--source",
            "replay",
            "--replay-path",
            str(replay_dir),
            "--qr-backend",
            "opencv",
            "--box-backend",
            "yolo_onnx",
            "--model",
            DEFAULT_MODEL_PATH,
            "--headless",
            "--frames",
            "2",
            "--save-dir",
            str(yolo_out),
        ]
    )
    assert rc == 0
    yolo_summary = json.loads((yolo_out / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert yolo_summary["frames_processed"] == 2
    assert yolo_summary["box_backend"] == "yolo_onnx"


def test_opencv_qr_single_fallback_and_annotation_helpers(tmp_path: Path, monkeypatch):
    """Verify detectAndDecode fallback, non-mutating annotation, and raw capture saving."""
    cam = CameraModel.from_hfov(640, 480)
    scanner = OpenCvQrScanner()
    frame = _make_qr_frame("BOX-C123")
    raw_copy = frame.copy()

    class _MultiFailProxy:
        def __init__(self, inner):
            self._inner = inner

        def detectAndDecodeMulti(self, _img):
            return False, (), None, ()

        def detectAndDecode(self, img):
            return self._inner.detectAndDecode(img)

    monkeypatch.setattr(scanner, "_detector", _MultiFailProxy(scanner._detector))
    dets = scanner.scan(frame, cam)
    assert len(dets) == 1
    assert dets[0].payload.valid is True
    assert dets[0].payload.rack_id == "C"
    assert dets[0].payload.box_number == 123

    bench = FrameBenchmark(1.0, 2.0, 3.0, 6.0, qr_count=1, box_count=1)
    box = BoxDetection("box_candidate", 50, 50, 200, 200, 0.9, "contour")
    annotated = annotate_frame(frame, dets, [box], bench, interactive=True)
    assert np.array_equal(frame, raw_copy)
    assert not np.array_equal(annotated, frame)

    saved_path = save_raw_capture(frame, tmp_path / "captures", 0)
    assert saved_path.is_file()
    reloaded = cv2.imread(str(saved_path), cv2.IMREAD_COLOR)
    assert reloaded is not None and np.array_equal(reloaded, raw_copy)


def test_yolo_onnx_wrapper_maps_visual_detections(monkeypatch):
    """YoloOnnxBoxDetector converts VisualDetections from YoloOnnxDetector to BoxDetections."""
    detector = create_box_detector("yolo_onnx", model_path=DEFAULT_MODEL_PATH)
    from grab_perception.semantic_fusion import VisualDetection

    monkeypatch.setattr(
        detector._detector,
        "detect",
        lambda _bgr: [VisualDetection("rack", 10, 20, 110, 220, 0.87)],
    )
    dets = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert dets == [
        BoxDetection(
            label="rack",
            u_min=10,
            v_min=20,
            u_max=110,
            v_max=220,
            confidence=0.87,
            backend="yolo_onnx",
        )
    ]


def test_standalone_copy_executes_without_ros_workspace(tmp_path: Path):
    """Verify copied vision_bench directory runs standalone via python3 bench_vision.py."""
    src_dir = Path(__file__).resolve().parent
    copied_dir = tmp_path / "pi_vision_bench"
    shutil.copytree(
        src_dir,
        copied_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )

    replay_dir = tmp_path / "frames"
    replay_dir.mkdir()
    cv2.imwrite(str(replay_dir / "001.png"), _make_qr_frame("BOX-D007"))

    save_dir = tmp_path / "pi_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(copied_dir / "bench_vision.py"),
            "--source",
            "replay",
            "--replay-path",
            str(replay_dir),
            "--qr-backend",
            "opencv",
            "--box-backend",
            "contour",
            "--headless",
            "--frames",
            "1",
            "--save-dir",
            str(save_dir),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Vision Benchmark Summary" in proc.stdout
    summary = json.loads((save_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["frames_processed"] == 1
    assert summary["frames_with_valid_box_qr"] == 1

