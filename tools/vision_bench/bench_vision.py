#!/usr/bin/env python3
"""Standalone vision benchmark and dataset capture CLI for laptop and Raspberry Pi."""

if __package__ in (None, ""):
    from pathlib import Path
    import sys

    _pkg_dir = Path(__file__).resolve().parent
    _parent_dir = str(_pkg_dir.parent)
    if _parent_dir not in sys.path:
        sys.path.insert(0, _parent_dir)
    __package__ = _pkg_dir.name

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .box_detector import BoxDetector, COCO91_CLASS_NAMES, create_box_detector
from .camera import CameraSource, create_camera_source
from .models import (
    BoxDetection,
    CameraModel,
    FrameBenchmark,
    QrDetection,
)
from .qr_scanner import QrScanner, create_qr_scanner

WINDOW_NAME = "GRAB Vision Benchmark"
MAX_SAVED_SAMPLES = 5


def resolve_default_model_path() -> str:
    """Locate warehouse_yolo11n.onnx relative to repository root if present."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = (
            parent
            / "ros2_ws"
            / "src"
            / "grab_perception"
            / "models"
            / "warehouse_yolo11n.onnx"
        )
        if candidate.is_file():
            return str(candidate)
    repo_root = here.parents[2] if len(here.parents) > 2 else here.parent
    return str(
        repo_root
        / "ros2_ws"
        / "src"
        / "grab_perception"
        / "models"
        / "warehouse_yolo11n.onnx"
    )


DEFAULT_MODEL_PATH = resolve_default_model_path()
_VISION_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_SSD_MODEL_PATH = str(
    _VISION_BENCH_DIR / "ssd_models" / "frozen_inference_graph.pb"
)
DEFAULT_SSD_CONFIG_PATH = str(
    _VISION_BENCH_DIR / "ssd_models" / "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
)


def parse_classes_arg(classes: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize comma-separated class names, presets ('coco80'), or sequences into a tuple."""
    if isinstance(classes, str):
        if classes.strip().lower() == "coco80":
            return tuple(COCO91_CLASS_NAMES[k] for k in sorted(COCO91_CLASS_NAMES))
        parsed = tuple(part.strip() for part in classes.split(",") if part.strip())
    else:
        parsed = tuple(str(part).strip() for part in classes if str(part).strip())
    if not parsed:
        raise ValueError("At least one class name must be provided")
    return parsed


def _draw_label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x = max(2, min(canvas.shape[1] - tw - 4, origin[0]))
    y = max(th + 4, min(canvas.shape[0] - baseline - 2, origin[1]))
    cv2.rectangle(
        canvas,
        (x - 2, y - th - 4),
        (x + tw + 2, y + baseline + 2),
        (16, 16, 16),
        cv2.FILLED,
    )
    cv2.putText(
        canvas,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame: np.ndarray,
    qr_detections: list[QrDetection],
    box_detections: list[BoxDetection],
    benchmark: FrameBenchmark,
    *,
    interactive: bool = False,
) -> np.ndarray:
    """Return an annotated copy of frame without mutating the raw BGR input."""
    vis = frame.copy()

    for box in box_detections:
        cv2.rectangle(
            vis,
            (box.u_min, box.v_min),
            (box.u_max, box.v_max),
            (255, 200, 0),
            2,
        )
        _draw_label(
            vis,
            f"{box.label} {box.confidence:.2f}",
            (box.u_min, box.v_min - 6),
            (255, 220, 80),
        )

    for qr in qr_detections:
        color = (0, 220, 0) if qr.payload.valid else (0, 165, 255)
        pts = qr.corners_px.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
        cx_i, cy_i = int(round(qr.center_px[0])), int(round(qr.center_px[1]))
        cv2.circle(vis, (cx_i, cy_i), 4, color, cv2.FILLED)

        min_u = int(np.min(qr.corners_px[:, 0]))
        min_v = int(np.min(qr.corners_px[:, 1]))
        max_v = int(np.max(qr.corners_px[:, 1]))

        status = "OK" if qr.payload.valid else "INVALID"
        payload_text = qr.payload.raw_text or "<empty>"
        _draw_label(vis, f"{payload_text} [{status}]", (min_u, min_v - 8), color)

        if qr.estimated_distance_m is not None and qr.lateral_offset_m is not None:
            pose_text = f"Z={qr.estimated_distance_m:.2f}m X={qr.lateral_offset_m:+.2f}m"
            _draw_label(vis, pose_text, (min_u, max_v + 18), color)

    inst_fps = (1000.0 / benchmark.total_ms) if benchmark.total_ms > 0.0 else 0.0
    hud = (
        f"FPS {inst_fps:5.1f} | total {benchmark.total_ms:5.1f}ms "
        f"(cap {benchmark.capture_ms:4.1f} / qr {benchmark.qr_ms:4.1f} / box {benchmark.box_ms:4.1f})"
    )
    _draw_label(vis, hud, (8, 22), (240, 240, 240), font_scale=0.52)
    if interactive:
        _draw_label(
            vis,
            "Keys: [s] save raw frame  [q] quit",
            (8, 44),
            (200, 220, 255),
            font_scale=0.48,
        )
    return vis


def _metric_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def summarize_benchmarks(
    records: list[FrameBenchmark],
    *,
    source_name: str,
    qr_backend: str,
    box_backend: str,
    valid_qr_frames: int = 0,
) -> dict[str, Any]:
    """Aggregate per-frame benchmarks into summary statistics."""
    frames_processed = len(records)
    frames_with_qr = sum(1 for r in records if r.qr_count > 0)
    total_qr_detections = sum(r.qr_count for r in records)
    total_box_detections = sum(r.box_count for r in records)

    capture_stats = _metric_stats([r.capture_ms for r in records])
    qr_stats = _metric_stats([r.qr_ms for r in records])
    box_stats = _metric_stats([r.box_ms for r in records])
    total_stats = _metric_stats([r.total_ms for r in records])

    mean_total = total_stats["mean"]
    fps = round((1000.0 / mean_total), 2) if mean_total > 0.0 else 0.0
    qr_hit_rate = (
        round(float(frames_with_qr) / float(frames_processed), 4)
        if frames_processed > 0
        else 0.0
    )

    return {
        "source": source_name,
        "qr_backend": qr_backend,
        "box_backend": box_backend,
        "frames_processed": frames_processed,
        "frames_with_qr": frames_with_qr,
        "frames_with_valid_box_qr": valid_qr_frames,
        "total_qr_detections": total_qr_detections,
        "total_box_detections": total_box_detections,
        "qr_hit_rate": qr_hit_rate,
        "fps": fps,
        "capture_ms": capture_stats,
        "qr_ms": qr_stats,
        "box_ms": box_stats,
        "total_ms": total_stats,
    }


def format_summary_text(summary: dict[str, Any]) -> str:
    """Format benchmark summary dictionary for terminal output."""
    lines = [
        f"Vision Benchmark Summary ({summary['source']}, qr={summary['qr_backend']}, box={summary['box_backend']})",
        (
            f"  frames={summary['frames_processed']}  fps={summary['fps']:.2f}  "
            f"qr_hit_rate={summary['qr_hit_rate']:.1%}  "
            f"qr_dets={summary['total_qr_detections']}  box_dets={summary['total_box_detections']}"
        ),
    ]
    for key in ("capture_ms", "qr_ms", "box_ms", "total_ms"):
        stats = summary[key]
        lines.append(
            f"  {key:<10s}: p50={stats['p50']:7.2f} ms  p95={stats['p95']:7.2f} ms  mean={stats['mean']:7.2f} ms"
        )
    return "\n".join(lines)


def save_raw_capture(frame: np.ndarray, capture_dir: str | Path, index: int) -> Path:
    """Persist an unannotated BGR frame to capture_dir for dataset collection."""
    out_dir = Path(capture_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = out_dir / f"capture_{stamp}_{index:04d}.png"
    if not cv2.imwrite(str(out_path), frame):
        raise RuntimeError(f"Failed to write raw capture to {out_path}")
    return out_path


def run_benchmark(
    source: str | CameraSource = "webcam",
    *,
    device: int = 0,
    replay_path: str | None = None,
    width: int | None = None,
    height: int | None = None,
    hfov: float = 62.2,
    qr_size_m: float = 0.06,
    qr_backend: str | QrScanner = "opencv",
    box_backend: str | BoxDetector = "contour",
    model_path: str | None = None,
    ssd_config: str | None = None,
    classes: str | tuple[str, ...] | list[str] | None = None,
    input_size: int | None = None,
    conf_threshold: float = 0.50,
    nms_threshold: float = 0.45,
    headless: bool = False,
    frames: int = 0,
    save_dir: str | Path | None = None,
    capture_dir: str | Path = "datasets/box_detection/captures",
) -> dict[str, Any]:
    """Execute the vision benchmark loop and return aggregated metrics."""
    owns_camera = isinstance(source, str)
    cam = (
        create_camera_source(
            source,
            device=device,
            replay_path=replay_path,
            width=width,
            height=height,
        )
        if isinstance(source, str)
        else source
    )

    qr_backend_name = qr_backend if isinstance(qr_backend, str) else type(qr_backend).__name__
    scanner = create_qr_scanner(qr_backend) if isinstance(qr_backend, str) else qr_backend

    box_backend_name = box_backend if isinstance(box_backend, str) else type(box_backend).__name__
    if box_backend == "ssd":
        resolved_model = model_path if model_path is not None else DEFAULT_SSD_MODEL_PATH
        resolved_ssd_config = ssd_config if ssd_config is not None else DEFAULT_SSD_CONFIG_PATH
        resolved_input_size = input_size if input_size is not None else 320
        resolved_classes = parse_classes_arg(classes) if classes is not None else None
    else:
        resolved_model = model_path if model_path is not None else DEFAULT_MODEL_PATH
        resolved_ssd_config = ssd_config
        resolved_input_size = input_size if input_size is not None else 416
        resolved_classes = (
            parse_classes_arg(classes)
            if classes is not None
            else ("rack", "pallet", "cone")
        )
    detector = (
        create_box_detector(
            box_backend,
            model_path=resolved_model,
            ssd_config=resolved_ssd_config,
            input_size=resolved_input_size,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            class_names=resolved_classes,
        )
        if isinstance(box_backend, str)
        else box_backend
    )

    target_frames = 50 if (headless and frames <= 0) else frames
    save_path = Path(save_dir) if save_dir is not None else None
    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)

    records: list[FrameBenchmark] = []
    valid_qr_frames = 0
    saved_samples = 0
    captured_count = 0
    camera_cache: dict[tuple[int, int], CameraModel] = {}

    try:
        while target_frames <= 0 or len(records) < target_frames:
            t0 = time.perf_counter()
            frame = cam.read()
            t1 = time.perf_counter()
            if frame is None:
                break

            frame_h, frame_w = frame.shape[:2]
            cam_model = camera_cache.get((frame_w, frame_h))
            if cam_model is None:
                cam_model = CameraModel.from_hfov(frame_w, frame_h, hfov_deg=hfov)
                camera_cache[(frame_w, frame_h)] = cam_model

            t2 = time.perf_counter()
            qr_dets = scanner.scan(frame, cam_model, qr_size_m=qr_size_m)
            t3 = time.perf_counter()
            box_dets = detector.detect(frame)
            t4 = time.perf_counter()

            bench = FrameBenchmark(
                capture_ms=(t1 - t0) * 1000.0,
                qr_ms=(t3 - t2) * 1000.0,
                box_ms=(t4 - t3) * 1000.0,
                total_ms=(t4 - t0) * 1000.0,
                qr_count=len(qr_dets),
                box_count=len(box_dets),
            )
            records.append(bench)
            if any(det.payload.valid for det in qr_dets):
                valid_qr_frames += 1

            need_vis = (not headless) or (
                save_path is not None and saved_samples < MAX_SAVED_SAMPLES
            )
            if need_vis:
                annotated = annotate_frame(
                    frame,
                    qr_dets,
                    box_dets,
                    bench,
                    interactive=not headless,
                )
                if save_path is not None and saved_samples < MAX_SAVED_SAMPLES:
                    sample_file = save_path / f"sample_{saved_samples:04d}.png"
                    cv2.imwrite(str(sample_file), annotated)
                    saved_samples += 1

                if not headless:
                    cv2.imshow(WINDOW_NAME, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("s"):
                        out_file = save_raw_capture(frame, capture_dir, captured_count)
                        captured_count += 1
                        print(f"Saved raw frame: {out_file}")
                    elif key in (ord("q"), 27):
                        break
                    try:
                        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
    finally:
        if not headless:
            cv2.destroyAllWindows()
        if owns_camera:
            cam.close()

    summary = summarize_benchmarks(
        records,
        source_name=cam.name,
        qr_backend=qr_backend_name,
        box_backend=box_backend_name,
        valid_qr_frames=valid_qr_frames,
    )
    if save_path is not None:
        summary_file = save_path / "benchmark_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(format_summary_text(summary))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for bench_vision."""
    parser = argparse.ArgumentParser(
        description="GRAB-ROBOT standalone vision benchmark and dataset capture tool."
    )
    parser.add_argument(
        "--source",
        choices=("webcam", "picamera2", "replay"),
        default="webcam",
        help="Frame source backend (default: webcam).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Webcam device index when --source webcam (default: 0).",
    )
    parser.add_argument(
        "--replay-path",
        default=None,
        help="Image directory or video file path when --source replay.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Capture width (defaults: 640 webcam, 1280 picamera2).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Capture height (defaults: 480 webcam, 720 picamera2).",
    )
    parser.add_argument(
        "--hfov",
        type=float,
        default=62.2,
        help="Horizontal field of view in degrees (default: 62.2 for IMX219).",
    )
    parser.add_argument(
        "--qr-size-m",
        type=float,
        default=0.06,
        help="Physical QR sticker edge width in meters (default: 0.06).",
    )
    parser.add_argument(
        "--qr-backend",
        choices=("opencv", "pyzbar"),
        default="opencv",
        help="QR decoding backend (default: opencv).",
    )
    parser.add_argument(
        "--box-backend",
        choices=("none", "contour", "yolo_onnx", "ssd"),
        default="contour",
        help="Box detection backend (default: contour).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to box detector weights (defaults: warehouse_yolo11n.onnx for yolo_onnx, frozen_inference_graph.pb for ssd).",
    )
    parser.add_argument(
        "--ssd-config",
        default=DEFAULT_SSD_CONFIG_PATH,
        help="Path to SSD .pbtxt config when --box-backend ssd.",
    )
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated class names (defaults: rack,pallet,cone for yolo_onnx; COCO-91 for ssd).",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=None,
        help="Square model input dimension (defaults: 416 for yolo_onnx, 320 for ssd).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.50,
        help="Detector confidence threshold (default: 0.50).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV GUI windows (for SSH / Pi bench runs).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Frame limit (0 means unlimited interactively, 50 when --headless).",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory for benchmark_summary.json and up to 5 sample PNGs.",
    )
    parser.add_argument(
        "--capture-dir",
        default="datasets/box_detection/captures",
        help="Directory for raw frames saved with 's' in interactive mode.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    run_benchmark(
        source=args.source,
        device=args.device,
        replay_path=args.replay_path,
        width=args.width,
        height=args.height,
        hfov=args.hfov,
        qr_size_m=args.qr_size_m,
        qr_backend=args.qr_backend,
        box_backend=args.box_backend,
        model_path=args.model,
        ssd_config=args.ssd_config,
        classes=args.classes,
        input_size=args.input_size,
        conf_threshold=args.conf,
        headless=args.headless,
        frames=args.frames,
        save_dir=args.save_dir,
        capture_dir=args.capture_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
