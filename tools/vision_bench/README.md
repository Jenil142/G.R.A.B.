# `tools/vision_bench/`

Standalone vision benchmark and raw-frame capture harness with zero ROS 2 runtime dependency. Runs identically on an Ubuntu laptop webcam, Raspberry Pi 2 / Pi 4B with `picamera2` (IMX219), and offline image/video replay.

Target QR sticker specification:
- Physical width: `0.06 m` (6 cm)
- Payload format: `BOX-[A-Z][001-999]` (validated via `^BOX-([A-Z])(\d{3})$`)

## Laptop Webcam (Interactive)

```bash
python3 tools/vision_bench/bench_vision.py \
  --source webcam --device 0 \
  --qr-backend opencv --box-backend contour
```

- Press `s` to save a raw unannotated BGR frame to `datasets/box_detection/captures` (override with `--capture-dir`).
- Press `q` to quit.
- Test the ONNX YOLO pipeline on the laptop CPU:

```bash
python3 tools/vision_bench/bench_vision.py \
  --source webcam --device 0 \
  --qr-backend opencv --box-backend yolo_onnx
```

- Test the OpenCV DNN MobileNetV3-SSD (`320x320`, COCO-91) pipeline on the laptop CPU:

```bash
python3 tools/vision_bench/bench_vision.py \
  --source webcam --device 0 \
  --qr-backend opencv --box-backend ssd
```

## Raspberry Pi 2 / Pi 4B (`picamera2`, Headless over SSH)

Copy `tools/vision_bench/` onto the Pi (only `opencv-python` and `numpy` are required; `python3-picamera2` for IMX219, optional `pyzbar` for ZBar):

```bash
python3 bench_vision.py \
  --source picamera2 --width 1280 --height 720 --hfov 62.2 \
  --qr-backend opencv --box-backend contour \
  --headless --frames 50 --save-dir /tmp/pi_bench
```

Swap `--qr-backend pyzbar` if `libzbar0` + `pyzbar` are installed, or `--box-backend none` to benchmark QR + capture latency alone.

## Offline Replay (Laptop)

Replay a directory of sorted `.png`/`.jpg`/`.jpeg` frames or a video file:

```bash
python3 tools/vision_bench/bench_vision.py \
  --source replay --replay-path datasets/qr_samples \
  --qr-backend opencv --box-backend yolo_onnx \
  --headless --frames 50 --save-dir /tmp/replay_bench
```

Outputs `benchmark_summary.json` and up to 5 annotated sample PNGs into `--save-dir`.

## Tests

```bash
pytest tools/vision_bench/test_vision_bench.py
```
