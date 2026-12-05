"""Camera source abstractions for laptop webcam, Raspberry Pi Picamera2, and replay."""

from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})


class CameraSource(Protocol):
    """Frame producer interface shared by live cameras and offline replay."""

    @property
    def name(self) -> str:
        """Human-readable identifier for benchmark logs."""
        ...

    def read(self) -> np.ndarray | None:
        """Return next BGR frame or None on end-of-stream / capture failure."""
        ...

    def close(self) -> None:
        """Release underlying camera or file handles."""
        ...


class WebcamSource:
    """V4L2/OpenCV webcam capture source."""

    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480) -> None:
        """Open a VideoCapture device and configure requested dimensions."""
        self._device_index = int(device_index)
        self._cap = cv2.VideoCapture(self._device_index)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"Failed to open webcam device index {self._device_index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    @property
    def name(self) -> str:
        """Return webcam device identifier."""
        return f"webcam:{self._device_index}"

    def read(self) -> np.ndarray | None:
        """Grab and return one BGR frame, or None if capture fails."""
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def close(self) -> None:
        """Release the OpenCV VideoCapture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class PiCamera2Source:
    """Raspberry Pi CSI camera source via picamera2 (lazy-imported)."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        """Initialize and start Picamera2 in OpenCV-compatible BGR layout."""
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "picamera2 is not installed. Install python3-picamera2 on Raspberry Pi OS "
                "or use --source webcam / --source replay."
            ) from exc

        self._width = int(width)
        self._height = int(height)
        self._picam2 = Picamera2()
        # libcamera's RGB888 stream delivers bytes in B-G-R order, matching OpenCV directly.
        config = self._picam2.create_preview_configuration(
            main={"size": (self._width, self._height), "format": "RGB888"}
        )
        self._picam2.configure(config)
        self._picam2.start()

    @property
    def name(self) -> str:
        """Return Picamera2 source identifier."""
        return f"picamera2:{self._width}x{self._height}"

    def read(self) -> np.ndarray | None:
        """Capture one BGR frame array from Picamera2."""
        if self._picam2 is None:
            return None
        return self._picam2.capture_array("main")

    def close(self) -> None:
        """Stop and close Picamera2."""
        if self._picam2 is not None:
            try:
                self._picam2.stop()
            finally:
                self._picam2.close()
                self._picam2 = None


class ReplaySource:
    """Offline frame source reading sorted image directories or video files."""

    def __init__(self, path: str | Path) -> None:
        """Open a directory of images or a video file for deterministic replay."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Replay path does not exist: {target}")

        self._path = target
        self._closed = False
        self._image_paths: list[Path] = []
        self._image_index = 0
        self._cap: cv2.VideoCapture | None = None

        if target.is_dir():
            self._image_paths = [
                p
                for p in sorted(target.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ]
            if not self._image_paths:
                raise RuntimeError(
                    f"No .png/.jpg/.jpeg images found in replay directory: {target}"
                )
        else:
            cap = cv2.VideoCapture(str(target))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Failed to open replay video file: {target}")
            self._cap = cap

    @property
    def name(self) -> str:
        """Return replay source identifier."""
        return f"replay:{self._path.name}"

    def read(self) -> np.ndarray | None:
        """Return next BGR frame, or None at end-of-stream."""
        if self._closed:
            return None

        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            return frame

        if self._image_index >= len(self._image_paths):
            return None
        img_path = self._image_paths[self._image_index]
        self._image_index += 1
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to decode replay image: {img_path}")
        return frame

    def close(self) -> None:
        """Close underlying replay handles."""
        self._closed = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _build_webcam(
    device: int,
    replay_path: str | None,
    width: int | None,
    height: int | None,
) -> CameraSource:
    del replay_path
    return WebcamSource(device_index=device, width=width or 640, height=height or 480)


def _build_picamera2(
    device: int,
    replay_path: str | None,
    width: int | None,
    height: int | None,
) -> CameraSource:
    del device, replay_path
    return PiCamera2Source(width=width or 1280, height=height or 720)


def _build_replay(
    device: int,
    replay_path: str | None,
    width: int | None,
    height: int | None,
) -> CameraSource:
    del device, width, height
    if not replay_path:
        raise ValueError("replay_path is required when source='replay'")
    return ReplaySource(replay_path)


CAMERA_FACTORIES: dict[str, Callable[[int, str | None, int | None, int | None], CameraSource]] = {
    "webcam": _build_webcam,
    "picamera2": _build_picamera2,
    "replay": _build_replay,
}


def create_camera_source(
    source: str,
    device: int = 0,
    replay_path: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> CameraSource:
    """Instantiate a CameraSource by name from the registered camera factories."""
    factory = CAMERA_FACTORIES.get(source)
    if factory is None:
        supported = ", ".join(sorted(CAMERA_FACTORIES))
        raise ValueError(f"Unknown camera source '{source}'. Supported: {supported}")
    return factory(device, replay_path, width, height)
