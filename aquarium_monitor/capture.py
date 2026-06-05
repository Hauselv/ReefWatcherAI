from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2

from .config import CameraConfig


_CAMERA_LOCK = threading.Lock()


def capture_frame(config: CameraConfig) -> Path:
    with _CAMERA_LOCK:
        image_dir = Path(config.image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(config.source)
        if config.width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        if config.height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)

        try:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not capture frame from camera source {config.source!r}")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = image_dir / f"capture_{stamp}_{uuid4().hex[:8]}.jpg"
            if not cv2.imwrite(str(output_path), frame):
                raise RuntimeError(f"Could not write captured frame: {output_path}")
            return output_path
        finally:
            capture.release()
