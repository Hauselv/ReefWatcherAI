from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

from .capture import capture_frame
from .config import AppConfig
from .storage import ObservationStore
from .vision import analyze_image


class CaptureMonitor:
    def __init__(self, config: AppConfig, store: ObservationStore) -> None:
        self.config = config
        self.store = store
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_run_at: datetime | None = None
        self.last_error: str | None = None
        self.captures: int = 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="aquarium-capture-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    def status(self) -> dict:
        return {
            "running": self.running,
            "interval_seconds": self.config.camera.capture_interval_seconds,
            "last_run_at": self.last_run_at.isoformat() if self.last_run_at else None,
            "last_error": self.last_error,
            "captures": self.captures,
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_once()
            self._stop.wait(self.config.camera.capture_interval_seconds)

    def run_once(self) -> None:
        self.last_run_at = datetime.now(timezone.utc)
        try:
            latest = self.store.latest()
            image_path = capture_frame(self.config.camera)
            observation = analyze_image(
                image_path,
                self.config.analysis,
                self.config.model,
                previous_image_path=latest.image_path if latest else None,
            )
            self.store.add(observation)
            self.captures += 1
            self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            time.sleep(0.2)
