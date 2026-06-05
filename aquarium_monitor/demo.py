from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig
from .models import DetectionBox, Observation
from .storage import ObservationStore
from .vision import evaluate_flags


def create_demo_image(path: Path, water_y: int, fish_positions: list[tuple[int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((760, 1280, 3), (238, 243, 242), dtype=np.uint8)
    cv2.rectangle(image, (90, 90), (1190, 690), (219, 232, 235), -1)
    cv2.rectangle(image, (90, 90), (1190, 690), (62, 79, 91), 4)
    cv2.rectangle(image, (90, water_y), (1190, 690), (194, 224, 229), -1)
    cv2.line(image, (90, water_y), (1190, water_y), (0, 132, 144), 3)
    for x, y in fish_positions:
        cv2.ellipse(image, (x, y), (38, 15), 0, 0, 360, (31, 91, 120), -1)
        cv2.circle(image, (x + 30, y - 2), 3, (245, 248, 250), -1)
        cv2.circle(image, (x + 31, y - 2), 1, (20, 25, 28), -1)
    cv2.imwrite(str(path), image)


def seed_demo_data(config: AppConfig, store: ObservationStore) -> None:
    if store.count() > 0:
        if store.list_since(24):
            return
        latest = store.latest()
        if latest and "demo_" not in latest.image_path.name:
            return
        store.clear()

    image_dir = Path(config.camera.image_dir)
    now = datetime.now(timezone.utc)
    for index in range(32):
        timestamp = now - timedelta(minutes=(31 - index) * 45)
        water_y = 226 + int(np.sin(index / 5.0) * 7)
        positions = [
            (320 + (index * 17) % 520, 390 + int(np.sin(index) * 44)),
            (700 + (index * 11) % 260, 500 + int(np.cos(index / 2) * 36)),
            (520 + (index * 7) % 420, 300 + int(np.sin(index / 3) * 28)),
        ]
        if index % 9 == 0:
            positions = positions[:2]
        image_path = image_dir / f"demo_{index:03}.jpg"
        overlay_path = image_dir / f"demo_{index:03}_overlay.jpg"
        create_demo_image(image_path, water_y, positions)
        create_demo_image(overlay_path, water_y, positions)
        water_pct = 1.0 - ((water_y - config.analysis.water_roi.y) / config.analysis.water_roi.height)
        water_level = config.analysis.calibration.min_level_cm + water_pct * (
            config.analysis.calibration.max_level_cm - config.analysis.calibration.min_level_cm
        )
        observation = Observation(
            timestamp=timestamp,
            image_path=image_path,
            overlay_path=overlay_path,
            water_level_cm=round(float(water_level), 2),
            water_level_confidence=0.74,
            fish_count=len(positions),
            model_confidence=0.32,
            activity_index=round(float(0.04 + abs(np.sin(index / 4)) * 0.12), 4),
            boxes=[
                DetectionBox(x=x - 38, y=y - 15, width=76, height=30, confidence=0.32, label="fish-like")
                for x, y in positions
            ],
        )
        observation.flags = evaluate_flags(observation, config.analysis)
        store.add(observation)
