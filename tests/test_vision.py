from pathlib import Path

import cv2
import numpy as np

from aquarium_monitor.config import AnalysisConfig, CalibrationConfig, ModelConfig, Rect, ThresholdConfig
from aquarium_monitor.models import DetectionBox
from aquarium_monitor.vision import analyze_image, build_fish_detector, detect_waterline, filter_detection_boxes


def make_analysis_config() -> AnalysisConfig:
    return AnalysisConfig(
        water_roi=Rect(x=10, y=10, width=180, height=140),
        fish_roi=Rect(x=10, y=10, width=180, height=140),
        calibration=CalibrationConfig(min_level_cm=0, max_level_cm=40),
        thresholds=ThresholdConfig(
            min_water_level_cm=20,
            max_water_level_cm=42,
            min_fish_count=0,
            max_activity_index=0.8,
            low_activity_index=0.0,
        ),
    )


def test_detect_waterline_on_synthetic_image() -> None:
    image = np.full((180, 220, 3), 235, dtype=np.uint8)
    cv2.rectangle(image, (10, 70), (190, 150), (180, 220, 230), -1)
    cv2.line(image, (10, 70), (190, 70), (20, 120, 140), 3)

    level, confidence, y = detect_waterline(image, make_analysis_config())

    assert level is not None
    assert 21 <= level <= 24
    assert confidence > 0.2
    assert y is not None


def test_analyze_image_writes_overlay(tmp_path: Path) -> None:
    image_path = tmp_path / "aquarium.jpg"
    image = np.full((180, 220, 3), 235, dtype=np.uint8)
    cv2.rectangle(image, (10, 70), (190, 150), (180, 220, 230), -1)
    cv2.line(image, (10, 70), (190, 70), (20, 120, 140), 3)
    cv2.ellipse(image, (90, 110), (20, 8), 0, 0, 360, (40, 70, 90), -1)
    cv2.imwrite(str(image_path), image)

    observation = analyze_image(image_path, make_analysis_config(), ModelConfig())

    assert observation.overlay_path is not None
    assert observation.overlay_path.exists()
    assert observation.water_level_cm is not None
    assert observation.fish_count is not None


def test_yolo_world_enabled_builds_detector(monkeypatch) -> None:
    class FakeYoloWorld:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path
            self.classes = []

        def set_classes(self, prompts: list[str]) -> None:
            self.classes = prompts

    import sys
    import types

    fake_module = types.SimpleNamespace(YOLOWorld=FakeYoloWorld)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)

    analysis = make_analysis_config()
    model = ModelConfig(yolo_world_enabled=True, yolo_world_prompts=["guppy", "neon tetra"])

    detector = build_fish_detector(analysis, model)

    assert detector.prompts == ["guppy", "neon tetra"]


def test_filter_detection_boxes_by_confidence() -> None:
    boxes = [
        DetectionBox(x=0, y=0, width=10, height=10, confidence=0.42, label="fish"),
        DetectionBox(x=20, y=20, width=10, height=10, confidence=0.81, label="fish"),
        DetectionBox(x=40, y=40, width=10, height=10, confidence=0.9, label="fish"),
    ]

    filtered, confidence = filter_detection_boxes(boxes, 0.8)

    assert len(filtered) == 2
    assert confidence == 0.855
