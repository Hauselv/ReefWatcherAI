from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class Rect(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class CameraConfig(BaseModel):
    source: int | str = 0
    capture_interval_seconds: int = Field(default=180, ge=30)
    image_dir: Path = Path("data/images")
    width: int | None = None
    height: int | None = None


class StorageConfig(BaseModel):
    db_path: Path = Path("data/aquarium.sqlite3")


class CalibrationConfig(BaseModel):
    min_level_cm: float = 0.0
    max_level_cm: float = 45.0


class ThresholdConfig(BaseModel):
    min_water_level_cm: float = 34.0
    max_water_level_cm: float = 45.0
    min_fish_count: int = 1
    max_activity_index: float = 0.42
    low_activity_index: float = 0.015


class AnalysisConfig(BaseModel):
    water_roi: Rect
    fish_roi: Rect
    calibration: CalibrationConfig = CalibrationConfig()
    thresholds: ThresholdConfig = ThresholdConfig()


class ModelConfig(BaseModel):
    yolo_model_path: Path | None = None
    yolo_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    yolo_classes: list[str] = Field(default_factory=lambda: ["fish"])
    yolo_world_enabled: bool = False
    yolo_world_model_path: Path | str = "models/yolov8s-worldv2.pt"
    yolo_world_prompts: list[str] = Field(default_factory=lambda: ["fish", "aquarium fish"])
    yolo_world_confidence: float = Field(default=0.12, ge=0.0, le=1.0)
    yolo_world_device: str = "cpu"
    yolo_world_imgsz: int | None = Field(default=960, ge=320, le=2048)
    sam3_enabled: bool = False
    sam3_model_path: Path | None = None
    sam3_prompts: list[str] = Field(default_factory=lambda: ["fish"])
    sam3_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    sam3_device: str = "auto"
    sam3_half: bool = True
    sam3_imgsz: int | None = Field(default=None, ge=320, le=2048)


class ReportingConfig(BaseModel):
    use_llm: bool = False
    model: str = "gpt-4.1-mini"
    max_example_images: int = Field(default=3, ge=0, le=10)


class AppConfig(BaseModel):
    camera: CameraConfig
    storage: StorageConfig
    analysis: AnalysisConfig
    model: ModelConfig = ModelConfig()
    reporting: ReportingConfig = ReportingConfig()


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    config_path = Path(path)
    data: dict[str, Any] = {}
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(data)
