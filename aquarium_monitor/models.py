from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DetectionBox(BaseModel):
    x: float
    y: float
    width: float
    height: float
    confidence: float
    label: str = "fish"


class Observation(BaseModel):
    timestamp: datetime = Field(default_factory=utc_now)
    image_path: Path
    overlay_path: Path | None = None
    water_level_cm: float | None = None
    water_level_confidence: float = 0.0
    fish_count: int | None = None
    model_confidence: float = 0.0
    activity_index: float = 0.0
    flags: list[str] = Field(default_factory=list)
    boxes: list[DetectionBox] = Field(default_factory=list)


class Summary(BaseModel):
    latest: Observation | None
    count: int
    water_min_cm: float | None
    water_max_cm: float | None
    water_avg_cm: float | None
    fish_min: int | None
    fish_max: int | None
    fish_avg: float | None
    activity_avg: float | None
    flags: list[str]


class ReportInput(BaseModel):
    generated_at: datetime = Field(default_factory=utc_now)
    period_hours: int
    summary: Summary
    notable_observations: list[Observation]


class ReportOutput(BaseModel):
    status: str
    headline: str
    body: str
    warnings: list[str]
    uncertainties: list[str]
    input: ReportInput
    llm_used: bool = False
    raw_llm_response: str | None = None


def observation_to_row(observation: Observation) -> dict[str, Any]:
    payload = observation.model_dump(mode="json")
    payload["image_path"] = str(observation.image_path)
    payload["overlay_path"] = str(observation.overlay_path) if observation.overlay_path else None
    return payload

