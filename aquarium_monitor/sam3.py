from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ModelConfig
from .models import DetectionBox


_SAM3_LOCK = threading.Lock()
_SAM3_PREDICTOR_CACHE: dict[tuple[str, str, float, bool, int | None], Any] = {}


@dataclass
class Sam3Status:
    available: bool
    enabled: bool
    dependency_available: bool
    reason: str
    model_path: str | None
    prompts: list[str]
    device: str
    confidence: float

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "enabled": self.enabled,
            "dependency_available": self.dependency_available,
            "reason": self.reason,
            "model_path": self.model_path,
            "prompts": self.prompts,
            "device": self.device,
            "confidence": self.confidence,
        }


def normalize_prompts(prompts: list[str] | None) -> list[str]:
    cleaned = [prompt.strip() for prompt in prompts or [] if prompt and prompt.strip()]
    return cleaned or ["fish"]


def _sam3_import_error() -> str | None:
    try:
        from ultralytics.models.sam import SAM3SemanticPredictor  # noqa: F401
    except Exception as exc:
        return str(exc)
    return None


def _can_use_half(device: str) -> bool:
    if device == "cpu":
        return False
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def sam3_status(config: ModelConfig) -> Sam3Status:
    import_error = _sam3_import_error()
    dependency_available = import_error is None
    prompts = normalize_prompts(config.sam3_prompts)
    if not config.sam3_enabled:
        reason = "SAM3 dependency is installed but disabled in config.yaml" if dependency_available else (
            f"SAM3 is disabled and the dependency import failed: {import_error}"
        )
        return Sam3Status(False, False, dependency_available, reason, None, prompts, config.sam3_device, config.sam3_confidence)
    if import_error:
        return Sam3Status(
            False,
            True,
            False,
            f"Install the sam3 extra: pip install -e .[sam3]. Import error: {import_error}",
            Path(config.sam3_model_path).as_posix() if config.sam3_model_path else None,
            prompts,
            config.sam3_device,
            config.sam3_confidence,
        )
    if not config.sam3_model_path:
        return Sam3Status(
            False,
            True,
            dependency_available,
            "Set model.sam3_model_path to a downloaded sam3.pt file",
            None,
            prompts,
            config.sam3_device,
            config.sam3_confidence,
        )
    model_path = Path(config.sam3_model_path)
    if not model_path.exists():
        return Sam3Status(
            False,
            True,
            dependency_available,
            f"SAM3 model file not found: {model_path.as_posix()}",
            model_path.as_posix(),
            prompts,
            config.sam3_device,
            config.sam3_confidence,
        )
    return Sam3Status(
        True,
        True,
        True,
        "SAM3 is configured",
        model_path.as_posix(),
        prompts,
        config.sam3_device,
        config.sam3_confidence,
    )


def _tensor_to_list(value: Any) -> list:
    if value is None:
        return []
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _predictor_cache_key(config: ModelConfig, device: str, half: bool) -> tuple[str, str, float, bool, int | None]:
    return (
        str(config.sam3_model_path),
        device or "auto",
        config.sam3_confidence,
        half,
        config.sam3_imgsz,
    )


def _get_sam3_predictor(config: ModelConfig, device: str, half: bool) -> Any:
    from ultralytics.models.sam import SAM3SemanticPredictor

    cache_key = _predictor_cache_key(config, device, half)
    predictor = _SAM3_PREDICTOR_CACHE.get(cache_key)
    if predictor is not None:
        return predictor

    overrides = {
        "conf": config.sam3_confidence,
        "task": "segment",
        "mode": "predict",
        "model": str(config.sam3_model_path),
        "verbose": False,
        "save": False,
        "half": half,
    }
    if device and device != "auto":
        overrides["device"] = device
    if config.sam3_imgsz:
        overrides["imgsz"] = config.sam3_imgsz

    predictor = SAM3SemanticPredictor(overrides=overrides)
    _SAM3_PREDICTOR_CACHE[cache_key] = predictor
    return predictor


def detect_with_sam3(
    image_path: str | Path,
    config: ModelConfig,
    prompts: list[str] | None = None,
) -> tuple[list[DetectionBox], float]:
    effective_config = config.model_copy(update={"sam3_prompts": normalize_prompts(prompts or config.sam3_prompts)})
    status = sam3_status(effective_config)
    if not status.available:
        raise RuntimeError(status.reason)

    device = effective_config.sam3_device
    half = bool(effective_config.sam3_half and _can_use_half(device))
    with _SAM3_LOCK:
        predictor = _get_sam3_predictor(effective_config, device, half)
        predictor.set_image(str(image_path))
        results = predictor(text=effective_config.sam3_prompts)
    boxes: list[DetectionBox] = []
    confidences: list[float] = []

    for result in results if isinstance(results, list) else [results]:
        result_boxes = getattr(result, "boxes", None)
        if result_boxes is None:
            continue
        xyxy_values = _tensor_to_list(getattr(result_boxes, "xyxy", []))
        conf_values = _tensor_to_list(getattr(result_boxes, "conf", []))
        cls_values = _tensor_to_list(getattr(result_boxes, "cls", []))
        names = getattr(result, "names", {}) or {}
        for index, xyxy in enumerate(xyxy_values):
            x1, y1, x2, y2 = [float(item) for item in xyxy]
            confidence = float(conf_values[index]) if index < len(conf_values) else effective_config.sam3_confidence
            class_id = int(cls_values[index]) if index < len(cls_values) else 0
            fallback_label = effective_config.sam3_prompts[min(class_id, len(effective_config.sam3_prompts) - 1)]
            if isinstance(names, dict):
                label = str(names.get(class_id, fallback_label))
            elif isinstance(names, list) and 0 <= class_id < len(names):
                label = str(names[class_id])
            else:
                label = str(fallback_label)
            boxes.append(
                DetectionBox(
                    x=x1,
                    y=y1,
                    width=x2 - x1,
                    height=y2 - y1,
                    confidence=round(confidence, 3),
                    label=label,
                )
            )
            confidences.append(confidence)

    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return boxes, round(avg_confidence, 3)
