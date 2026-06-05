from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .config import AnalysisConfig, ModelConfig, Rect
from .models import DetectionBox, Observation
from .sam3 import detect_with_sam3, sam3_status


_DETECTOR_LOCK = threading.Lock()
_DETECTOR_CACHE: dict[tuple[str, str, float], FishDetector] = {}


def crop_rect(image: np.ndarray, rect: Rect) -> np.ndarray:
    height, width = image.shape[:2]
    x1 = min(rect.x, width)
    y1 = min(rect.y, height)
    x2 = min(rect.x + rect.width, width)
    y2 = min(rect.y + rect.height, height)
    return image[y1:y2, x1:x2]


def detect_waterline(image: np.ndarray, config: AnalysisConfig) -> tuple[float | None, float, int | None]:
    roi = crop_rect(image, config.water_roi)
    if roi.size == 0:
        return None, 0.0, None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    horizontal_response = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    row_scores = horizontal_response.mean(axis=1)
    if len(row_scores) < 5:
        return None, 0.0, None

    smooth = np.convolve(row_scores, np.ones(9) / 9, mode="same")
    row_index = int(np.argmax(smooth))
    peak = float(smooth[row_index])
    baseline = float(np.median(smooth)) + 1e-6
    confidence = max(0.0, min(1.0, (peak - baseline) / (peak + baseline)))
    if confidence < 0.08:
        return None, confidence, None

    pct_full = 1.0 - (row_index / max(1, config.water_roi.height - 1))
    cal = config.calibration
    level_cm = cal.min_level_cm + pct_full * (cal.max_level_cm - cal.min_level_cm)
    absolute_y = config.water_roi.y + row_index
    return round(float(level_cm), 2), round(confidence, 3), absolute_y


class FishDetector:
    def detect(self, image: np.ndarray) -> tuple[list[DetectionBox], float]:
        raise NotImplementedError


class YoloFishDetector(FishDetector):
    def __init__(self, config: ModelConfig) -> None:
        if not config.yolo_model_path:
            raise ValueError("YOLO model path is not configured")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the 'yolo' extra to use YOLO fish detection") from exc
        self.model = YOLO(str(config.yolo_model_path))
        self.confidence = config.yolo_confidence
        self.class_names = {name.lower() for name in config.yolo_classes}

    def detect(self, image: np.ndarray) -> tuple[list[DetectionBox], float]:
        result = self.model.predict(image, conf=self.confidence, verbose=False)[0]
        names = result.names or {}
        boxes: list[DetectionBox] = []
        confidences: list[float] = []
        for item in result.boxes:
            cls_id = int(item.cls[0])
            label = str(names.get(cls_id, "fish")).lower()
            if self.class_names and label not in self.class_names:
                continue
            x1, y1, x2, y2 = [float(value) for value in item.xyxy[0]]
            confidence = float(item.conf[0])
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


class YoloWorldFishDetector(FishDetector):
    def __init__(self, config: ModelConfig) -> None:
        try:
            from ultralytics import YOLOWorld
        except ImportError as exc:
            raise RuntimeError("Install the 'sam3' or 'yolo' extra to use YOLO-World detection") from exc

        self.model = YOLOWorld(str(config.yolo_world_model_path))
        self.prompts = [prompt.strip() for prompt in config.yolo_world_prompts if prompt.strip()]
        if not self.prompts:
            self.prompts = ["fish"]
        self.model.set_classes(self.prompts)
        self.confidence = config.yolo_world_confidence
        self.device = config.yolo_world_device
        self.imgsz = config.yolo_world_imgsz

    def detect(self, image: np.ndarray) -> tuple[list[DetectionBox], float]:
        kwargs = {
            "conf": self.confidence,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device
        if self.imgsz:
            kwargs["imgsz"] = self.imgsz
        result = self.model.predict(image, **kwargs)[0]
        names = result.names or {}
        boxes: list[DetectionBox] = []
        confidences: list[float] = []
        for item in result.boxes:
            cls_id = int(item.cls[0])
            label = str(names.get(cls_id, self.prompts[min(cls_id, len(self.prompts) - 1)])).lower()
            x1, y1, x2, y2 = [float(value) for value in item.xyxy[0]]
            confidence = float(item.conf[0])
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


class HeuristicFishDetector(FishDetector):
    def __init__(self, roi: Rect) -> None:
        self.roi = roi

    def detect(self, image: np.ndarray) -> tuple[list[DetectionBox], float]:
        roi = crop_rect(image, self.roi)
        if roi.size == 0:
            return [], 0.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 40, 120)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[DetectionBox] = []
        roi_area = max(1, self.roi.width * self.roi.height)
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            area = width * height
            aspect = width / max(1, height)
            if area < roi_area * 0.0008 or area > roi_area * 0.08:
                continue
            if aspect < 0.45 or aspect > 5.5:
                continue
            boxes.append(
                DetectionBox(
                    x=float(self.roi.x + x),
                    y=float(self.roi.y + y),
                    width=float(width),
                    height=float(height),
                    confidence=0.32,
                    label="fish-like",
                )
            )

        boxes = sorted(boxes, key=lambda box: box.width * box.height, reverse=True)[:25]
        confidence = 0.25 if boxes else 0.0
        return boxes, confidence


def build_fish_detector(analysis: AnalysisConfig, model: ModelConfig) -> FishDetector:
    if model.yolo_world_enabled:
        model_key = f"yolo-world:{model.yolo_world_model_path}:{','.join(model.yolo_world_prompts)}"
    else:
        model_key = str(model.yolo_model_path) if model.yolo_model_path else "heuristic"
    roi_key = f"{analysis.fish_roi.x},{analysis.fish_roi.y},{analysis.fish_roi.width},{analysis.fish_roi.height}"
    confidence = model.yolo_world_confidence if model.yolo_world_enabled else model.yolo_confidence
    cache_key = (model_key, roi_key, confidence)
    with _DETECTOR_LOCK:
        detector = _DETECTOR_CACHE.get(cache_key)
        if detector is not None:
            return detector
        if model.yolo_world_enabled:
            detector = YoloWorldFishDetector(model)
        elif model.yolo_model_path and Path(model.yolo_model_path).exists():
            detector = YoloFishDetector(model)
        else:
            detector = HeuristicFishDetector(analysis.fish_roi)
        _DETECTOR_CACHE[cache_key] = detector
        return detector


def filter_detection_boxes(
    boxes: list[DetectionBox],
    minimum_confidence: float | None,
) -> tuple[list[DetectionBox], float | None]:
    if minimum_confidence is None:
        return boxes, None
    filtered = [box for box in boxes if box.confidence >= minimum_confidence]
    confidence = sum(box.confidence for box in filtered) / len(filtered) if filtered else 0.0
    return filtered, round(confidence, 3)


def calculate_activity_index(current: np.ndarray, previous: np.ndarray | None, roi: Rect) -> float:
    if previous is None or previous.size == 0:
        return 0.0
    current_roi = crop_rect(current, roi)
    previous_roi = crop_rect(previous, roi)
    if current_roi.shape != previous_roi.shape or current_roi.size == 0:
        return 0.0
    current_gray = cv2.cvtColor(current_roi, cv2.COLOR_BGR2GRAY)
    previous_gray = cv2.cvtColor(previous_roi, cv2.COLOR_BGR2GRAY)
    delta = cv2.absdiff(current_gray, previous_gray)
    _, motion = cv2.threshold(delta, 22, 255, cv2.THRESH_BINARY)
    return round(float(np.count_nonzero(motion) / motion.size), 4)


def evaluate_flags(observation: Observation, config: AnalysisConfig) -> list[str]:
    thresholds = config.thresholds
    flags: list[str] = []
    if observation.water_level_cm is None:
        flags.append("water_level_unknown")
    elif observation.water_level_cm < thresholds.min_water_level_cm:
        flags.append("water_level_low")
    elif observation.water_level_cm > thresholds.max_water_level_cm:
        flags.append("water_level_high")

    if observation.fish_count is None:
        flags.append("fish_count_unknown")
    elif observation.fish_count < thresholds.min_fish_count:
        flags.append("fish_count_low")

    if observation.activity_index > thresholds.max_activity_index:
        flags.append("activity_high")
    elif observation.activity_index > 0 and observation.activity_index < thresholds.low_activity_index:
        flags.append("activity_low")
    return flags


def draw_overlay(
    image: np.ndarray,
    boxes: list[DetectionBox],
    waterline_y: int | None,
    output_path: Path,
) -> Path:
    overlay = image.copy()
    if waterline_y is not None:
        cv2.line(overlay, (0, waterline_y), (overlay.shape[1], waterline_y), (0, 132, 144), 3)
    for box in boxes:
        p1 = (int(box.x), int(box.y))
        p2 = (int(box.x + box.width), int(box.y + box.height))
        cv2.rectangle(overlay, p1, p2, (38, 91, 190), 2)
        cv2.putText(
            overlay,
            f"{box.label} {box.confidence:.2f}",
            (p1[0], max(16, p1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (38, 91, 190),
            2,
            cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise RuntimeError(f"Could not write overlay image: {output_path}")
    return output_path


def analyze_image(
    image_path: str | Path,
    analysis_config: AnalysisConfig,
    model_config: ModelConfig,
    previous_image_path: str | Path | None = None,
    minimum_confidence: float | None = None,
) -> Observation:
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    previous = cv2.imread(str(previous_image_path)) if previous_image_path else None
    water_level, water_confidence, waterline_y = detect_waterline(image, analysis_config)
    sam3 = sam3_status(model_config)
    sam3_error: str | None = None
    if sam3.available:
        try:
            boxes, model_confidence = detect_with_sam3(image_path, model_config)
        except Exception as exc:
            sam3_error = str(exc)
            detector = build_fish_detector(analysis_config, model_config)
            boxes, model_confidence = detector.detect(image)
    else:
        detector = build_fish_detector(analysis_config, model_config)
        boxes, model_confidence = detector.detect(image)
    boxes, filtered_confidence = filter_detection_boxes(boxes, minimum_confidence)
    if filtered_confidence is not None:
        model_confidence = filtered_confidence
    activity_index = calculate_activity_index(image, previous, analysis_config.fish_roi)
    overlay_path = image_path.with_name(f"{image_path.stem}_overlay{image_path.suffix}")

    observation = Observation(
        image_path=image_path,
        overlay_path=draw_overlay(image, boxes, waterline_y, overlay_path),
        water_level_cm=water_level,
        water_level_confidence=water_confidence,
        fish_count=len(boxes),
        model_confidence=model_confidence,
        activity_index=activity_index,
        boxes=boxes,
    )
    observation.flags = evaluate_flags(observation, analysis_config)
    if model_config.sam3_enabled and not sam3.available:
        observation.flags.append("sam3_unavailable")
    elif sam3_error:
        observation.flags.append("sam3_failed")
    return observation
