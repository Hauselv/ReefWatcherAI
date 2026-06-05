from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

import json
import re

from pydantic import BaseModel, Field

from .imports import IMAGE_EXTENSIONS


DATA_ROOT = Path("data")
IMAGE_DIRS = [
    Path("data/training/images"),
    Path("data/imports/test_images"),
    Path("data/images"),
]
LABEL_DIR = Path("data/training/labels")
CLASS_JSON_PATH = Path("data/training/classes.json")
CLASS_TXT_PATH = Path("data/training/classes.txt")
_LABEL_LOCK = threading.Lock()


class LabelBox(BaseModel):
    class_id: int = 0
    label: str = "fish"
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)


class LabelImage(BaseModel):
    path: str
    url: str
    source: str
    label_path: str
    labeled: bool
    box_count: int


class LabelPayload(BaseModel):
    image_path: Path
    boxes: list[LabelBox] = Field(default_factory=list)


class LabelResponse(BaseModel):
    image_path: str
    label_path: str
    boxes: list[LabelBox]


class LabelClass(BaseModel):
    id: int
    name: str


class ClassCreateRequest(BaseModel):
    name: str


class ClassListResponse(BaseModel):
    classes: list[LabelClass]


def normalize_class_name(name: str) -> str:
    cleaned = re.sub(r"\s+", "_", name.strip().lower())
    cleaned = re.sub(r"[^a-z0-9_-]+", "", cleaned)
    if not cleaned:
        raise ValueError("Class name must not be empty")
    return cleaned


def load_classes() -> list[LabelClass]:
    if CLASS_JSON_PATH.exists():
        data = json.loads(CLASS_JSON_PATH.read_text(encoding="utf-8"))
        return [LabelClass.model_validate(item) for item in data]
    if CLASS_TXT_PATH.exists():
        names = [line.strip() for line in CLASS_TXT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        classes = [LabelClass(id=index, name=normalize_class_name(name)) for index, name in enumerate(names)]
        save_classes(classes)
        return classes
    classes = [LabelClass(id=0, name="fish")]
    save_classes(classes)
    return classes


def save_classes(classes: list[LabelClass]) -> None:
    CLASS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    classes = sorted(classes, key=lambda item: item.id)
    atomic_write_text(
        CLASS_JSON_PATH,
        json.dumps([item.model_dump() for item in classes], indent=2, ensure_ascii=True) + "\n",
    )
    atomic_write_text(CLASS_TXT_PATH, "\n".join(item.name for item in classes) + "\n")


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, encoding="utf-8") as handle:
        handle.write(content)
        temp_name = handle.name
    os.replace(temp_name, path)


def add_class(name: str) -> LabelClass:
    class_name = normalize_class_name(name)
    classes = load_classes()
    for item in classes:
        if item.name == class_name:
            return item
    next_id = max((item.id for item in classes), default=-1) + 1
    created = LabelClass(id=next_id, name=class_name)
    classes.append(created)
    save_classes(classes)
    return created


def class_name_for_id(class_id: int) -> str:
    for item in load_classes():
        if item.id == class_id:
            return item.name
    return f"class_{class_id}"


def data_url(path: Path) -> str:
    normalized = path.as_posix()
    if normalized.startswith("data/"):
        return f"/data/{normalized.removeprefix('data/')}"
    return f"/data/{path.name}"


def ensure_data_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        candidate = candidate.resolve()
        data_root = DATA_ROOT.resolve()
        if data_root not in candidate.parents and candidate != data_root:
            raise ValueError("Path must stay inside data")
        return candidate
    normalized = Path(*candidate.parts)
    if ".." in normalized.parts:
        raise ValueError("Path must not contain parent traversal")
    if not normalized.as_posix().startswith("data/"):
        raise ValueError("Path must be below data")
    return normalized


def label_path_for_image(image_path: Path) -> Path:
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    normalized = image_path.as_posix()
    if normalized.startswith("data/training/images/"):
        return LABEL_DIR / f"{image_path.stem}.txt"
    if normalized.startswith("data/imports/test_images/"):
        return LABEL_DIR / f"test__{image_path.stem}.txt"
    if normalized.startswith("data/images/"):
        return LABEL_DIR / f"observation__{image_path.stem}.txt"
    return LABEL_DIR / f"{image_path.stem}.txt"


def source_for_image(image_path: Path) -> str:
    normalized = image_path.as_posix()
    if normalized.startswith("data/training/images/"):
        return "YOLO"
    if normalized.startswith("data/imports/test_images/"):
        return "Testbild"
    if normalized.startswith("data/images/"):
        return "Demo"
    return "Bild"


def parse_yolo_label(label_path: Path) -> list[LabelBox]:
    if not label_path.exists():
        return []
    boxes: list[LabelBox] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            class_id, x, y, width, height = parts
            parsed_class_id = int(class_id)
            boxes.append(
                LabelBox(
                    class_id=parsed_class_id,
                    label=class_name_for_id(parsed_class_id),
                    x=float(x),
                    y=float(y),
                    width=float(width),
                    height=float(height),
                )
            )
        except (TypeError, ValueError):
            continue
    return boxes


def write_yolo_label(label_path: Path, boxes: list[LabelBox]) -> None:
    with _LABEL_LOCK:
        class_names = {item.id: item.name for item in load_classes()}
        lines = [
            f"{box.class_id} {box.x:.6f} {box.y:.6f} {box.width:.6f} {box.height:.6f}"
            for box in boxes
            if box.class_id in class_names
        ]
        atomic_write_text(label_path, "\n".join(lines) + ("\n" if lines else ""))


def list_label_images() -> list[LabelImage]:
    images: list[LabelImage] = []
    seen: set[str] = set()
    for directory in IMAGE_DIRS:
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            key = path.as_posix()
            if key in seen or path.stem.endswith("_overlay"):
                continue
            seen.add(key)
            label_path = label_path_for_image(path)
            boxes = parse_yolo_label(label_path)
            images.append(
                LabelImage(
                    path=path.as_posix(),
                    url=data_url(path),
                    source=source_for_image(path),
                    label_path=label_path.as_posix(),
                    labeled=label_path.exists(),
                    box_count=len(boxes),
                )
            )
    return images
