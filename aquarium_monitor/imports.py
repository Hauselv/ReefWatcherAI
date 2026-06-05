from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile
from pydantic import BaseModel, Field


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_EXTENSIONS = {".txt", ".json", ".yaml", ".yml", ".xml", ".csv"}


class ImportedFile(BaseModel):
    original_name: str
    stored_path: Path
    size_bytes: int


class TestImageImportResult(BaseModel):
    imported: list[ImportedFile] = Field(default_factory=list)
    analyzed_count: int = 0
    observation_ids: list[int] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


class TrainingImportResult(BaseModel):
    images: list[ImportedFile] = Field(default_factory=list)
    labels: list[ImportedFile] = Field(default_factory=list)
    manifest_path: Path
    skipped: list[str] = Field(default_factory=list)


def safe_filename(filename: str) -> str:
    candidate = Path(filename or "upload").name
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._")
    return candidate or "upload"


def unique_path(directory: Path, filename: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    suffix = Path(filename).suffix.lower()
    candidate = directory / f"{stem}{suffix}"
    index = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{index:03}{suffix}"
        index += 1
    return candidate


def save_upload(upload: UploadFile, directory: Path, allowed_extensions: set[str]) -> ImportedFile | None:
    filename = safe_filename(upload.filename or "upload")
    suffix = Path(filename).suffix.lower()
    if suffix not in allowed_extensions:
        return None

    output_path = unique_path(directory, filename)
    with output_path.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)

    return ImportedFile(
        original_name=upload.filename or filename,
        stored_path=output_path,
        size_bytes=output_path.stat().st_size,
    )


def append_training_manifest(manifest_path: Path, result: TrainingImportResult, note: str | None) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    image_by_stem = {item.stored_path.stem: item for item in result.images}
    label_by_stem = {item.stored_path.stem: item for item in result.labels}
    all_stems = sorted(set(image_by_stem) | set(label_by_stem))
    timestamp = datetime.now(timezone.utc).isoformat()

    with manifest_path.open("a", encoding="utf-8") as handle:
        for stem in all_stems:
            record = {
                "timestamp": timestamp,
                "stem": stem,
                "image_path": str(image_by_stem[stem].stored_path) if stem in image_by_stem else None,
                "label_path": str(label_by_stem[stem].stored_path) if stem in label_by_stem else None,
                "note": note or "",
            }
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

