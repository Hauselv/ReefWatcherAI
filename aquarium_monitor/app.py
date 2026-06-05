from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .capture import capture_frame
from .config import AppConfig, load_config
from .demo import seed_demo_data
from .imports import (
    IMAGE_EXTENSIONS,
    LABEL_EXTENSIONS,
    TestImageImportResult,
    TrainingImportResult,
    append_training_manifest,
    save_upload,
)
from .labeling import (
    ClassCreateRequest,
    ClassListResponse,
    LabelPayload,
    LabelResponse,
    add_class,
    data_url,
    ensure_data_path,
    label_path_for_image,
    list_label_images,
    load_classes,
    parse_yolo_label,
    write_yolo_label,
)
from .models import Observation, ReportOutput, Summary
from .monitor import CaptureMonitor
from .reporting import build_report_input, render_llm_report
from .sam3 import detect_with_sam3, normalize_prompts, sam3_status
from .storage import ObservationStore
from .vision import analyze_image, draw_overlay, filter_detection_boxes


ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"


class AnalyzePathRequest(BaseModel):
    path: str
    sam3_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    sam3_prompts: list[str] | None = None


class Sam3PreviewRequest(BaseModel):
    image_path: Path
    prompts: list[str] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    save_overlay: bool = True


def create_app(config_path: str | Path = "config.yaml", seed_demo: bool = True) -> FastAPI:
    config = load_config(config_path)
    store = ObservationStore(config.storage.db_path)
    if seed_demo:
        seed_demo_data(config, store)

    app = FastAPI(title="Aquarium Monitoring V1")
    app.state.config = config
    app.state.store = store
    app.state.monitor = CaptureMonitor(config, store)

    Path("data").mkdir(parents=True, exist_ok=True)
    Path(config.camera.image_dir).mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/media", StaticFiles(directory=Path(config.camera.image_dir)), name="media")
    app.mount("/data", StaticFiles(directory=Path("data")), name="data")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    def get_config() -> dict:
        return config.model_dump(mode="json")

    @app.get("/api/sam3/status")
    def get_sam3_status() -> dict:
        return sam3_status(config.model).to_dict()

    @app.post("/api/sam3/preview")
    def sam3_preview(request: Sam3PreviewRequest) -> dict:
        try:
            image_path = ensure_data_path(request.image_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not image_path.exists():
            raise HTTPException(status_code=404, detail="Image does not exist")

        prompts = normalize_prompts(request.prompts or config.model.sam3_prompts)
        minimum_confidence = request.confidence if request.confidence is not None else config.model.sam3_confidence
        preview_model_config = config.model.model_copy(
            update={
                "sam3_enabled": True,
                "sam3_prompts": prompts,
            }
        )
        status = sam3_status(preview_model_config)
        if not status.available:
            raise HTTPException(status_code=409, detail=status.to_dict())

        try:
            boxes, confidence = detect_with_sam3(image_path, preview_model_config, prompts)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"SAM3 preview failed: {exc}") from exc
        boxes, filtered_confidence = filter_detection_boxes(boxes, minimum_confidence)
        confidence = filtered_confidence if filtered_confidence is not None else confidence

        overlay_path: Path | None = None
        if request.save_overlay:
            image = cv2.imread(str(image_path))
            if image is None:
                raise HTTPException(status_code=400, detail="Image could not be read by OpenCV")
            overlay_path = Path("data/sam3_previews") / f"{image_path.stem}_sam3_{uuid4().hex[:8]}{image_path.suffix}"
            draw_overlay(image, boxes, None, overlay_path)

        return {
            "image_path": image_path.as_posix(),
            "image_url": data_url(image_path),
            "overlay_path": overlay_path.as_posix() if overlay_path else None,
            "overlay_url": data_url(overlay_path) if overlay_path else None,
            "prompts": prompts,
            "boxes": [box.model_dump(mode="json") for box in boxes],
            "fish_count": len(boxes),
            "model_confidence": confidence,
            "confidence_threshold": minimum_confidence,
            "status": status.to_dict(),
        }

    @app.get("/api/observations", response_model=list[Observation])
    def observations(limit: int = Query(default=100, ge=1, le=1000)) -> list[Observation]:
        return store.list_recent(limit)

    @app.get("/api/summary", response_model=Summary)
    def summary(hours: int = Query(default=24, ge=1, le=720)) -> Summary:
        return store.summary(hours)

    @app.get("/api/status")
    def status(hours: int = Query(default=24, ge=1, le=720)) -> dict:
        return {
            "summary": store.summary(hours).model_dump(mode="json"),
            "observations": [item.model_dump(mode="json") for item in store.list_since(hours)],
        }

    @app.post("/api/analyze-path", response_model=Observation)
    def analyze_path(request: AnalyzePathRequest) -> Observation:
        try:
            image_path = ensure_data_path(request.path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not image_path.exists():
            raise HTTPException(status_code=404, detail="Image path does not exist")
        latest = store.latest()
        model_config = config.model
        if request.sam3_prompts:
            model_config = model_config.model_copy(update={"sam3_prompts": normalize_prompts(request.sam3_prompts)})
        observation = analyze_image(
            image_path,
            config.analysis,
            model_config,
            previous_image_path=latest.image_path if latest else None,
            minimum_confidence=request.sam3_confidence,
        )
        store.add(observation)
        return observation

    @app.post("/api/capture-now", response_model=Observation)
    def capture_now() -> Observation:
        image_path = capture_frame(config.camera)
        latest = store.latest()
        observation = analyze_image(
            image_path,
            config.analysis,
            config.model,
            previous_image_path=latest.image_path if latest else None,
        )
        store.add(observation)
        return observation

    @app.get("/api/monitor/status")
    def monitor_status() -> dict:
        return app.state.monitor.status()

    @app.post("/api/monitor/start")
    def monitor_start() -> dict:
        app.state.monitor.start()
        return app.state.monitor.status()

    @app.post("/api/monitor/stop")
    def monitor_stop() -> dict:
        app.state.monitor.stop()
        return app.state.monitor.status()

    @app.post("/api/import/test-images", response_model=TestImageImportResult)
    def import_test_images(
        files: list[UploadFile] = File(...),
        analyze: bool = Form(default=True),
    ) -> TestImageImportResult:
        result = TestImageImportResult()
        import_dir = Path("data/imports/test_images")
        latest = store.latest()
        previous_path = latest.image_path if latest else None

        for upload in files:
            imported = save_upload(upload, import_dir, IMAGE_EXTENSIONS)
            if imported is None:
                result.skipped.append(f"{upload.filename}: unsupported image extension")
                continue
            result.imported.append(imported)
            if analyze:
                observation = analyze_image(
                    imported.stored_path,
                    config.analysis,
                    config.model,
                    previous_image_path=previous_path,
                )
                observation_id = store.add(observation)
                previous_path = observation.image_path
                result.observation_ids.append(observation_id)

        result.analyzed_count = len(result.observation_ids)
        return result

    @app.post("/api/import/training-data", response_model=TrainingImportResult)
    def import_training_data(
        images: list[UploadFile] = File(default=[]),
        labels: list[UploadFile] = File(default=[]),
        note: str | None = Form(default=None),
    ) -> TrainingImportResult:
        manifest_path = Path("data/training/manifest.jsonl")
        result = TrainingImportResult(manifest_path=manifest_path)

        for upload in images:
            imported = save_upload(upload, Path("data/training/images"), IMAGE_EXTENSIONS)
            if imported is None:
                result.skipped.append(f"{upload.filename}: unsupported image extension")
            else:
                result.images.append(imported)

        for upload in labels:
            imported = save_upload(upload, Path("data/training/labels"), LABEL_EXTENSIONS)
            if imported is None:
                result.skipped.append(f"{upload.filename}: unsupported label extension")
            else:
                result.labels.append(imported)

        append_training_manifest(manifest_path, result, note)
        return result

    @app.get("/api/labeling/images")
    def labeling_images() -> dict:
        return {"images": [image.model_dump(mode="json") for image in list_label_images()]}

    @app.get("/api/images")
    def available_images() -> dict:
        return {"images": [image.model_dump(mode="json") for image in list_label_images()]}

    @app.get("/api/labeling/classes", response_model=ClassListResponse)
    def labeling_classes() -> ClassListResponse:
        return ClassListResponse(classes=load_classes())

    @app.post("/api/labeling/classes", response_model=ClassListResponse)
    def create_labeling_class(request: ClassCreateRequest) -> ClassListResponse:
        try:
            add_class(request.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ClassListResponse(classes=load_classes())

    @app.get("/api/labeling/labels", response_model=LabelResponse)
    def labeling_labels(image_path: str = Query(...)) -> LabelResponse:
        try:
            image = ensure_data_path(image_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not image.exists():
            raise HTTPException(status_code=404, detail="Image does not exist")
        label_path = label_path_for_image(image)
        return LabelResponse(
            image_path=image.as_posix(),
            label_path=label_path.as_posix(),
            boxes=parse_yolo_label(label_path),
        )

    @app.post("/api/labeling/labels", response_model=LabelResponse)
    def save_labeling_labels(payload: LabelPayload) -> LabelResponse:
        try:
            image = ensure_data_path(payload.image_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not image.exists():
            raise HTTPException(status_code=404, detail="Image does not exist")
        label_path = label_path_for_image(image)
        write_yolo_label(label_path, payload.boxes)
        return LabelResponse(image_path=image.as_posix(), label_path=label_path.as_posix(), boxes=payload.boxes)

    @app.post("/api/demo/reset")
    def reset_demo() -> dict:
        store.clear()
        seed_demo_data(config, store)
        return {"ok": True, "count": store.count()}

    @app.get("/api/report", response_model=ReportOutput)
    def report(hours: int = Query(default=24, ge=1, le=720)) -> ReportOutput:
        summary_data = store.summary(hours)
        report_input = build_report_input(summary_data, store.list_since(hours), hours)
        return render_llm_report(report_input, config.reporting)

    return app


class LazyApp:
    def __init__(self) -> None:
        self._app: FastAPI | None = None

    async def __call__(self, scope, receive, send) -> None:
        if self._app is None:
            self._app = create_app(seed_demo=False)
        await self._app(scope, receive, send)


app = LazyApp()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the aquarium monitoring dashboard.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--no-demo", action="store_true", help="Do not seed demo observations.")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(create_app(args.config, seed_demo=not args.no_demo), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
