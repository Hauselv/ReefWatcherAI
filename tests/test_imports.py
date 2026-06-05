from pathlib import Path

from fastapi.testclient import TestClient

from aquarium_monitor.app import create_app
from aquarium_monitor.imports import safe_filename, unique_path


def test_safe_filename_removes_path_and_special_chars() -> None:
    assert safe_filename("../my fish 01.JPG") == "my_fish_01.JPG"
    assert safe_filename("...") == "upload"


def test_unique_path_avoids_overwrite(tmp_path: Path) -> None:
    first = tmp_path / "sample.jpg"
    first.write_text("existing", encoding="utf-8")

    assert unique_path(tmp_path, "sample.jpg").name == "sample_001.jpg"


def test_training_import_writes_manifest(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
camera:
  source: 0
  capture_interval_seconds: 180
  image_dir: data/images
storage:
  db_path: data/aquarium.sqlite3
analysis:
  water_roi: {x: 0, y: 0, width: 100, height: 100}
  fish_roi: {x: 0, y: 0, width: 100, height: 100}
""",
        encoding="utf-8",
    )
    client = TestClient(create_app(config_path, seed_demo=False))

    response = client.post(
        "/api/import/training-data",
        files=[
            ("images", ("fish.jpg", b"fake image bytes", "image/jpeg")),
            ("labels", ("fish.txt", b"0 0.5 0.5 0.2 0.2", "text/plain")),
        ],
        data={"note": "test batch"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["images"]) == 1
    assert len(payload["labels"]) == 1
    assert (tmp_path / "data/training/manifest.jsonl").exists()


def test_labeling_api_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
camera:
  source: 0
  capture_interval_seconds: 180
  image_dir: data/images
storage:
  db_path: data/aquarium.sqlite3
analysis:
  water_roi: {x: 0, y: 0, width: 100, height: 100}
  fish_roi: {x: 0, y: 0, width: 100, height: 100}
""",
        encoding="utf-8",
    )
    image_dir = tmp_path / "data/training/images"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "fish.jpg"
    image_path.write_bytes(b"fake image bytes")
    client = TestClient(create_app(config_path, seed_demo=False))

    images = client.get("/api/labeling/images")
    assert images.status_code == 200
    assert images.json()["images"][0]["path"] == "data/training/images/fish.jpg"

    response = client.post(
        "/api/labeling/labels",
        json={
            "image_path": "data/training/images/fish.jpg",
            "boxes": [
                {
                    "class_id": 0,
                    "label": "fish",
                    "x": 0.5,
                    "y": 0.5,
                    "width": 0.25,
                    "height": 0.2,
                }
            ],
        },
    )

    assert response.status_code == 200
    assert (tmp_path / "data/training/labels/fish.txt").read_text(encoding="utf-8").strip() == (
        "0 0.500000 0.500000 0.250000 0.200000"
    )


def test_labeling_supports_multiple_classes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
camera:
  source: 0
  capture_interval_seconds: 180
  image_dir: data/images
storage:
  db_path: data/aquarium.sqlite3
analysis:
  water_roi: {x: 0, y: 0, width: 100, height: 100}
  fish_roi: {x: 0, y: 0, width: 100, height: 100}
""",
        encoding="utf-8",
    )
    image_dir = tmp_path / "data/training/images"
    image_dir.mkdir(parents=True)
    (image_dir / "mixed.jpg").write_bytes(b"fake image bytes")
    client = TestClient(create_app(config_path, seed_demo=False))

    created = client.post("/api/labeling/classes", json={"name": "Neon Tetra"})
    assert created.status_code == 200
    assert created.json()["classes"] == [
        {"id": 0, "name": "fish"},
        {"id": 1, "name": "neon_tetra"},
    ]

    response = client.post(
        "/api/labeling/labels",
        json={
            "image_path": "data/training/images/mixed.jpg",
            "boxes": [
                {"class_id": 1, "label": "neon_tetra", "x": 0.4, "y": 0.5, "width": 0.2, "height": 0.1}
            ],
        },
    )

    assert response.status_code == 200
    assert (tmp_path / "data/training/classes.txt").read_text(encoding="utf-8").splitlines() == [
        "fish",
        "neon_tetra",
    ]
    assert (tmp_path / "data/training/labels/mixed.txt").read_text(encoding="utf-8").strip().startswith("1 ")
