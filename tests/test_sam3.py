from pathlib import Path

from fastapi.testclient import TestClient

from aquarium_monitor.app import create_app


def write_config(path: Path) -> None:
    path.write_text(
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
model:
  sam3_enabled: true
  sam3_model_path: models/sam3.pt
  sam3_prompts:
    - fish
""",
        encoding="utf-8",
    )


def test_sam3_status_reports_missing_model_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    write_config(config_path)
    client = TestClient(create_app(config_path, seed_demo=False))

    response = client.get("/api/sam3/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["enabled"] is True
    assert payload["available"] is False
    assert payload["model_path"] == "models/sam3.pt"


def test_sam3_preview_returns_setup_conflict_without_weights(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    write_config(config_path)
    image_dir = tmp_path / "data/training/images"
    image_dir.mkdir(parents=True)
    (image_dir / "fish.jpg").write_bytes(b"not a real image")
    client = TestClient(create_app(config_path, seed_demo=False))

    response = client.post(
        "/api/sam3/preview",
        json={
            "image_path": "data/training/images/fish.jpg",
            "prompts": ["neon tetra", "guppy"],
        },
    )

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["enabled"] is True
    assert detail["available"] is False
    assert detail["prompts"] == ["neon tetra", "guppy"]
