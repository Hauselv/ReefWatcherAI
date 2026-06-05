from pathlib import Path

from aquarium_monitor.models import Observation
from aquarium_monitor.reporting import build_report_input, render_rule_based_report
from aquarium_monitor.storage import ObservationStore


def test_storage_roundtrip_and_summary(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path / "aquarium.sqlite3")
    store.add(
        Observation(
            image_path=tmp_path / "one.jpg",
            water_level_cm=37.5,
            water_level_confidence=0.8,
            fish_count=3,
            model_confidence=0.7,
            activity_index=0.12,
            flags=[],
        )
    )

    latest = store.latest()
    summary = store.summary(24)

    assert latest is not None
    assert latest.water_level_cm == 37.5
    assert summary.count == 1
    assert summary.water_avg_cm == 37.5


def test_rule_based_report_does_not_invent_warnings(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path / "aquarium.sqlite3")
    store.add(
        Observation(
            image_path=tmp_path / "one.jpg",
            water_level_cm=38.0,
            water_level_confidence=0.8,
            fish_count=4,
            model_confidence=0.7,
            activity_index=0.08,
            flags=[],
        )
    )
    summary = store.summary(24)
    report_input = build_report_input(summary, store.list_since(24), 24)
    report = render_rule_based_report(report_input)

    assert report.status == "ok"
    assert report.warnings == []
    assert "Alles ok" in report.headline

