from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .models import DetectionBox, Observation, Summary


SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    image_path TEXT NOT NULL,
    overlay_path TEXT,
    water_level_cm REAL,
    water_level_confidence REAL NOT NULL,
    fish_count INTEGER,
    model_confidence REAL NOT NULL,
    activity_index REAL NOT NULL,
    flags_json TEXT NOT NULL,
    boxes_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_observations_timestamp
ON observations(timestamp DESC);
"""


class ObservationStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    def add(self, observation: Observation) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO observations (
                    timestamp, image_path, overlay_path, water_level_cm,
                    water_level_confidence, fish_count, model_confidence,
                    activity_index, flags_json, boxes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    observation.timestamp.isoformat(),
                    str(observation.image_path),
                    str(observation.overlay_path) if observation.overlay_path else None,
                    observation.water_level_cm,
                    observation.water_level_confidence,
                    observation.fish_count,
                    observation.model_confidence,
                    observation.activity_index,
                    json.dumps(observation.flags),
                    json.dumps([box.model_dump() for box in observation.boxes]),
                ),
            )
            return int(cursor.lastrowid)

    def latest(self) -> Observation | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM observations ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
        return self._row_to_observation(row) if row else None

    def list_recent(self, limit: int = 100) -> list[Observation]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM observations ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_observation(row) for row in rows]

    def list_since(self, hours: int) -> list[Observation]:
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM observations WHERE timestamp >= ? ORDER BY timestamp ASC",
                (since.isoformat(),),
            ).fetchall()
        return [self._row_to_observation(row) for row in rows]

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM observations").fetchone()
        return int(row["count"])

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM observations")

    def summary(self, hours: int = 24) -> Summary:
        observations = self.list_since(hours)
        if not observations:
            return Summary(
                latest=self.latest(),
                count=0,
                water_min_cm=None,
                water_max_cm=None,
                water_avg_cm=None,
                fish_min=None,
                fish_max=None,
                fish_avg=None,
                activity_avg=None,
                flags=[],
            )

        water_values = [item.water_level_cm for item in observations if item.water_level_cm is not None]
        fish_values = [item.fish_count for item in observations if item.fish_count is not None]
        activity_values = [item.activity_index for item in observations]
        flags = sorted({flag for item in observations for flag in item.flags})
        return Summary(
            latest=observations[-1],
            count=len(observations),
            water_min_cm=min(water_values) if water_values else None,
            water_max_cm=max(water_values) if water_values else None,
            water_avg_cm=sum(water_values) / len(water_values) if water_values else None,
            fish_min=min(fish_values) if fish_values else None,
            fish_max=max(fish_values) if fish_values else None,
            fish_avg=sum(fish_values) / len(fish_values) if fish_values else None,
            activity_avg=sum(activity_values) / len(activity_values) if activity_values else None,
            flags=flags,
        )

    @staticmethod
    def _row_to_observation(row: sqlite3.Row) -> Observation:
        return Observation(
            timestamp=datetime.fromisoformat(row["timestamp"]),
            image_path=Path(row["image_path"]),
            overlay_path=Path(row["overlay_path"]) if row["overlay_path"] else None,
            water_level_cm=row["water_level_cm"],
            water_level_confidence=row["water_level_confidence"],
            fish_count=row["fish_count"],
            model_confidence=row["model_confidence"],
            activity_index=row["activity_index"],
            flags=json.loads(row["flags_json"]),
            boxes=[DetectionBox.model_validate(item) for item in json.loads(row["boxes_json"])],
        )

