"""Small, explicit SQLite data access layer."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from .config import DATABASE_PATH, ensure_directories

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, notes TEXT DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
 id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, body_part TEXT NOT NULL, exercise TEXT NOT NULL,
 label TEXT NOT NULL, path TEXT NOT NULL, sample_count INTEGER DEFAULT 0, duration REAL DEFAULT 0,
 status TEXT DEFAULT 'active', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
 id TEXT PRIMARY KEY, patient_id TEXT, body_part TEXT NOT NULL, exercise TEXT NOT NULL,
 algorithm TEXT NOT NULL, feature_version TEXT NOT NULL, path TEXT NOT NULL, metrics TEXT NOT NULL,
 base_model_id TEXT, calibration_id TEXT, status TEXT DEFAULT 'active', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calibrations (
 id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, body_part TEXT NOT NULL, exercise TEXT NOT NULL,
 base_model_id TEXT, stage TEXT NOT NULL, path TEXT NOT NULL, metrics TEXT DEFAULT '{}',
 status TEXT DEFAULT 'recording', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
 id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, body_part TEXT NOT NULL, exercise TEXT NOT NULL,
 model_id TEXT, start_time TEXT NOT NULL, end_time TEXT, total_repetitions INTEGER DEFAULT 0,
 correct_repetitions INTEGER DEFAULT 0, incorrect_repetitions INTEGER DEFAULT 0,
 average_angle REAL DEFAULT 0, maximum_angle REAL DEFAULT 0, minimum_angle REAL DEFAULT 0,
 average_force REAL DEFAULT 0, maximum_force REAL DEFAULT 0, reliability REAL DEFAULT 0,
 sensor_quality REAL DEFAULT 100, prediction_confidence REAL DEFAULT 0, data_completeness REAL DEFAULT 100
);
CREATE TABLE IF NOT EXISTS session_metrics (
 id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, timestamp TEXT NOT NULL,
 angle REAL, force REAL, status TEXT, confidence REAL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    ensure_directories()
    conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connection() as conn:
        conn.executescript(SCHEMA)


def rows(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with connection() as conn:
        result = [dict(row) for row in conn.execute(sql, params).fetchall()]
    for row in result:
        if "metrics" in row and isinstance(row["metrics"], str):
            try:
                row["metrics"] = json.loads(row["metrics"])
            except json.JSONDecodeError:
                pass
    return result


def execute(sql: str, params: tuple[Any, ...] = ()) -> None:
    with connection() as conn:
        conn.execute(sql, params)

