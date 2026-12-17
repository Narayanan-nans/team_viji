"""Streaming CSV dataset collection."""
from __future__ import annotations

import csv
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..config import BODY_PARTS, DATA_DIR
from ..database import execute, utcnow

FIELDS = ["timestamp", "patient_id", "body_part", "exercise", "label", "ax", "ay", "az", "gx", "gy", "gz", "force", "angle", "session_id", "rx", "ry", "rz", "motion_time"]


@dataclass
class Collection:
    id: str
    patient_id: str
    body_part: str
    exercise: str
    label: str
    path: Path
    started: float = field(default_factory=time.time)
    count: int = 0
    file: object | None = None
    writer: csv.DictWriter | None = None


class DatasetService:
    def __init__(self) -> None:
        self.active: dict[str, Collection] = {}

    def start(self, patient_id: str, body_part: str, exercise: str, label: str) -> Collection:
        if body_part not in BODY_PARTS or exercise not in BODY_PARTS[body_part]:
            raise ValueError("Invalid body part or exercise")
        if label not in {"correct", "incorrect", "neutral"}:
            raise ValueError("Invalid movement label")
        identifier = f"DS-{uuid.uuid4().hex[:10].upper()}"
        folder = DATA_DIR / "datasets" / patient_id / body_part / exercise
        folder.mkdir(parents=True, exist_ok=True)
        item = Collection(identifier, patient_id, body_part, exercise, label, folder / f"{identifier}.csv")
        item.file = item.path.open("w", newline="", encoding="utf-8")
        item.writer = csv.DictWriter(item.file, fieldnames=FIELDS)
        item.writer.writeheader()
        self.active[identifier] = item
        execute("INSERT INTO datasets (id,patient_id,body_part,exercise,label,path,created_at) VALUES (?,?,?,?,?,?,?)", (identifier, patient_id, body_part, exercise, label, str(item.path), utcnow()))
        return item

    def append(self, identifier: str, sample: dict) -> None:
        item = self.active.get(identifier)
        if not item or not item.writer:
            return
        row = {key: sample.get(key, "") for key in FIELDS}
        row.update(patient_id=item.patient_id, body_part=item.body_part, exercise=item.exercise, label=item.label, session_id=identifier)
        item.writer.writerow(row)
        item.count += 1

    def stop(self, identifier: str) -> dict:
        item = self.active.pop(identifier, None)
        if not item:
            raise ValueError("Collection session is not active")
        if item.file:
            item.file.close()
        duration = time.time() - item.started
        execute("UPDATE datasets SET sample_count=?,duration=? WHERE id=?", (item.count, duration, identifier))
        return {"dataset_id": identifier, "sample_count": item.count, "duration": duration, "path": str(item.path)}


dataset_service = DatasetService()

