"""Generate registered correct/incorrect datasets for a hardware-free demo."""
from __future__ import annotations

import argparse
import time

from backend.config import SAMPLE_RATE, ensure_directories
from backend.database import execute, init_db, rows, utcnow
from backend.services.dataset_service import dataset_service
from backend.services.simulation import sensor_sample


def generate(seconds_per_label: int = 6) -> list[str]:
    ensure_directories(); init_db()
    patient_id = "PAT-DEMO001"
    if not rows("SELECT id FROM patients WHERE id=?", (patient_id,)):
        execute("INSERT INTO patients (id,name,notes,created_at) VALUES (?,?,?,?)", (patient_id, "Demo Patient", "Non-sensitive synthetic profile", utcnow()))
    created = []
    for body_part, exercise in (("shoulder", "flexion"), ("elbow", "flexion"), ("knee", "flexion")):
        for label in ("correct", "incorrect"):
            item = dataset_service.start(patient_id, body_part, exercise, label)
            for index in range(seconds_per_label * SAMPLE_RATE):
                dataset_service.append(item.id, sensor_sample(index / SAMPLE_RATE, label, SAMPLE_RATE))
            dataset_service.stop(item.id); created.append(item.id)
    return created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--seconds", type=int, default=6)
    args = parser.parse_args(); print("Generated:", ", ".join(generate(args.seconds)))

