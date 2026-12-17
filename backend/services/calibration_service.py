"""Two-stage, doctor-confirmed calibration storage."""
from __future__ import annotations

import csv
import json
import statistics
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from ..config import DATA_DIR, SAMPLE_RATE
from ..database import execute, rows, utcnow
from ..ml.features import FEATURE_VERSION
from ..ml.model_registry import load_model, register_model
from ..ml.trainer import train_random_forest


@dataclass
class Calibration:
    id: str
    patient_id: str
    body_part: str
    exercise: str
    base_model_id: str | None
    stage: str
    path: Path
    samples: list[dict] = field(default_factory=list)


class CalibrationService:
    def __init__(self) -> None:
        self.active: dict[str, Calibration] = {}

    def start(self, patient_id: str, body_part: str, exercise: str, base_model_id: str | None, stage: str) -> Calibration:
        if stage not in {"neutral", "movement"}:
            raise ValueError("Calibration stage must be neutral or movement")
        identifier = f"CAL-{uuid.uuid4().hex[:10].upper()}"
        path = DATA_DIR / "calibrations" / f"{identifier}.csv"
        item = Calibration(identifier, patient_id, body_part, exercise, base_model_id, stage, path)
        self.active[identifier] = item
        execute("INSERT INTO calibrations (id,patient_id,body_part,exercise,base_model_id,stage,path,created_at) VALUES (?,?,?,?,?,?,?,?)", (identifier, patient_id, body_part, exercise, base_model_id, stage, str(path), utcnow()))
        return item

    def append(self, identifier: str, sample: dict) -> None:
        if identifier in self.active:
            self.active[identifier].samples.append(sample.copy())

    def stop(self, identifier: str) -> dict:
        item = self.active.get(identifier)
        if not item or not item.samples:
            raise ValueError("No calibration samples captured")
        pd.DataFrame(item.samples).to_csv(item.path, index=False)
        angles = [float(x.get("angle", 0)) for x in item.samples]
        speeds = [abs(float(x.get("speed", 0))) for x in item.samples]
        metrics = {"baseline_angle": statistics.fmean(angles), "minimum_angle": min(angles), "maximum_angle": max(angles), "range_of_motion": max(angles) - min(angles), "average_speed": statistics.fmean(speeds), "sample_count": len(angles)}
        execute("UPDATE calibrations SET metrics=?,status='review' WHERE id=?", (json.dumps(metrics), identifier))
        return {"calibration_id": identifier, "stage": item.stage, "metrics": metrics, "status": "review"}

    def finalize(self, identifier: str, accepted: bool) -> dict:
        item = self.active.pop(identifier, None)
        if not item:
            found = rows("SELECT * FROM calibrations WHERE id=?", (identifier,))
            if not found: raise ValueError("Calibration not found")
            record = found[0]
            item = Calibration(identifier, record["patient_id"], record["body_part"], record["exercise"], record["base_model_id"], record["stage"], Path(record["path"]))
        if not accepted:
            execute("UPDATE calibrations SET status='rejected' WHERE id=?", (identifier,))
            return {"calibration_id": identifier, "status": "rejected"}
        execute("UPDATE calibrations SET status='accepted' WHERE id=?", (identifier,))
        response = {"calibration_id": identifier, "status": "accepted"}
        if item.stage == "movement" and item.base_model_id and item.path.exists():
            base_record = rows("SELECT * FROM models WHERE id=?", (item.base_model_id,))
            if base_record:
                # Preserve the base model. A patient model is a distinct artifact; retrain only when calibration has both labels.
                calibration_frame = pd.read_csv(item.path)
                if "label" in calibration_frame and calibration_frame["label"].nunique() >= 2 and len(calibration_frame) >= SAMPLE_RATE * 2:
                    model, metrics = train_random_forest(calibration_frame, SAMPLE_RATE)
                else:
                    model, metrics = load_model(item.base_model_id), {**base_record[0]["metrics"], "calibration_note": "Base estimator copied with patient movement bounds"}
                registered = register_model(model, {"patient_id": item.patient_id, "body_part": item.body_part, "exercise": item.exercise, "algorithm": base_record[0]["algorithm"], "feature_version": FEATURE_VERSION, "dataset_ids": [], "metrics": metrics, "base_model_id": item.base_model_id, "calibration_id": identifier}, patient_specific=True)
                response["model"] = registered
        return response


calibration_service = CalibrationService()

