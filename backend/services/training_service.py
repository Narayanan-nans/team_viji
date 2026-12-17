"""Training orchestration and job status."""
from __future__ import annotations

import uuid

from ..config import SAMPLE_RATE
from ..ml.dataset_builder import load_datasets
from ..ml.features import FEATURE_VERSION
from ..ml.model_registry import register_model
from ..ml.trainer import train_random_forest


class TrainingService:
    def __init__(self) -> None:
        self.jobs: dict[str, dict] = {}

    def train(self, patient_id: str | None, body_part: str, exercise: str, dataset_ids: list[str]) -> dict:
        job_id = f"JOB-{uuid.uuid4().hex[:10].upper()}"
        self.jobs[job_id] = {"job_id": job_id, "status": "running", "progress": 10}
        try:
            frame = load_datasets(dataset_ids)
            self.jobs[job_id]["progress"] = 35
            model, metrics = train_random_forest(frame, SAMPLE_RATE)
            self.jobs[job_id]["progress"] = 80
            registered = register_model(model, {"patient_id": patient_id, "body_part": body_part, "exercise": exercise, "algorithm": "RandomForestClassifier", "feature_version": FEATURE_VERSION, "dataset_ids": dataset_ids, "metrics": metrics})
            self.jobs[job_id].update(status="complete", progress=100, model=registered, metrics=metrics)
        except Exception as exc:
            self.jobs[job_id].update(status="failed", error=str(exc))
        return self.jobs[job_id]


training_service = TrainingService()

