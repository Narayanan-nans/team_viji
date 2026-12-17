"""Versioned, non-destructive model storage."""
from __future__ import annotations

import json
import re
from threading import Lock
from pathlib import Path
from typing import Any

import joblib

from ..config import DATA_DIR
from ..database import execute, rows, utcnow

_registry_lock = Lock()


def next_model_id() -> str:
    numbers = []
    for item in rows("SELECT id FROM models"):
        match = re.fullmatch(r"MODEL-(\d+)", item["id"])
        if match:
            numbers.append(int(match.group(1)))
    return f"MODEL-{max(numbers, default=0) + 1:04d}"


def register_model(model: Any, metadata: dict[str, Any], patient_specific: bool = False) -> dict[str, Any]:
    with _registry_lock:
        return _register_model(model, metadata, patient_specific)


def _register_model(model: Any, metadata: dict[str, Any], patient_specific: bool) -> dict[str, Any]:
    model_id = next_model_id()
    folder = DATA_DIR / "models" / ("patient" if patient_specific else "base")
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / f"{model_id}.joblib"
    meta_path = folder / f"{model_id}.json"
    payload = {"id": model_id, "created_at": utcnow(), **metadata, "path": str(model_path)}
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    execute(
        "INSERT INTO models (id,patient_id,body_part,exercise,algorithm,feature_version,path,metrics,base_model_id,calibration_id,status,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (model_id, payload.get("patient_id"), payload["body_part"], payload["exercise"], payload["algorithm"], payload["feature_version"], str(model_path), json.dumps(payload["metrics"]), payload.get("base_model_id"), payload.get("calibration_id"), "active", payload["created_at"]),
    )
    return payload


def load_model(model_id: str) -> Any:
    found = rows("SELECT * FROM models WHERE id=? AND status='active'", (model_id,))
    if not found:
        raise FileNotFoundError(f"Model {model_id} is unavailable")
    return joblib.load(found[0]["path"])

