"""Pydantic request contracts."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PatientCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    notes: str = Field(default="", max_length=500)


class DatasetStart(BaseModel):
    patient_id: str
    body_part: str
    exercise: str
    label: str
    mode: str = "simulation"


class DatasetStop(BaseModel):
    session_id: str


class TrainingRequest(BaseModel):
    patient_id: str | None = None
    body_part: str
    exercise: str
    dataset_ids: list[str] = Field(min_length=1)


class CalibrationStart(BaseModel):
    patient_id: str
    body_part: str
    exercise: str
    base_model_id: str | None = None
    stage: str = "neutral"


class CalibrationAction(BaseModel):
    calibration_id: str


class CalibrationFinalize(CalibrationAction):
    accepted: bool = True


class LiveStart(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    patient_id: str
    body_part: str
    exercise: str
    model_id: str | None = None
    mode: str = "simulation"
    simulated_quality: str = "correct"


class LiveStop(BaseModel):
    session_id: str

