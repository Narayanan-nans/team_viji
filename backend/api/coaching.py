from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..config import BODY_PARTS
from ..database import rows
from ..ml.model_registry import register_model
from ..ml.motion_template import ALGORITHM, FEATURE_VERSION, TOLERANCE, fit_template
from ..services.coaching import Workflow, activate, finish, get_reference, load_matcher, workflows
from ..services.dataset_service import dataset_service
from ..services.session_service import session_service

router = APIRouter(prefix="/api/coaching", tags=["coaching"])
Source = Literal["simulation", "hardware"]


class Selection(BaseModel):
    patient_id: str
    body_part: str
    exercise: str
    mode: Source = "simulation"


class Start(Selection):
    kind: Literal["train", "live"]


class Variation(BaseModel):
    quality: Literal["correct", "incorrect"]


def validate_selection(selection: Selection) -> None:
    if selection.exercise not in BODY_PARTS.get(selection.body_part, []):
        raise HTTPException(422, "Select an exercise for this body part.")
    if not rows("SELECT id FROM patients WHERE id=?", (selection.patient_id,)):
        raise HTTPException(404, "Select an existing patient profile.")


def public_model(model: dict | None) -> dict | None:
    if model is None:
        return None
    return {key: model[key] for key in ("id", "algorithm", "metrics", "created_at")}


@router.get("/reference")
def reference(patient_id: str, body_part: str, exercise: str, mode: Source = "simulation"):
    selection = Selection(patient_id=patient_id, body_part=body_part, exercise=exercise, mode=mode)
    validate_selection(selection)
    return {"model": public_model(get_reference(patient_id, body_part, exercise, mode)), "tolerance": TOLERANCE}


@router.post("/start")
async def start(body: Start):
    validate_selection(body)
    if body.mode == "hardware" and any(item.mode == "hardware" for item in workflows.values()):
        raise HTTPException(409, "A sensor recording or live session is already running.")
    matcher = None
    if body.kind == "train":
        item = dataset_service.start(body.patient_id, body.body_part, body.exercise, "correct")
    else:
        model = get_reference(body.patient_id, body.body_part, body.exercise, body.mode)
        if not model:
            raise HTTPException(409, "Train this exercise with the selected sensor source first.")
        try:
            matcher = load_matcher(model)
        except (FileNotFoundError, OSError) as error:
            raise HTTPException(409, "The saved model cannot be loaded. Record a new reference.") from error
        item = session_service.start(body.patient_id, body.body_part, body.exercise, model["id"])
    activate(Workflow(item.id, body.mode, body.kind, body.body_part, body.exercise, matcher))
    return {"id": item.id, "websocket": f"/ws/coaching/{item.id}", "model_id": item.model_id if matcher else None}


@router.post("/{identifier}/finish")
async def complete(identifier: str):
    workflow = workflows.get(identifier)
    if not workflow:
        raise HTTPException(404, "This session has ended.")
    recording = dataset_service.active.get(identifier)
    summary = finish(identifier)
    if not recording:
        return {"summary": summary}
    try:
        template = await run_in_threadpool(fit_template, summary["path"])
    except (ValueError, KeyError) as error:
        raise HTTPException(422, str(error)) from error
    metadata = {
        "patient_id": recording.patient_id, "body_part": recording.body_part,
        "exercise": recording.exercise, "algorithm": ALGORITHM, "feature_version": FEATURE_VERSION,
        "dataset_ids": [recording.id],
        "metrics": {
            "source": workflow.mode, "repetitions": template["repetitions"],
            "duration": round(template["duration"], 2), "peak": round(template["peak"], 1),
        },
    }
    model = await run_in_threadpool(register_model, template, metadata, True)
    return {"model": public_model(model)}


@router.post("/{identifier}/variation")
async def variation(identifier: str, body: Variation):
    workflow = workflows.get(identifier)
    if not workflow or workflow.mode != "simulation" or workflow.kind != "live":
        raise HTTPException(404, "No active simulated coaching session.")
    workflow.variation = body.quality
    return {"quality": workflow.variation}
