from fastapi import APIRouter, HTTPException
from ..schemas import TrainingRequest
from ..services.training_service import training_service
router = APIRouter(prefix="/api/training", tags=["training"])

@router.post("")
def train(body: TrainingRequest):
    result = training_service.train(body.patient_id, body.body_part, body.exercise, body.dataset_ids)
    if result["status"] == "failed": raise HTTPException(400, result["error"])
    return result

@router.get("/{job_id}")
def status(job_id: str):
    if job_id not in training_service.jobs: raise HTTPException(404, "Training job not found")
    return training_service.jobs[job_id]

