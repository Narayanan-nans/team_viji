from fastapi import APIRouter, HTTPException, Query
from ..database import execute, rows
from ..runtime import start_simulation, stop_task
from ..schemas import DatasetStart, DatasetStop
from ..services.dataset_service import dataset_service

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

@router.get("")
def list_datasets(patient_id: str | None = None, body_part: str | None = None, exercise: str | None = None, label: str | None = None):
    clauses, params = ["status='active'"], []
    for key, value in (("patient_id", patient_id), ("body_part", body_part), ("exercise", exercise), ("label", label)):
        if value: clauses.append(f"{key}=?"); params.append(value)
    return rows(f"SELECT * FROM datasets WHERE {' AND '.join(clauses)} ORDER BY created_at DESC", tuple(params))

@router.post("/start")
async def start(body: DatasetStart):
    try: item = dataset_service.start(body.patient_id, body.body_part, body.exercise, body.label)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
    if body.mode == "simulation": start_simulation(item.id, "dataset", body.label if body.label != "neutral" else "correct")
    return {"session_id": item.id, "dataset_id": item.id, "websocket": f"/ws/dataset/{item.id}"}

@router.post("/stop")
def stop(body: DatasetStop):
    stop_task(body.session_id)
    try: return dataset_service.stop(body.session_id)
    except ValueError as exc: raise HTTPException(404, str(exc)) from exc

@router.delete("/{dataset_id}")
def archive(dataset_id: str):
    execute("UPDATE datasets SET status='archived' WHERE id=?", (dataset_id,)); return {"status": "archived"}

