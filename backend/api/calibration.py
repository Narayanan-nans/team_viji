from fastapi import APIRouter, HTTPException
from ..runtime import start_simulation, stop_task
from ..schemas import CalibrationAction, CalibrationFinalize, CalibrationStart
from ..services.calibration_service import calibration_service
router = APIRouter(prefix="/api/calibration", tags=["calibration"])

@router.post("/start")
async def start(body: CalibrationStart):
    try: item = calibration_service.start(body.patient_id, body.body_part, body.exercise, body.base_model_id, body.stage)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
    start_simulation(item.id, "calibration", "correct")
    return {"calibration_id": item.id, "stage": item.stage}
@router.post("/stop")
def stop(body: CalibrationAction):
    stop_task(body.calibration_id)
    try: return calibration_service.stop(body.calibration_id)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
@router.post("/finalize")
def finalize(body: CalibrationFinalize):
    try: return calibration_service.finalize(body.calibration_id, body.accepted)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc

