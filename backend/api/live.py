from fastapi import APIRouter, HTTPException
from ..runtime import configure_live_model, start_simulation, stop_task
from ..schemas import LiveStart, LiveStop
from ..services.session_service import session_service
router = APIRouter(prefix="/api/live", tags=["live"])

@router.post("/start")
async def start(body: LiveStart):
    item = session_service.start(body.patient_id, body.body_part, body.exercise, body.model_id)
    try: configure_live_model(item.id, body.model_id)
    except FileNotFoundError as exc:
        session_service.active.pop(item.id, None); raise HTTPException(400, str(exc)) from exc
    if body.mode == "simulation": start_simulation(item.id, "live", body.simulated_quality)
    return {"session_id": item.id, "websocket": "/ws/live"}
@router.post("/stop")
def stop(body: LiveStop):
    stop_task(body.session_id)
    try: return session_service.stop(body.session_id)
    except ValueError as exc: raise HTTPException(404, str(exc)) from exc

