from fastapi import APIRouter
from ..database import rows
from ..services.recovery_service import recovery_summary
router = APIRouter(prefix="/api", tags=["sessions"])
@router.get("/sessions")
def sessions(patient_id: str | None = None): return rows("SELECT * FROM sessions" + (" WHERE patient_id=?" if patient_id else "") + " ORDER BY start_time DESC", (patient_id,) if patient_id else ())
@router.get("/recovery/{patient_id}")
def recovery(patient_id: str, body_part: str | None = None, exercise: str | None = None, source: str | None = None):
    return recovery_summary(patient_id, body_part, exercise, source)

