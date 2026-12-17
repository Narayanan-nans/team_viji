from fastapi import APIRouter, HTTPException
from ..database import execute, rows
router = APIRouter(prefix="/api/models", tags=["models"])

@router.get("")
def models(): return rows("SELECT * FROM models WHERE status='active' ORDER BY created_at DESC")
@router.get("/{model_id}")
def model(model_id: str):
    found = rows("SELECT * FROM models WHERE id=?", (model_id,))
    if not found: raise HTTPException(404, "Model not found")
    return found[0]
@router.delete("/{model_id}")
def archive(model_id: str): execute("UPDATE models SET status='archived' WHERE id=?", (model_id,)); return {"status": "archived"}

