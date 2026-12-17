from fastapi import APIRouter, HTTPException
from ..config import BODY_PARTS
router = APIRouter(prefix="/api", tags=["exercises"])

@router.get("/body-parts")
def body_parts(): return [{"id": key, "name": key.replace("_", " ").title(), "exercises": value} for key, value in BODY_PARTS.items()]

@router.get("/exercises")
def exercises(body_part: str | None = None):
    if body_part:
        if body_part not in BODY_PARTS: raise HTTPException(404, "Body part not found")
        return BODY_PARTS[body_part]
    return BODY_PARTS

