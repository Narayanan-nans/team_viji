from __future__ import annotations
import uuid
from fastapi import APIRouter, HTTPException
from ..database import execute, rows, utcnow
from ..schemas import PatientCreate

router = APIRouter(prefix="/api/patients", tags=["patients"])

@router.get("")
def list_patients(): return rows("SELECT * FROM patients ORDER BY created_at DESC")

@router.post("", status_code=201)
def create_patient(body: PatientCreate):
    identifier = f"PAT-{uuid.uuid4().hex[:8].upper()}"
    execute("INSERT INTO patients (id,name,notes,created_at) VALUES (?,?,?,?)", (identifier, body.name, body.notes, utcnow()))
    return {"id": identifier, "name": body.name, "notes": body.notes}

@router.put("/{patient_id}")
def update_patient(patient_id: str, body: PatientCreate):
    if not rows("SELECT id FROM patients WHERE id=?", (patient_id,)): raise HTTPException(404, "Patient not found")
    execute("UPDATE patients SET name=?,notes=? WHERE id=?", (body.name, body.notes, patient_id)); return {"id": patient_id, **body.model_dump()}

