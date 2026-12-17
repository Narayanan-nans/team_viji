"""Demo API endpoints exposing the trained MF-TCAN fabricated-dataset models, comparison metrics, charts, and 10 live test cases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mf_tcan_system.src.config import (
    DEFAULT_FORCE_MAX_N,
    DEFAULT_FORCE_MIN_N,
    DOCS_DIR,
    EMBEDDED_DIR,
    FIGURES_DIR,
    OUTPUTS_DIR,
)
from mf_tcan_system.src.live_test_cases import ModelBundle, TEST_CASES_SPEC
from mf_tcan_system.src.synthetic_dataset import simulate_elbow_flexion_repetition

router = APIRouter(prefix="/api/demo", tags=["demo"])

_bundle: Optional[ModelBundle] = None


def _get_bundle() -> ModelBundle:
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle()
    return _bundle


class DemoPredictRequest(BaseModel):
    case_id: str = Field(default="TC01", description="One of TC01..TC10")
    force_min_n: float = Field(default=DEFAULT_FORCE_MIN_N, ge=0.0, le=50.0)
    force_max_n: float = Field(default=DEFAULT_FORCE_MAX_N, ge=1.0, le=60.0)
    seed: Optional[int] = None


@router.get("/summary")
def demo_summary():
    eval_path = OUTPUTS_DIR / "evaluation_summary.json"
    tc_path = OUTPUTS_DIR / "live_test_cases_results.json"
    emb_path = EMBEDDED_DIR / "embedded_deployment_report.json"

    if not eval_path.exists():
        raise HTTPException(status_code=503, detail="MF-TCAN models not trained yet. Run train_and_evaluate first.")

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    tc_data = json.loads(tc_path.read_text(encoding="utf-8")) if tc_path.exists() else {"cases": []}
    emb_data = json.loads(emb_path.read_text(encoding="utf-8")) if emb_path.exists() else {}
    figures = sorted([p.name for p in FIGURES_DIR.glob("*.png")])
    docs = sorted([p.name for p in DOCS_DIR.glob("*.docx")])

    return {
        "provenance": eval_data.get("provenance"),
        "dataset_metadata": eval_data.get("dataset_metadata"),
        "split_info": eval_data.get("split_info"),
        "best_model": eval_data.get("best_model"),
        "models": eval_data.get("models"),
        "ablation_architecture": eval_data.get("ablation_architecture"),
        "ablation_modality": eval_data.get("ablation_modality"),
        "window_length_study": eval_data.get("window_length_study"),
        "mftcan_interpretability": eval_data.get("mftcan_interpretability"),
        "test_cases_spec": TEST_CASES_SPEC,
        "test_cases_results": tc_data.get("cases", []),
        "embedded_report": emb_data,
        "figures": figures,
        "docs": docs,
    }


@router.post("/predict")
def demo_predict(req: DemoPredictRequest):
    spec = next((c for c in TEST_CASES_SPEC if c["id"] == req.case_id), None)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Unknown test case: {req.case_id}")

    rng = np.random.default_rng(req.seed if req.seed is not None else int(np.random.randint(1, 100000)))
    df_rep = simulate_elbow_flexion_repetition(
        form_label=spec["form_label"],
        rng=rng,
        resistance_level=spec["resistance"],
        force_override_n=spec.get("force_override_n"),
        unfamiliar=bool(spec.get("unfamiliar", False)),
        faulty_sensor=bool(spec.get("faulty_sensor", False)),
    )
    bundle = _get_bundle()
    out = bundle.predict_all(df_rep, force_min_n=req.force_min_n, force_max_n=req.force_max_n)
    proc = out["processed"]

    # Downsample to 75 points for crisp lightweight browser plotting
    step = 2
    return {
        "case": spec,
        "sensor_fault": out["sensor_fault"],
        "primary_class": out["primary_class"],
        "primary_confidence": out["primary_confidence"],
        "uncertain": out["uncertain"],
        "feedback": out["feedback"],
        "rom_deg": round(out["rom_deg"], 1),
        "peak_force_n": round(out["peak_force_n"], 2),
        "mean_force_n": round(out["mean_force_n"], 2),
        "rep_count_delta": out["rep_count_delta"],
        "force_monitoring": out["force_monitoring"],
        "fusion_gate_motion": round(out["fusion_gate_motion"], 4),
        "fusion_gate_force": round(out["fusion_gate_force"], 4),
        "predictions": out["predictions"],
        "oled_lines": [
            "MF-TCAN Physio Coach",
            f"Form: {out['primary_class']}",
            f"Force: {out['peak_force_n']:.1f}N ({out['force_monitoring']['force_status'].replace('_Force', '')})",
            f"ROM: {out['rom_deg']:.0f}deg Conf:{int(round(out['primary_confidence']*100))}%",
        ],
        "buzzer_active": (out["primary_class"] != "Correct_Form") or bool(out["force_monitoring"]["warning"]),
        "waveforms": {
            "t_s": [round(i * 0.02 * step, 2) for i in range(0, len(proc["pitch"]), step)],
            "ax": [round(float(v), 3) for v in proc["motion"][::step, 0]],
            "ay": [round(float(v), 3) for v in proc["motion"][::step, 1]],
            "az": [round(float(v), 3) for v in proc["motion"][::step, 2]],
            "gx": [round(float(v), 2) for v in proc["motion"][::step, 3]],
            "gy": [round(float(v), 2) for v in proc["motion"][::step, 4]],
            "gz": [round(float(v), 2) for v in proc["motion"][::step, 5]],
            "pitch_deg": [round(float(v), 2) for v in proc["pitch"][::step]],
            "force_n": [round(float(v), 2) for v in proc["force"][::step, 0]],
            "temporal_attention": [round(float(v), 5) for v in out["temporal_attention"][::step]],
        },
    }


@router.get("/figures/{filename}")
def demo_figure(filename: str):
    safe_name = Path(filename).name
    target = FIGURES_DIR / safe_name
    if not target.exists() or target.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(target, media_type="image/png")
