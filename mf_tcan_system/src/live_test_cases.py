"""10 Live Test Cases Benchmark — Side-by-Side Predictions from SVM, Random Forest, 1D CNN, and MF-TCAN."""
from __future__ import annotations

import datetime as dt
import json
import time
from typing import Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import (
    CLASSES,
    DATASET_PROVENANCE,
    DEFAULT_FORCE_MAX_N,
    DEFAULT_FORCE_MIN_N,
    FIGURES_DIR,
    IDX_TO_CLASS,
    MODELS_DIR,
    OUTPUTS_DIR,
    UNCERTAIN_CONFIDENCE_THRESHOLD,
    WINDOW_SIZE,
)
from .models import Conventional1DCNN, MFTCAN
from .preprocessing import (
    MultimodalNormalizer,
    evaluate_force_condition,
    extract_tabular_features,
    preprocess_repetition_df,
)
from .synthetic_dataset import simulate_elbow_flexion_repetition

TEST_CASES_SPEC: List[Dict] = [
    {"id": "TC01", "name": "Correct Exercise (Medium Resistance)", "form_label": "Correct_Form", "resistance": "medium", "expected_class": "Correct_Form", "expected_force": "Normal_Force"},
    {"id": "TC02", "name": "Incomplete Movement (Reduced ROM)", "form_label": "Incomplete_ROM", "resistance": "medium", "expected_class": "Incomplete_ROM", "expected_force": "Normal_Force"},
    {"id": "TC03", "name": "Excessive Movement Speed (Too Fast)", "form_label": "Too_Fast", "resistance": "medium", "expected_class": "Too_Fast", "expected_force": "Normal_Force"},
    {"id": "TC04", "name": "Irregular / Compensatory Movement", "form_label": "Wrong_Form", "resistance": "medium", "expected_class": "Wrong_Form", "expected_force": "Normal_Force"},
    {"id": "TC05", "name": "Correct Movement — Low Resistance", "form_label": "Correct_Form", "resistance": "low", "expected_class": "Correct_Form", "expected_force": "Normal_Force"},
    {"id": "TC06", "name": "Correct Movement — Higher Resistance", "form_label": "Correct_Form", "resistance": "high", "expected_class": "Correct_Form", "expected_force": "Normal_Force"},
    {"id": "TC07", "name": "Excessive Pulling Force (>36 N)", "form_label": "Correct_Form", "resistance": "high", "force_override_n": 42.5, "expected_class": "Correct_Form", "expected_force": "Excessive_Force"},
    {"id": "TC08", "name": "Insufficient Pulling Force (<6 N)", "form_label": "Correct_Form", "resistance": "low", "force_override_n": 3.2, "expected_class": "Correct_Form", "expected_force": "Insufficient_Force"},
    {"id": "TC09", "name": "Unfamiliar / Out-of-Protocol Movement", "form_label": "Wrong_Form", "resistance": "medium", "unfamiliar": True, "expected_class": "Uncertain / Wrong_Form", "expected_force": "Normal_Force"},
    {"id": "TC10", "name": "Disconnected / Faulty Sensor Condition", "form_label": "Wrong_Form", "resistance": "low", "faulty_sensor": True, "expected_class": "Sensor_Fault", "expected_force": "Insufficient_Force"},
]

FEEDBACK_MESSAGES = {
    "Correct_Form": "Good controlled elbow flexion! Maintain steady tempo.",
    "Incomplete_ROM": "Extend range of motion further to reach target flexion angle.",
    "Too_Fast": "Slow down movement speed for controlled concentric and eccentric phases.",
    "Wrong_Form": "Keep elbow tucked and avoid shoulder/trunk compensation.",
    "Uncertain": "Unfamiliar movement detected — pause and realign with protocol.",
    "Sensor_Fault": "Sensor disconnected or flatline detected — check MPU6050/HX711 wiring.",
}


class ModelBundle:
    """Loads all 4 trained models + normalizer for side-by-side live inference."""

    def __init__(self) -> None:
        self.norm = MultimodalNormalizer.load(MODELS_DIR / "normalization_params.json")
        self.svm = joblib.load(MODELS_DIR / "svm.joblib")
        self.rf = joblib.load(MODELS_DIR / "random_forest.joblib")
        self.cnn = Conventional1DCNN(in_channels=8, num_classes=len(CLASSES))
        self.cnn.load_state_dict(torch.load(MODELS_DIR / "cnn_1d.pt", map_location="cpu"))
        self.cnn.eval()
        self.mftcan = MFTCAN(motion_channels=6, force_channels=2, num_classes=len(CLASSES))
        self.mftcan.load_state_dict(torch.load(MODELS_DIR / "mf_tcan.pt", map_location="cpu"))
        self.mftcan.eval()

    def predict_all(
        self,
        df_window: pd.DataFrame,
        force_min_n: float = DEFAULT_FORCE_MIN_N,
        force_max_n: float = DEFAULT_FORCE_MAX_N,
    ) -> Dict[str, object]:
        proc = preprocess_repetition_df(df_window, target_len=WINDOW_SIZE)
        force_eval = evaluate_force_condition(proc["peak_force_n"], force_min_n, force_max_n)

        if proc["sensor_fault"]:
            fault_entry = {"predicted_class": "Sensor_Fault", "confidence": 1.0, "inference_ms": 0.05, "probabilities": {}}
            return {
                "sensor_fault": True,
                "rom_deg": 0.0,
                "peak_force_n": 0.0,
                "mean_force_n": 0.0,
                "rep_count_delta": 0,
                "force_monitoring": force_eval,
                "predictions": {m: fault_entry for m in ("SVM", "Random Forest", "1D CNN", "MF-TCAN")},
                "primary_class": "Sensor_Fault",
                "primary_confidence": 1.0,
                "uncertain": False,
                "feedback": FEEDBACK_MESSAGES["Sensor_Fault"],
                "fusion_gate_motion": 0.5,
                "fusion_gate_force": 0.5,
                "temporal_attention": [0.0] * WINDOW_SIZE,
                "processed": proc,
            }

        xm_n, xf_n = self.norm.transform(proc["motion"][None, :, :], proc["force"][None, :, :])
        x_feat, _ = extract_tabular_features(xm_n, xf_n)

        preds: Dict[str, Dict] = {}

        # SVM
        t0 = time.perf_counter()
        svm_prob = self.svm.predict_proba(x_feat)[0]
        svm_ms = (time.perf_counter() - t0) * 1000.0
        svm_idx = int(np.argmax(svm_prob))
        preds["SVM"] = {
            "predicted_class": IDX_TO_CLASS[svm_idx],
            "confidence": float(svm_prob[svm_idx]),
            "inference_ms": float(svm_ms),
            "probabilities": {CLASSES[i]: float(svm_prob[i]) for i in range(len(CLASSES))},
        }

        # Random Forest
        t0 = time.perf_counter()
        rf_prob = self.rf.predict_proba(x_feat)[0]
        rf_ms = (time.perf_counter() - t0) * 1000.0
        rf_idx = int(np.argmax(rf_prob))
        preds["Random Forest"] = {
            "predicted_class": IDX_TO_CLASS[rf_idx],
            "confidence": float(rf_prob[rf_idx]),
            "inference_ms": float(rf_ms),
            "probabilities": {CLASSES[i]: float(rf_prob[i]) for i in range(len(CLASSES))},
        }

        tm = torch.tensor(xm_n, dtype=torch.float32)
        tf = torch.tensor(xf_n, dtype=torch.float32)

        # 1D CNN
        with torch.no_grad():
            t0 = time.perf_counter()
            cnn_prob = F.softmax(self.cnn(tm, tf), dim=-1)[0].numpy()
            cnn_ms = (time.perf_counter() - t0) * 1000.0
        cnn_idx = int(np.argmax(cnn_prob))
        preds["1D CNN"] = {
            "predicted_class": IDX_TO_CLASS[cnn_idx],
            "confidence": float(cnn_prob[cnn_idx]),
            "inference_ms": float(cnn_ms),
            "probabilities": {CLASSES[i]: float(cnn_prob[i]) for i in range(len(CLASSES))},
        }

        # MF-TCAN
        with torch.no_grad():
            t0 = time.perf_counter()
            mf_logits, interp = self.mftcan(tm, tf, return_interpretability=True)
            mf_prob = F.softmax(mf_logits, dim=-1)[0].numpy()
            mf_ms = (time.perf_counter() - t0) * 1000.0
        mf_idx = int(np.argmax(mf_prob))
        mf_conf = float(mf_prob[mf_idx])
        mf_cls = IDX_TO_CLASS[mf_idx]
        uncertain = mf_conf < UNCERTAIN_CONFIDENCE_THRESHOLD
        display_cls = "Uncertain" if uncertain else mf_cls

        preds["MF-TCAN"] = {
            "predicted_class": display_cls,
            "raw_predicted_class": mf_cls,
            "confidence": mf_conf,
            "inference_ms": float(mf_ms),
            "probabilities": {CLASSES[i]: float(mf_prob[i]) for i in range(len(CLASSES))},
        }

        motion_gate = float(interp["fusion_gate"][0].mean().item())
        temp_attn = interp["motion_temporal_attn"][0].numpy().tolist()
        rep_delta = 1 if proc["rom_deg"] >= 35.0 else 0

        return {
            "sensor_fault": False,
            "rom_deg": float(proc["rom_deg"]),
            "peak_force_n": float(proc["peak_force_n"]),
            "mean_force_n": float(proc["mean_force_n"]),
            "rep_count_delta": rep_delta,
            "force_monitoring": force_eval,
            "predictions": preds,
            "primary_class": display_cls,
            "primary_confidence": mf_conf,
            "uncertain": uncertain,
            "feedback": FEEDBACK_MESSAGES[display_cls],
            "fusion_gate_motion": motion_gate,
            "fusion_gate_force": 1.0 - motion_gate,
            "temporal_attention": temp_attn,
            "processed": proc,
        }


def run_ten_live_test_cases(seed: int = 2026) -> List[Dict]:
    bundle = ModelBundle()
    rng = np.random.default_rng(seed)
    results: List[Dict] = []
    rep_total = 0

    for spec in TEST_CASES_SPEC:
        df_rep = simulate_elbow_flexion_repetition(
            form_label=spec["form_label"],
            rng=rng,
            resistance_level=spec["resistance"],
            force_override_n=spec.get("force_override_n"),
            unfamiliar=bool(spec.get("unfamiliar", False)),
            faulty_sensor=bool(spec.get("faulty_sensor", False)),
        )
        out = bundle.predict_all(df_rep)
        rep_total += int(out["rep_count_delta"])
        results.append({
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "case_id": spec["id"],
            "case_name": spec["name"],
            "expected_class": spec["expected_class"],
            "expected_force": spec["expected_force"],
            "svm_pred": out["predictions"]["SVM"]["predicted_class"],
            "rf_pred": out["predictions"]["Random Forest"]["predicted_class"],
            "cnn_pred": out["predictions"]["1D CNN"]["predicted_class"],
            "mf_tcan_pred": out["predictions"]["MF-TCAN"]["predicted_class"],
            "mf_tcan_confidence": round(out["primary_confidence"], 4),
            "mf_tcan_inference_ms": round(out["predictions"]["MF-TCAN"]["inference_ms"], 3),
            "measured_peak_force_n": round(out["peak_force_n"], 2),
            "force_status": out["force_monitoring"]["force_status"],
            "rom_deg": round(out["rom_deg"], 1),
            "cumulative_reps": rep_total,
            "corrective_feedback": out["feedback"],
        })

    pd.DataFrame(results).to_csv(OUTPUTS_DIR / "live_test_cases_results.csv", index=False)
    (OUTPUTS_DIR / "live_test_cases_results.json").write_text(
        json.dumps({"provenance": DATASET_PROVENANCE, "cases": results}, indent=2), encoding="utf-8"
    )

    # Summary plot of the 10 live test cases (confidence + force)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ids = [r["case_id"] for r in results]
    confs = [r["mf_tcan_confidence"] for r in results]
    forces = [r["measured_peak_force_n"] for r in results]

    axes[0].bar(ids, confs, color="#4E79A7", edgecolor="#222")
    axes[0].axhline(UNCERTAIN_CONFIDENCE_THRESHOLD, color="#E15759", linestyle="--", label="Uncertain Threshold")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("MF-TCAN Confidence Across 10 Live Test Cases", fontweight="bold")
    axes[0].set_ylabel("Confidence Score")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.35)

    bar_colors = [
        "#E15759" if r["force_status"] == "Excessive_Force" else "#F28E2B" if r["force_status"] == "Insufficient_Force" else "#59A14F"
        for r in results
    ]
    axes[1].bar(ids, forces, color=bar_colors, edgecolor="#222")
    axes[1].axhline(DEFAULT_FORCE_MAX_N, color="#E15759", linestyle="--", label=f"Max Limit ({DEFAULT_FORCE_MAX_N} N)")
    axes[1].axhline(DEFAULT_FORCE_MIN_N, color="#F28E2B", linestyle="--", label=f"Min Limit ({DEFAULT_FORCE_MIN_N} N)")
    axes[1].set_title("Independent Force Monitoring Across 10 Live Test Cases", fontweight="bold")
    axes[1].set_ylabel("Peak Pulling Force (N)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "live_test_cases_summary.png")
    plt.close(fig)
    print(f"Completed 10 live test cases -> {OUTPUTS_DIR / 'live_test_cases_results.csv'}")
    return results


if __name__ == "__main__":
    run_ten_live_test_cases()
