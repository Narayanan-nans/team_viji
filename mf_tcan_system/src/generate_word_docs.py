"""Generate Publication-Grade Word Documents (.docx):
1. Model_Explanation_MF_TCAN.docx  — Detailed model architecture & mathematical equations
2. Model_Comparison_Report.docx    — Complete comparison of SVM, Random Forest, 1D CNN, and MF-TCAN + Ablation + 10 Test Cases
3. Technical_Project_Report.docx   — End-to-end 12-section technical project report
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from .config import CLASSES, DOCS_DIR, EMBEDDED_DIR, FIGURES_DIR, OUTPUTS_DIR


def _setup_doc(title: str, subtitle: str) -> Document:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    h = doc.add_heading(title, level=0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(subtitle)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p.runs:
        p.runs[0].italic = True
        p.runs[0].font.color.rgb = RGBColor(0x45, 0x5A, 0x64)
    return doc


def _add_table(doc: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    for c, h in enumerate(headers):
        cell = table.rows[0].cells[c]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = str(val)
    doc.add_paragraph("")


def _add_equation(doc: Document, eq_label: str, eq_text: str, explanation: str) -> None:
    p = doc.add_paragraph()
    r1 = p.add_run(f"{eq_label}: ")
    r1.bold = True
    r2 = p.add_run(eq_text)
    r2.font.name = "Cambria Math"
    r2.font.size = Pt(11)
    p2 = doc.add_paragraph(explanation)
    p2.paragraph_format.left_indent = Inches(0.25)


def _add_figure(doc: Document, filename: str, caption: str, width_in: float = 5.8) -> None:
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap.runs:
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9.5)


def build_model_explanation_docx(summary: Dict, embedded: Dict) -> Path:
    doc = _setup_doc(
        "MF-TCAN Model Explanation & Mathematical Formulations",
        "Intelligent Physiotherapy Exercise Form Correction and Resistance Monitoring Using a Multimodal Fusion Temporal Convolutional Attention Network",
    )

    doc.add_heading("1. Overview of the Proposed MF-TCAN Architecture", level=1)
    doc.add_paragraph(
        "The Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN) is a customized hybrid deep learning "
        "architecture engineered to classify physiotherapy exercise form (Correct_Form, Incomplete_ROM, Too_Fast, Wrong_Form) "
        "from synchronized 6-axis MPU6050 IMU motion signals and HX711 5 kg bar-type load-cell pulling-force signals. "
        "Unlike conventional single-stream 1D CNNs that concatenate heterogeneous channels naively, MF-TCAN processes motion "
        "and force in dedicated parallel temporal branches, highlights salient sensor channels via Squeeze-and-Excitation (SE) "
        "channel attention, localizes critical repetition phases (concentric pull, peak flexion, eccentric return) via additive "
        "temporal attention, and dynamically weights each modality via an adaptive gated fusion mechanism."
    )
    _add_figure(doc, "mf_tcan_architecture.png", "Figure 1: Complete Block Diagram of the Proposed MF-TCAN Architecture.", width_in=6.2)

    doc.add_heading("2. Mathematical Equations Used to Build MF-TCAN", level=1)

    _add_equation(
        doc,
        "Eq. (1) Complementary Filter Orientation",
        "theta[t] = alpha * (theta[t-1] + gx[t] * dt) + (1 - alpha) * atan2(ay[t], sqrt(ax[t]^2 + az[t]^2))",
        "Combines high-frequency gyroscope angular velocity (gx) with drift-free accelerometer tilt using alpha = 0.96 at dt = 0.02 s (50 Hz).",
    )
    _add_equation(
        doc,
        "Eq. (2) Channel-Wise Z-Score Normalization (Fit on Training Set Only)",
        "x_norm[t, c] = (x[t, c] - mu_train[c]) / max(sigma_train[c], eps)",
        "Standardizes each motion and force channel using statistics computed exclusively on the training participants to prevent data leakage.",
    )
    _add_equation(
        doc,
        "Eq. (3) Dilated 1D Temporal Convolution",
        "(F *_d x)[t] = sum_{k=0}^{K-1} W[k] * x[t - d * (k - floor(K/2))] + b",
        "With kernel size K = 5 and exponential dilation factors d in {1, 2, 4}, the receptive field expands across short-term jerk and full 3-second repetition dynamics without heavy pooling.",
    )
    _add_equation(
        doc,
        "Eq. (4) Residual Temporal Convolutional Block",
        "H^(l) = ReLU( BN(Conv_d2(Dropout(ReLU(BN(Conv_d1(H^(l-1))))))) + Skip(H^(l-1)) )",
        "Skip connections stabilize gradient flow across dilated blocks, where Skip(.) is an identity mapping or 1x1 projection when channel width changes.",
    )
    _add_equation(
        doc,
        "Eq. (5) Squeeze-and-Excitation Channel Attention",
        "s_c = (1/T) * sum_{t=1}^{T} H[c, t];   w_c = sigmoid(W_2 * ReLU(W_1 * s));   H_tilde[c, t] = w_c * H[c, t]",
        "Computes channel importance weights w_c in (0, 1) to prioritize discriminative motion/force feature maps and suppress noisy axes.",
    )
    _add_equation(
        doc,
        "Eq. (6) Additive Temporal Attention Pooling",
        "e_t = v^T * tanh(W_a * h_t + b_a);   alpha_t = exp(e_t) / sum_{j=1}^{T} exp(e_j);   c = sum_{t=1}^{T} alpha_t * h_t",
        "Assigns normalized attention weights alpha_t across all T = 150 timesteps to focus on peak flexion, rapid speed bursts, or compensatory sway.",
    )
    _add_equation(
        doc,
        "Eq. (7) Adaptive Gated Multimodal Feature Fusion",
        "g = sigmoid(W_g * [h_m ; h_f] + b_g);   h_fused = LayerNorm( g (*) h_m + (1 - g) (*) h_f )",
        "Learns a sample-dependent modality gate g in (0, 1)^D that adaptively balances projected motion embedding h_m and force embedding h_f via element-wise multiplication (*).",
    )
    _add_equation(
        doc,
        "Eq. (8) Fully Connected Classification Head & Softmax",
        "z = W_out * Dropout(ReLU(W_fc * h_fused + b_fc)) + b_out;   P(y = k | X) = exp(z_k) / sum_{j=1}^{4} exp(z_j)",
        "Produces calibrated class probabilities across the 4 primary exercise-form classes; predictions below confidence 0.62 trigger the Uncertain state.",
    )
    _add_equation(
        doc,
        "Eq. (9) Class-Balanced Categorical Cross-Entropy Loss",
        "L = -(1/N) * sum_{i=1}^{N} sum_{k=1}^{4} w_k * y_{i,k} * log(P(y_i = k | X_i))",
        "Class weights w_k = N / (4 * N_k) prevent bias toward any class during AdamW optimization with ReduceLROnPlateau scheduling.",
    )

    doc.add_heading("3. Layer-by-Layer Configuration & Computational Complexity", level=1)
    mf = summary["models"]["MF-TCAN"]
    layer_rows = [
        ["Motion Input", "6-axis IMU (Ax, Ay, Az, Gx, Gy, Gz)", "(B, 150, 6)", "0"],
        ["Motion TCN Block 1", "2x Conv1d(6->32, k=5, d=1) + BN + ReLU + Skip", "(B, 32, 150)", "~6,400"],
        ["Motion TCN Block 2", "2x Conv1d(32->48, k=5, d=2) + BN + ReLU + Skip", "(B, 48, 150)", "~20,976"],
        ["Motion TCN Block 3", "2x Conv1d(48->48, k=5, d=4) + BN + ReLU + Skip", "(B, 48, 150)", "~23,328"],
        ["Motion Channel Attn (SE)", "Linear(48->12)->ReLU->Linear(12->48)->Sigmoid", "(B, 48, 150)", "1,212"],
        ["Motion Temporal Attn", "Linear(48->32)->Tanh->Linear(32->1)->Softmax", "(B, 48)", "1,601"],
        ["Force Input", "Load Cell (Force_N, dF/dt)", "(B, 150, 2)", "0"],
        ["Force Lightweight TCN", "Conv1d(2->16, k=5, d=1) + Conv1d(16->24, k=5, d=2)", "(B, 24, 150)", "~2,192"],
        ["Force Channel & Temp Attn", "SE(24->6->24) + TemporalAttn(24->16->1)", "(B, 24)", "725"],
        ["Adaptive Gated Fusion", "Proj(48->48, 24->48) + Gate(96->48) + LayerNorm", "(B, 48)", "~8,256"],
        ["Classification Head", "FC(48->32) + ReLU + Dropout(0.25) + FC(32->4)", "(B, 4)", "1,700"],
    ]
    _add_table(doc, ["Stage", "Configuration", "Output Shape", "Approx. Params"], layer_rows)

    doc.add_paragraph(
        f"Exact Measured Trainable Parameters: {mf['trainable_params']:,} | "
        f"Estimated Single-Window MACs: {mf.get('macs', 0):,} | "
        f"Serialized Size (FP32): {mf['model_size_kb']:.1f} KB | "
        f"INT8 Quantized Size: {embedded['full_mf_tcan']['int8_size_kb']:.1f} KB | "
        f"Host Inference Latency: {mf['inference_time_ms']:.3f} ms."
    )

    doc.add_heading("4. Interpretability Visualizations (Attention & Gated Fusion)", level=1)
    _add_figure(doc, "mf_tcan_temporal_attention.png", "Figure 2: Temporal Attention Weights highlighting key exercise phases across classes.")
    _add_figure(doc, "mf_tcan_channel_importance.png", "Figure 3: Channel Attention (SE) weights prioritizing informative motion feature maps.")
    _add_figure(doc, "mf_tcan_fusion_weights.png", "Figure 4: Adaptive Gated Multimodal Fusion weights (Motion vs. Force) per exercise class.")

    out_path = DOCS_DIR / "Model_Explanation_MF_TCAN.docx"
    doc.save(str(out_path))
    return out_path


def build_model_comparison_docx(summary: Dict, test_cases: Dict, embedded: Dict) -> Path:
    doc = _setup_doc(
        "Model Comparison Report — SVM vs. Random Forest vs. 1D CNN vs. MF-TCAN",
        "Comparative Evaluation, Ablation Study, and Live Test-Case Benchmark on Participant-Independent Splits",
    )

    doc.add_paragraph(f"Dataset Provenance: {summary['provenance']}")
    sp = summary["split_info"]
    doc.add_paragraph(
        f"Participant-Independent Evaluation Protocol: Train participants = {sp['train_participants']} "
        f"({sp['train_windows_raw']} raw / {sp['train_windows_augmented']} augmented windows), "
        f"Validation participants = {sp['val_participants']} ({sp['val_windows']} windows), "
        f"Test participants = {sp['test_participants']} ({sp['test_windows']} windows). "
        "All four models received synchronized motion and force information from identical partitions."
    )

    doc.add_heading("1. Overall Four-Algorithm Performance Comparison", level=1)
    model_names = ["SVM", "Random Forest", "1D CNN", "MF-TCAN"]
    comp_rows = []
    for m in model_names:
        r = summary["models"][m]
        comp_rows.append([
            m,
            f"{r['accuracy']*100:.2f}%",
            f"{r['macro_precision']*100:.2f}%",
            f"{r['macro_recall']*100:.2f}%",
            f"{r['macro_f1']*100:.2f}%",
            f"{r['inference_time_ms']:.3f} ms",
            f"{r['training_time_s']:.2f} s",
            f"{r['model_size_kb']:.1f} KB",
            f"{r['trainable_params']:,}",
            f"{r['memory_mb']:.2f} MB",
        ])
    _add_table(
        doc,
        ["Algorithm", "Accuracy", "Macro Prec.", "Macro Recall", "Macro F1", "Latency", "Train Time", "Size", "Params", "Memory"],
        comp_rows,
    )
    doc.add_paragraph(
        f"Best-Performing Algorithm (by measured Macro F1 & Accuracy): {summary['best_model']} "
        f"(Accuracy = {summary['models'][summary['best_model']]['accuracy']*100:.2f}%, "
        f"Macro F1 = {summary['models'][summary['best_model']]['macro_f1']*100:.2f}%)."
    )

    doc.add_heading("2. Visual Comparison Across All Performance Parameters", level=1)
    for fname, cap in [
        ("accuracy_comparison.png", "Figure 1: Accuracy Comparison across SVM, Random Forest, 1D CNN, and MF-TCAN."),
        ("precision_comparison.png", "Figure 2: Macro Precision Comparison across all four algorithms."),
        ("recall_comparison.png", "Figure 3: Macro Recall Comparison across all four algorithms."),
        ("f1_comparison.png", "Figure 4: Macro F1-Score Comparison across all four algorithms."),
        ("inference_time_comparison.png", "Figure 5: Single-Window Inference Latency (ms) Comparison."),
        ("training_time_comparison.png", "Figure 6: Training Time (s) Comparison."),
        ("model_size_comparison.png", "Figure 7: Serialized Model Size (KB) Comparison."),
        ("memory_comparison.png", "Figure 8: Estimated Runtime Memory Footprint (MB) Comparison."),
        ("dl_training_curves.png", "Figure 9: Training & Validation Accuracy and Loss Curves (1D CNN vs. MF-TCAN)."),
        ("rf_feature_importance.png", "Figure 10: Random Forest Top-15 Multimodal Feature Importances."),
    ]:
        _add_figure(doc, fname, cap, width_in=5.5)

    doc.add_heading("3. Per-Class Performance & Confusion Matrices", level=1)
    for m in model_names:
        doc.add_heading(f"3.{model_names.index(m)+1} {m}", level=2)
        pc = summary["models"][m]["per_class"]
        rows = [[c, f"{pc[c]['precision']*100:.2f}%", f"{pc[c]['recall']*100:.2f}%", f"{pc[c]['f1']*100:.2f}%", str(pc[c]["support"])] for c in CLASSES]
        _add_table(doc, ["Class", "Precision", "Recall", "F1-Score", "Support"], rows)
        slug = m.lower().replace(" ", "_").replace("-", "_")
        _add_figure(doc, f"confusion_matrix_{slug}.png", f"Confusion Matrix — {m}", width_in=4.4)

    doc.add_heading("4. Multi-Seed Stability & 4-Fold Participant-Grouped CV (MF-TCAN)", level=1)
    ms_rows = [[str(x["seed"]), f"{x['accuracy']*100:.2f}%", f"{x['macro_f1']*100:.2f}%"] for x in summary["mftcan_multi_seed"]]
    _add_table(doc, ["Random Seed", "Test Accuracy", "Test Macro F1"], ms_rows)
    cv_rows = [[f"Fold {x['fold']}", f"{x['accuracy']*100:.2f}%", f"{x['macro_f1']*100:.2f}%"] for x in summary["mftcan_group_cv"]]
    _add_table(doc, ["GroupKFold Split", "Fold Accuracy", "Fold Macro F1"], cv_rows)

    doc.add_heading("5. Architecture & Modality Ablation Study", level=1)
    ab_arch_rows = [[k, f"{v['accuracy']*100:.2f}%", f"{v['macro_f1']*100:.2f}%", f"{v['params']:,}"] for k, v in summary["ablation_architecture"].items()]
    _add_table(doc, ["Architecture Variant", "Accuracy", "Macro F1", "Trainable Params"], ab_arch_rows)
    _add_figure(doc, "ablation_architecture_accuracy.png", "Architecture Ablation — Accuracy Comparison.", width_in=5.4)
    _add_figure(doc, "ablation_architecture_f1.png", "Architecture Ablation — Macro F1 Comparison.", width_in=5.4)

    ab_mod_rows = [[k, f"{v['accuracy']*100:.2f}%", f"{v['macro_f1']*100:.2f}%"] for k, v in summary["ablation_modality"].items()]
    _add_table(doc, ["Input Modality", "Accuracy", "Macro F1"], ab_mod_rows)
    _add_figure(doc, "ablation_modality_accuracy.png", "Modality Ablation — Accuracy Comparison.", width_in=5.4)
    _add_figure(doc, "ablation_modality_f1.png", "Modality Ablation — Macro F1 Comparison.", width_in=5.4)

    doc.add_heading("6. Window-Length Sensitivity & 10 Live Test Cases Comparison", level=1)
    w_rows = [[f"{v['window_size']} ({v['duration_s']:.1f}s)", f"{v['accuracy']*100:.2f}%", f"{v['macro_f1']*100:.2f}%"] for v in summary["window_length_study"].values()]
    _add_table(doc, ["Window Length", "Accuracy", "Macro F1"], w_rows)
    _add_figure(doc, "window_length_comparison.png", "Window Length Sensitivity (2.0s vs 3.0s vs 4.0s).", width_in=5.2)

    tc_rows = [
        [c["case_id"], c["case_name"], c["expected_class"], c["svm_pred"], c["rf_pred"], c["cnn_pred"], c["mf_tcan_pred"], f"{c['measured_peak_force_n']:.1f} N ({c['force_status']})"]
        for c in test_cases["cases"]
    ]
    _add_table(doc, ["ID", "Scenario", "Expected", "SVM", "RF", "1D CNN", "MF-TCAN", "Force Monitor"], tc_rows)
    _add_figure(doc, "live_test_cases_summary.png", "Summary of MF-TCAN Confidence and Independent Force Monitoring Across 10 Live Test Cases.", width_in=6.0)

    out_path = DOCS_DIR / "Model_Comparison_Report.docx"
    doc.save(str(out_path))
    return out_path


def build_technical_report_docx(summary: Dict, test_cases: Dict, embedded: Dict) -> Path:
    doc = _setup_doc(
        "Technical Project Report",
        "Intelligent Physiotherapy Exercise Form Correction and Resistance Monitoring Using a Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN)",
    )

    doc.add_heading("1. Project Architecture & Hardware Design", level=1)
    doc.add_paragraph(
        "This system monitors elbow-flexion physiotherapy exercises and manual pulley pulling force in real time without "
        "any DC motor, motor driver, PID controller, or automatic resistance adjustment. Resistance is applied strictly manually "
        "using pulley weights or resistance bands. The hardware comprises an ESP32 DevKit, MPU6050 6-axis IMU (I2C SDA=GPIO21, SCL=GPIO22), "
        "5 kg bar-type load cell with HX711 amplifier (DT=GPIO32, SCK=GPIO33, 80 SPS mode), SSD1306 OLED display (I2C 0x3C), and buzzer (GPIO25)."
    )
    _add_table(
        doc,
        ["Component", "Interface / Pins", "Role"],
        [
            ["ESP32 DevKit", "USB Serial @ 115200 baud", "50 Hz synchronized sensor acquisition & feedback controller"],
            ["MPU6050 IMU", "I2C SDA=GPIO21, SCL=GPIO22", "6-axis linear acceleration & angular velocity (0x68/0x70)"],
            ["5 kg Load Cell + HX711", "DT=GPIO32, SCK=GPIO33", "Calibrated manual pulley pulling force in Newtons"],
            ["SSD1306 OLED + Buzzer", "I2C 0x3C + GPIO25", "Immediate visual and auditory form & force-limit feedback"],
        ],
    )

    doc.add_heading("2. Data Collection Methodology & Labeling Protocol", level=1)
    doc.add_paragraph(
        "The standalone Python graphical data collector (apps/data_collector_gui.py) connects to the ESP32 over USB serial, "
        "displays live accelerometer, gyroscope, orientation, and pulling-force plots, assigns unique participant/session/repetition IDs, "
        "and lets the clinician review, relabel, or remove bad repetitions before saving non-destructive CSV logs. "
        "Four primary exercise-form classes are tracked: Correct_Form, Incomplete_ROM, Too_Fast, and Wrong_Form. "
        "Excessive_Force and Insufficient_Force are monitored independently using configurable safety bounds rather than conflated with exercise form."
    )
    doc.add_paragraph(f"Current Benchmark Dataset Note: {summary['provenance']}")

    doc.add_heading("3. Proposed MF-TCAN Architecture & Mathematical Basis", level=1)
    doc.add_paragraph(
        "MF-TCAN pairs a 3-block Residual Dilated TCN motion branch (d=1,2,4) with a lightweight 2-layer TCN force branch, "
        "applies Squeeze-and-Excitation channel attention and additive temporal attention to each branch, and fuses the resulting "
        "embeddings via an adaptive sigmoid gate g = sigmoid(W_g [h_m; h_f] + b_g). Complete equations are provided in Model_Explanation_MF_TCAN.docx."
    )
    _add_figure(doc, "mf_tcan_architecture.png", "MF-TCAN End-to-End Architecture.", width_in=6.0)

    doc.add_heading("4. Comparative Results & Ablation Summary", level=1)
    rows = [
        [m, f"{summary['models'][m]['accuracy']*100:.2f}%", f"{summary['models'][m]['macro_f1']*100:.2f}%", f"{summary['models'][m]['inference_time_ms']:.3f} ms", f"{summary['models'][m]['trainable_params']:,}"]
        for m in ("SVM", "Random Forest", "1D CNN", "MF-TCAN")
    ]
    _add_table(doc, ["Algorithm", "Accuracy", "Macro F1", "Latency", "Params"], rows)
    _add_figure(doc, "f1_comparison.png", "Macro F1 Comparison Across All Four Algorithms.", width_in=5.4)
    _add_figure(doc, "ablation_architecture_f1.png", "Architecture Ablation Study (Macro F1).", width_in=5.4)
    _add_figure(doc, "ablation_modality_f1.png", "Modality Ablation Study (MPU6050 vs Load Cell vs Multimodal).", width_in=5.4)

    doc.add_heading("5. Live Test Cases & Embedded ESP32 Deployment Investigation", level=1)
    _add_figure(doc, "live_test_cases_summary.png", "10 Live Test Cases Confidence & Independent Force Monitoring.", width_in=5.8)
    doc.add_paragraph(f"Deployment Status: {embedded['deployment_status']}")
    emb_rows = [
        ["Full MF-TCAN", f"{embedded['full_mf_tcan']['params']:,}", f"{embedded['full_mf_tcan']['fp32_size_kb']} KB", f"{embedded['full_mf_tcan']['int8_size_kb']} KB", f"{embedded['full_mf_tcan']['fp32_accuracy']*100:.2f}%", f"{embedded['full_mf_tcan']['int8_accuracy']*100:.2f}%", f"{embedded['full_mf_tcan']['estimated_esp32_arena_kb']} KB"],
        ["MFTCAN-Tiny", f"{embedded['mf_tcan_tiny']['params']:,}", f"{embedded['mf_tcan_tiny']['fp32_size_kb']} KB", f"{embedded['mf_tcan_tiny']['int8_size_kb']} KB", f"{embedded['mf_tcan_tiny']['fp32_accuracy']*100:.2f}%", f"{embedded['mf_tcan_tiny']['int8_accuracy']*100:.2f}%", f"{embedded['mf_tcan_tiny']['estimated_esp32_arena_kb']} KB"],
    ]
    _add_table(doc, ["Variant", "Params", "FP32 Size", "INT8 Size", "FP32 Acc", "INT8 Acc", "Est. ESP32 Arena"], emb_rows)

    doc.add_heading("6. Limitations & Conclusion", level=1)
    doc.add_paragraph(
        "Limitations: (1) Current benchmark tables reflect the clearly separated synthetic verification dataset until multi-participant "
        "clinical hardware data is collected with real MPU6050 + HX711 units; (2) Single-IMU complementary-filter orientation can exhibit "
        "minor mounting sensitivity; (3) On-chip ESP32 TFLite-Micro flashing remains pending ESP-NN integration while hybrid ESP32-acquisition "
        "+ laptop-inference is fully operational. Conclusion: MF-TCAN provides an interpretable, computationally compact multimodal "
        "framework that unites exercise-form correction with independent manual-resistance force monitoring."
    )

    out_path = DOCS_DIR / "Technical_Project_Report.docx"
    doc.save(str(out_path))
    return out_path


def generate_all_docs() -> Dict[str, str]:
    summary = json.loads((OUTPUTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    test_cases = json.loads((OUTPUTS_DIR / "live_test_cases_results.json").read_text(encoding="utf-8"))
    embedded = json.loads((EMBEDDED_DIR / "embedded_deployment_report.json").read_text(encoding="utf-8"))

    p1 = build_model_explanation_docx(summary, embedded)
    p2 = build_model_comparison_docx(summary, test_cases, embedded)
    p3 = build_technical_report_docx(summary, test_cases, embedded)
    print("Generated Word documents:")
    print(" -", p1)
    print(" -", p2)
    print(" -", p3)
    return {
        "model_explanation": str(p1),
        "model_comparison": str(p2),
        "technical_report": str(p3),
    }


if __name__ == "__main__":
    generate_all_docs()
