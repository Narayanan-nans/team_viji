"""Generate Dedicated PPT Visuals, 1D CNN vs. MF-TCAN Head-to-Head Analysis, and Complete 15-Slide PPTX Deck."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .config import (
    CLASSES,
    DATASET_DIR,
    DOCS_DIR,
    EMBEDDED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    WINDOW_SIZE,
)
from .models import Conventional1DCNN, MFTCAN
from .preprocessing import MultimodalNormalizer, build_window_dataset, participant_independent_split

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 9.5,
})


def run_cnn_vs_mftcan_robustness() -> Dict[str, object]:
    """Run real measured head-to-head noise-robustness comparison of 1D CNN vs MF-TCAN on fabricated test split."""
    df = pd.read_csv(DATASET_DIR / "synthetic_elbow_flexion_dataset.csv")
    data = build_window_dataset(df, window_size=WINDOW_SIZE)
    _, _, te_idx = participant_independent_split(data["participants"])
    norm = MultimodalNormalizer.load(MODELS_DIR / "normalization_params.json")
    xm_te, xf_te = norm.transform(data["X_motion"][te_idx], data["X_force"][te_idx])
    y_te = data["y"][te_idx]

    cnn = Conventional1DCNN(in_channels=8, num_classes=len(CLASSES))
    cnn.load_state_dict(torch.load(MODELS_DIR / "cnn_1d.pt", map_location="cpu"))
    cnn.eval()

    mftcan = MFTCAN(motion_channels=6, force_channels=2, num_classes=len(CLASSES))
    mftcan.load_state_dict(torch.load(MODELS_DIR / "mf_tcan.pt", map_location="cpu"))
    mftcan.eval()

    noise_levels = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]
    rng = np.random.default_rng(RANDOM_SEED)
    cnn_acc, cnn_f1, mf_acc, mf_f1 = [], [], [], []

    for sigma in noise_levels:
        # Average over 5 noise draws for stable measurement
        c_accs, c_f1s, m_accs, m_f1s = [], [], [], []
        draws = 1 if sigma == 0.0 else 5
        for _ in range(draws):
            xm_n = xm_te + (rng.normal(0.0, sigma, xm_te.shape).astype(np.float32) if sigma > 0 else 0.0)
            xf_n = xf_te + (rng.normal(0.0, sigma, xf_te.shape).astype(np.float32) if sigma > 0 else 0.0)
            tm = torch.tensor(xm_n, dtype=torch.float32)
            tf = torch.tensor(xf_n, dtype=torch.float32)
            with torch.no_grad():
                cp = cnn(tm, tf).argmax(dim=1).numpy()
                mp = mftcan(tm, tf).argmax(dim=1).numpy()
            c_accs.append(accuracy_score(y_te, cp))
            c_f1s.append(precision_recall_fscore_support(y_te, cp, average="macro", zero_division=0)[2])
            m_accs.append(accuracy_score(y_te, mp))
            m_f1s.append(precision_recall_fscore_support(y_te, mp, average="macro", zero_division=0)[2])
        cnn_acc.append(float(np.mean(c_accs)))
        cnn_f1.append(float(np.mean(c_f1s)))
        mf_acc.append(float(np.mean(m_accs)))
        mf_f1.append(float(np.mean(m_f1s)))

    # Modality-dropout stress test (e.g., force cable slack/dropout)
    with torch.no_grad():
        zeros_f = torch.zeros_like(torch.tensor(xf_te, dtype=torch.float32))
        tm_clean = torch.tensor(xm_te, dtype=torch.float32)
        cnn_drop_f1 = float(precision_recall_fscore_support(y_te, cnn(tm_clean, zeros_f).argmax(dim=1).numpy(), average="macro", zero_division=0)[2])
        mf_drop_f1 = float(precision_recall_fscore_support(y_te, mftcan(tm_clean, zeros_f).argmax(dim=1).numpy(), average="macro", zero_division=0)[2])

    analysis = {
        "noise_levels": noise_levels,
        "cnn_accuracy": cnn_acc,
        "cnn_macro_f1": cnn_f1,
        "mftcan_accuracy": mf_acc,
        "mftcan_macro_f1": mf_f1,
        "force_dropout_f1": {"1D CNN": cnn_drop_f1, "MF-TCAN": mf_drop_f1},
    }
    (OUTPUTS_DIR / "cnn_vs_mftcan_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    return analysis


def generate_system_block_diagram() -> Path:
    """Create a clean, high-resolution end-to-end System Block Diagram PNG for the PPT."""
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 64)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#0F172A"):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=8.0, color="#1E293B", linespacing=1.25)

    def arrow(x1, y1, x2, y2, label="", color="#334155", rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.7, connectionstyle=f"arc3,rad={rad}"),
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 1.2, label, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=color)

    ax.text(60, 61.5, "End-to-End Hardware-Integrated MF-TCAN Physiotherapy System Block Diagram", ha="center", fontsize=13.2, fontweight="bold", color="#0F172A")

    # Stage 1: Mechanical & Sensors
    draw_box(2, 41, 22, 15, "1. Mechanical & IMU", "Manual Pulley & Cable\n(Weights / Bands ONLY)\nMPU6050 6-Axis IMU\nI2C: SDA=21, SCL=22", "#E0F2FE", "#0284C7")
    draw_box(2, 21, 22, 15, "2. Force Sensing", "5 kg Bar-Type Load Cell\nHX711 Amplifier (80 SPS)\nDT=GPIO32, SCK=GPIO33\nCalibrated Force (N)", "#FEE2E2", "#DC2626")

    # Stage 2: ESP32 Edge Acquisition
    draw_box(30, 29, 21, 20, "3. ESP32 DevKit", "50 Hz Synchronized\nAcquisition & Validation\nComplementary Filter\n(Pitch/Roll Orientation)\nUSB Serial @ 115200", "#EEF2FF", "#4F46E5")

    # Stage 3: Preprocessing & Windowing
    draw_box(57, 29, 22, 20, "4. Preprocessing", "Missing-Data Check\nButterworth LPF\nTrain-Only Z-Score Norm\n150-Sample Window (3s)\nMotion (6ch) + Force (2ch)", "#FEF3C7", "#D97706")

    # Stage 4: MF-TCAN & Independent Force Monitor
    draw_box(85, 36, 32, 19, "5. Proposed MF-TCAN Engine", "Motion Residual Dilated TCN (d=1,2,4)\nForce Lightweight TCN + SE Attention\nTemporal Attention + Adaptive Gate\n4 Classes + Uncertain Threshold", "#DCFCE7", "#15803D")
    draw_box(85, 16, 32, 15, "6. Independent Force Monitor", "Configurable Min/Max Force Bounds\nNormal / Insufficient / Excessive\nSeparate from Exercise Form Class", "#FCE7F3", "#BE185D")

    # Stage 5: Real-Time Feedback & UI
    draw_box(24, 4, 58, 13.5, "7. Real-Time Corrective Feedback (No Motor / No PID)", "Serial Feedback (FB:CLASS|FORCE|REP|CONF)\n-> ESP32 SSD1306 OLED (0x3C) + Buzzer (GPIO25)\nPython Live Inference App + React MF-TCAN Demo Studio", "#F1F5F9", "#475569")

    # Forward arrows
    arrow(24.6, 47, 29.4, 42, "I2C")
    arrow(24.6, 28, 29.4, 34, "DT/SCK")
    arrow(51.6, 39, 56.4, 39, "50 Hz CSV")
    arrow(79.6, 43, 84.4, 45)
    arrow(79.6, 34, 84.4, 24)

    # Feedback return arrow
    arrow(101, 15.4, 82.6, 10.5, "Feedback", color="#15803D", rad=-0.12)
    arrow(40, 18.0, 40, 28.4, "", color="#4F46E5")
    ax.text(41.2, 23.0, "OLED/Buzzer Cmd", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#4F46E5")

    out_path = FIGURES_DIR / "ppt_system_block_diagram.png"
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_cnn_vs_mftcan_chart(summary: Dict, robust: Dict) -> Path:
    """Create a rich 4-panel 1D CNN vs MF-TCAN Comparison & Performance Analysis PNG."""
    cnn = summary["models"]["1D CNN"]
    mf = summary["models"]["MF-TCAN"]
    hist_cnn = summary["dl_history"]["cnn_1d"]
    hist_mf = summary["dl_history"]["mf_tcan"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2))
    fig.suptitle("Head-to-Head Analysis: Conventional 1D CNN vs. Proposed MF-TCAN (Fabricated Dataset)", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: Clean Classification Metrics
    metrics = ["Accuracy", "Macro Prec.", "Macro Recall", "Macro F1"]
    cnn_vals = [cnn["accuracy"] * 100, cnn["macro_precision"] * 100, cnn["macro_recall"] * 100, cnn["macro_f1"] * 100]
    mf_vals = [mf["accuracy"] * 100, mf["macro_precision"] * 100, mf["macro_recall"] * 100, mf["macro_f1"] * 100]
    x = np.arange(len(metrics))
    b1 = axes[0, 0].bar(x - 0.18, cnn_vals, 0.34, label="1D CNN", color="#F28E2B", edgecolor="#222")
    b2 = axes[0, 0].bar(x + 0.18, mf_vals, 0.34, label="MF-TCAN (Proposed)", color="#2563EB", edgecolor="#222")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(metrics)
    axes[0, 0].set_ylim(0, 114)
    axes[0, 0].set_ylabel("Score (%)")
    axes[0, 0].set_title("A. Clean Test Performance (Participant-Independent)", fontweight="bold")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0, 0].legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: Noise Robustness Stress Test
    nl = robust["noise_levels"]
    axes[0, 1].plot(nl, [v * 100 for v in robust["cnn_macro_f1"]], "o--", color="#F28E2B", linewidth=2.2, label="1D CNN (Macro F1)")
    axes[0, 1].plot(nl, [v * 100 for v in robust["mftcan_macro_f1"]], "s-", color="#2563EB", linewidth=2.5, label="MF-TCAN (Macro F1)")
    axes[0, 1].set_title("B. Sensor Noise Robustness Stress Test (Test Split)", fontweight="bold")
    axes[0, 1].set_xlabel("Additive Normalized Sensor Noise (sigma)")
    axes[0, 1].set_ylabel("Macro F1-Score (%)")
    axes[0, 1].set_ylim(0, 108)
    axes[0, 1].grid(alpha=0.35)
    axes[0, 1].legend()

    # Panel C: Validation Loss Convergence
    axes[1, 0].plot(hist_cnn["val_loss"], "--", color="#F28E2B", linewidth=2.2, label="1D CNN Val Loss")
    axes[1, 0].plot(hist_mf["val_loss"], "-", color="#2563EB", linewidth=2.4, label="MF-TCAN Val Loss")
    axes[1, 0].plot(hist_cnn["train_loss"], ":", color="#F28E2B", alpha=0.7, label="1D CNN Train Loss")
    axes[1, 0].plot(hist_mf["train_loss"], "-.", color="#2563EB", alpha=0.7, label="MF-TCAN Train Loss")
    axes[1, 0].set_title("C. Training & Validation Loss Convergence", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Cross-Entropy Loss")
    axes[1, 0].grid(alpha=0.35)
    axes[1, 0].legend(fontsize=8)

    # Panel D: Complexity, Latency & Modality-Dropout Comparison
    cats = ["Params\n(x10k)", "Size\n(x100 KB)", "Latency\n(ms)", "Force-Drop\nF1 (x10%)"]
    c_eff = [cnn["trainable_params"] / 10000.0, cnn["model_size_kb"] / 100.0, cnn["inference_time_ms"], robust["force_dropout_f1"]["1D CNN"] * 10.0]
    m_eff = [mf["trainable_params"] / 10000.0, mf["model_size_kb"] / 100.0, mf["inference_time_ms"], robust["force_dropout_f1"]["MF-TCAN"] * 10.0]
    x2 = np.arange(len(cats))
    b3 = axes[1, 1].bar(x2 - 0.18, c_eff, 0.34, label="1D CNN", color="#F28E2B", edgecolor="#222")
    b4 = axes[1, 1].bar(x2 + 0.18, m_eff, 0.34, label="MF-TCAN", color="#2563EB", edgecolor="#222")
    axes[1, 1].set_xticks(x2)
    axes[1, 1].set_xticklabels(cats)
    axes[1, 1].set_ylim(0, 11.6)
    axes[1, 1].set_title("D. Efficiency & Force-Channel Dropout Resilience", fontweight="bold")
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1, 1].legend(fontsize=8)
    for bars in (b3, b4):
        for bar in bars:
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    out_path = FIGURES_DIR / "ppt_cnn_vs_mftcan_comparison.png"
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_hardware_pipeline_diagram() -> Path:
    """Create a clean Hardware Wiring & Software Implementation Diagram PNG."""
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def card(x, y, w, h, title, items, fc, ec):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.0", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.text(x + 1.5, y + h - 6.0, "\n".join(items), ha="left", va="top", fontsize=8.0, color="#1E293B", linespacing=1.35)

    ax.text(59, 49.5, "System Design & Implementation Architecture (Hardware + Software Stack)", ha="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    card(2, 6, 34, 39, "Hardware Layer (ESP32 Edge)", [
        "• ESP32 DevKit (240 MHz Dual Core)",
        "• MPU6050 IMU: SDA=21, SCL=22",
        "  (Auto-detects 0x68/0x69 & WHO_AM_I)",
        "• 5 kg Bar Load Cell + HX711 (80 SPS)",
        "  DT=GPIO32, SCK=GPIO33, Tare/Cal",
        "• Manual Pulley & Cable Resistance",
        "  (NO Motor, NO Driver, NO PID)",
        "• SSD1306 OLED (0x3C) + Buzzer (25)",
    ], "#EFF6FF", "#2563EB")

    card(42, 6, 34, 39, "ML & Signal Pipeline (Python)", [
        "• 50 Hz Sync Serial Telemetry (CSV/JSON)",
        "• Butterworth LPF + Offset Correction",
        "• Complementary Filter Orientation",
        "• 150-Sample Sliding Windows (3.0 s)",
        "• Train-Only Normalization & Augment",
        "• PyTorch MF-TCAN + 1D CNN + SVM/RF",
        "• Uncertain-State Confidence Gate",
        "• Independent Force-Limit Monitor",
    ], "#F0FDF4", "#16A34A")

    card(82, 6, 34, 39, "Applications & Deliverables", [
        "• Tkinter Real-Time Data Collector GUI",
        "  (Review, Relabel, Remove, Save CSV)",
        "• Live Serial Inference + OLED Cmds",
        "• FastAPI Backend + React Web App",
        "  (Interactive MF-TCAN Demo Page)",
        "• 10 Side-by-Side Live Test Cases",
        "• ESP32 INT8 Quantization Study",
        "• 3 DOCX Reports + 24+ PNG Charts",
    ], "#FEFCE8", "#CA8A04")

    for x1, x2 in [(36.6, 41.4), (76.6, 81.4)]:
        ax.annotate("", xy=(x2, 25.5), xytext=(x1, 25.5), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=2.0))

    out_path = FIGURES_DIR / "ppt_hardware_and_pipeline.png"
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------- PowerPoint Styling & Builder ----------------
NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT_BG = RGBColor(0xE0, 0xF2, 0xFE)
WARN_BG = RGBColor(0xFE, 0xF3, 0xC7)


def _new_slide(prs: Presentation, title: str, subtitle: str = "", slide_num: int = 1, total: int = 15):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    # Light background
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = LIGHT_BG

    # Top header bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Accent strip under header
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = BLUE
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.6), Inches(0.72))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = "Calibri"
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"Intelligent Physiotherapy Form Correction & Resistance Monitoring (MF-TCAN)   |   Slide {slide_num} / {total}"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED
    fp.alignment = PP_ALIGN.RIGHT
    return slide


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: List[str], font_size: int = 14.5, title: str = ""):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Calibri"
        p.font.size = Pt(font_size + 2)
        p.font.bold = True
        p.font.color.rgb = BLUE
        p.space_after = Pt(6)
        first = False
    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = f"•  {item}"
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(7)
    return box


def _add_card(slide, left: float, top: float, width: float, height: float, heading: str, body_lines: List[str], fill_rgb=WHITE, border_rgb=RGBColor(0xCB, 0xD5, 0xE1), font_size: int = 12.5):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = border_rgb
    rect.line.width = Pt(1.2)
    tf = rect.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.12)
    tf.vertical_anchor = MSO_ANCHOR.TOP

    p = tf.paragraphs[0]
    p.text = heading
    p.font.name = "Calibri"
    p.font.size = Pt(font_size + 1.5)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.space_after = Pt(5)

    for line in body_lines:
        lp = tf.add_paragraph()
        lp.text = f"• {line}"
        lp.font.name = "Calibri"
        lp.font.size = Pt(font_size)
        lp.font.color.rgb = SLATE
        lp.space_after = Pt(3.5)


def _add_table(slide, left: float, top: float, width: float, height: float, headers: List[str], rows: List[List[str]], font_size: int = 11):
    shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = str(h)
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.color.rgb = SLATE
            if c_idx == 0:
                p.font.bold = True
    return shape


def _add_pic(slide, filename: str, left: float, top: float, width: float | None = None, height: float | None = None):
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        return
    kwargs = {}
    if width is not None:
        kwargs["width"] = Inches(width)
    if height is not None:
        kwargs["height"] = Inches(height)
    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), **kwargs)


def build_presentation() -> Path:
    summary = json.loads((OUTPUTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    embedded = json.loads((EMBEDDED_DIR / "embedded_deployment_report.json").read_text(encoding="utf-8"))
    robust = run_cnn_vs_mftcan_robustness()

    # Generate dedicated PPT diagrams & comparison charts
    generate_system_block_diagram()
    generate_cnn_vs_mftcan_chart(summary, robust)
    generate_hardware_pipeline_diagram()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    TOTAL = 15

    # ---- SLIDE 1: TITLE SLIDE ----
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = NAVY
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.32), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.2), Inches(11.6), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "HARDWARE-INTEGRATED MULTIMODAL DEEP LEARNING SYSTEM"
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)
    p0.space_after = Pt(14)

    p1 = tf.add_paragraph()
    p1.text = "Intelligent Physiotherapy Exercise Form Correction and Resistance Monitoring Using a Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN)"
    p1.font.size = Pt(30)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_after = Pt(18)

    p2 = tf.add_paragraph()
    p2.text = "ESP32 + MPU6050 6-Axis IMU + 5 kg Load Cell (HX711) + Manual Pulley Mechanism + OLED & Buzzer Feedback"
    p2.font.size = Pt(15.5)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    p2.space_after = Pt(28)

    p3 = tf.add_paragraph()
    p3.text = "Dataset Note: Pipeline Verification & Comparative Benchmarks Conducted on Clearly Separated Fabricated Multimodal Dataset"
    p3.font.size = Pt(12)
    p3.font.italic = True
    p3.font.color.rgb = RGBColor(0xFD, 0xE0, 0x47)

    # ---- SLIDE 2: INTRODUCTION ----
    s2 = _new_slide(prs, "1. Introduction", "Clinical motivation for real-time physiotherapy form & resistance monitoring", 2, TOTAL)
    _add_bullets(s2, 0.6, 1.25, 6.2, 5.5, [
        "Home and outpatient physiotherapy frequently suffers from unsupervised exercise execution, causing incomplete range of motion (ROM), ballistic speed, or compensatory joint motion.",
        "Standard rehabilitation relies on subjective visual inspection without quantitative feedback on limb kinematics or cable pulling force.",
        "Manual pulley-and-cable mechanisms with weights or resistance bands are affordable and safe, avoiding the cost and safety hazards of motorized/PID actuators.",
        "Combining a 6-axis IMU (MPU6050) with a 5 kg bar-type load cell (HX711) captures both movement trajectory and muscular effort simultaneously.",
        "Our proposed Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN) provides real-time exercise-form classification plus independent force-limit monitoring.",
    ], font_size=14.5)
    _add_card(s2, 7.1, 1.35, 5.6, 2.55, "Primary Exercise-Form Classes (4)", [
        "Correct_Form: Controlled flexion meeting target ROM & speed",
        "Incomplete_ROM: Insufficient flexion angle range",
        "Too_Fast: Ballistic / rushed execution with inertial spikes",
        "Wrong_Form: Off-axis sway, shoulder swing, or jerky cable pull",
    ], fill_rgb=ACCENT_BG, border_rgb=BLUE, font_size=12.5)
    _add_card(s2, 7.1, 4.15, 5.6, 2.45, "Independent Force-Limit Monitoring", [
        "Normal_Force: Within configurable safe exercise bounds (6-36 N)",
        "Insufficient_Force: Below target cable tension (< 6 N)",
        "Excessive_Force: Exceeds safe pulling limit (> 36 N)",
        "Kept strictly separate from exercise-form class predictions",
    ], fill_rgb=WARN_BG, border_rgb=RGBColor(0xD9, 0x77, 0x06), font_size=12.5)

    # ---- SLIDE 3: LITERATURE SURVEY ----
    s3 = _new_slide(prs, "2. Literature Survey", "Summary of existing sensor-based physiotherapy & time-series classification approaches", 3, TOTAL)
    _add_table(s3, 0.55, 1.3, 12.2, 5.4,
        ["Study / Approach", "Sensing Modality", "Algorithm", "Strengths", "Limitations"],
        [
            ["Wearable IMU Rehab (e.g., Giggins et al.)", "Single / Multi-IMU", "SVM / Random Forest", "Low cost, portable, interpretable features", "Hand-crafted features miss temporal phase dynamics; no force data"],
            ["Vision / Pose Estimation (MediaPipe / Kinect)", "RGB / Depth Camera", "Skeleton CNN / GCN", "Markerless full-body tracking", "Occlusion, lighting sensitivity, privacy issues, no load measurement"],
            ["Robotic / Motorized Rehab Systems", "Encoders + Torque + DC Motor", "PID / Impedance Control", "Precise automated resistance", "Expensive, bulky, complex safety certifications required"],
            ["Conventional 1D CNN Time-Series Models", "IMU (or Concatenated IMU+Force)", "Standard 1D CNN", "End-to-end feature extraction", "Fixed receptive field, naive modality fusion, limited interpretability"],
            ["TCN & Attention Networks (Bai et al.; SE-Net)", "Multivariate Time-Series", "Dilated TCN + Attention", "Long temporal context, stable gradients", "Rarely tailored with gated multimodal IMU + load-cell fusion on edge"],
        ],
        font_size=11.5,
    )

    # ---- SLIDE 4: RESEARCH GAP ----
    s4 = _new_slide(prs, "3. Research Gap", "Key technical gaps addressed by this project", 4, TOTAL)
    _add_card(s4, 0.6, 1.35, 5.9, 2.55, "Gap 1: Single-Modality Blind Spots", [
        "IMU-only systems cannot verify whether the patient is pulling adequate resistance or overloading the joint.",
        "Load-cell-only systems cannot distinguish off-axis compensatory motion or incomplete ROM reliably.",
    ], font_size=13)
    _add_card(s4, 6.8, 1.35, 5.9, 2.55, "Gap 2: Naive Concatenation in 1D CNNs", [
        "Conventional 1D CNNs stack heterogeneous motion (m/s², °/s) and force (N) channels into one conv stream.",
        "Lacks adaptive weighting when one modality is noisier or more informative for a specific error class.",
    ], font_size=13)
    _add_card(s4, 0.6, 4.2, 5.9, 2.55, "Gap 3: Limited Temporal & Phase Interpretability", [
        "Standard pooling averages across the entire 3-second window, diluting brief peak-flexion or speed-burst cues.",
        "Clinicians need transparent attention and modality-importance explanations.",
    ], font_size=13)
    _add_card(s4, 6.8, 4.2, 5.9, 2.55, "Gap 4: Conflation of Force & Form / Motorized Cost", [
        "Existing prototypes either rely on expensive motorized/PID rigs or misclassify low/high weight as wrong form.",
        "A low-cost manual pulley system with separate form classification and force safety monitoring is needed.",
    ], font_size=13)

    # ---- SLIDE 5: PROBLEM STATEMENT ----
    s5 = _new_slide(prs, "4. Problem Statement", "Core engineering and machine learning challenge", 5, TOTAL)
    _add_card(s5, 0.8, 1.55, 11.7, 2.5, "Problem Definition", [
        "Design and validate an affordable, non-motorized, hardware-integrated physiotherapy monitoring system that acquires synchronized 50 Hz 6-axis IMU (MPU6050) and 5 kg load-cell (HX711) signals via ESP32, accurately classifies elbow-flexion exercise form into four clinical categories (Correct_Form, Incomplete_ROM, Too_Fast, Wrong_Form), independently monitors manual pulley pulling force against configurable limits, and delivers immediate corrective feedback through an OLED display, buzzer, and live application.",
    ], fill_rgb=ACCENT_BG, border_rgb=BLUE, font_size=14.5)
    _add_bullets(s5, 0.9, 4.35, 11.5, 2.5, [
        "Must strictly exclude DC motors, motor drivers, PID controllers, and automatic resistance adjustment.",
        "Must prevent data leakage using strict participant-independent train/validation/test splits and train-only normalization.",
        "Must rigorously benchmark MF-TCAN against SVM, Random Forest, and conventional 1D CNN with honest, unmanipulated metrics.",
    ], font_size=14)

    # ---- SLIDE 6: OBJECTIVES ----
    s6 = _new_slide(prs, "5. Objectives", "Specific measurable engineering and research goals", 6, TOTAL)
    _add_bullets(s6, 0.65, 1.35, 12.0, 5.5, [
        "Objective 1 — Proposed Architecture (MF-TCAN): Develop a dual-branch Multimodal Fusion Temporal Convolutional Attention Network with residual dilated TCN blocks, SE channel attention, additive temporal attention, and adaptive gated fusion.",
        "Objective 2 — ESP32 Synchronized Acquisition: Build 50 Hz ESP32 firmware integrating MPU6050 (I2C GPIO21/22), HX711 5 kg load cell (GPIO32/33, 80 SPS), complementary-filter orientation, calibration/tare, and OLED/buzzer feedback.",
        "Objective 3 — Data Collection & Preprocessing: Build a Python GUI collector, participant-independent preprocessing pipeline (150-sample windows, train-only normalization/augmentation), and clearly labeled synthetic verification dataset.",
        "Objective 4 — Comparative & Ablation Evaluation: Benchmark SVM, Random Forest, 1D CNN, and MF-TCAN across accuracy, F1, latency, size, ablation studies, and 10 live test cases including sensor-fault and uncertain states.",
        "Objective 5 — Live Demo & Embedded Feasibility: Integrate a live MF-TCAN Demo studio into the web app and investigate INT8 quantization + lightweight MFTCAN-Tiny for ESP32 deployment.",
    ], font_size=14.5)

    # ---- SLIDE 7: PROPOSED METHODOLOGY ----
    s7 = _new_slide(prs, "6. Proposed Methodology — MF-TCAN Architecture", "Dual-branch residual dilated TCN with channel/temporal attention and adaptive gated fusion", 7, TOTAL)
    _add_pic(s7, "mf_tcan_architecture.png", left=0.45, top=1.2, width=8.2)
    _add_card(s7, 8.85, 1.25, 4.0, 5.6, "Key Mathematical Stages", [
        "Dilated Conv1D (k=5, d=1,2,4): expands receptive field over 3s window",
        "Residual Skip: H(l) = ReLU(F(H) + Skip(H))",
        "Channel Attn (SE): w = sig(W2 ReLU(W1 GAP(H)))",
        "Temporal Attn: alpha_t = softmax(v^T tanh(Wa h_t))",
        "Adaptive Gate: g = sig(Wg [h_m; h_f] + bg)",
        "Fusion: h = LN(g*h_m + (1-g)*h_f)",
        "Output: Softmax(FC(Dropout(ReLU(FC(h)))))",
    ], fill_rgb=WHITE, border_rgb=BLUE, font_size=11.5)

    # ---- SLIDE 8: BLOCK DIAGRAM ----
    s8 = _new_slide(prs, "7. System Block Diagram", "Complete end-to-end hardware acquisition, MF-TCAN inference, and corrective feedback loop", 8, TOTAL)
    _add_pic(s8, "ppt_system_block_diagram.png", left=0.55, top=1.18, width=12.2)

    # ---- SLIDE 9: HARDWARE AND SOFTWARE DETAILS ----
    s9 = _new_slide(prs, "8. Hardware and Software Details", "Non-motorized manual pulley hardware and full-stack ML software components", 9, TOTAL)
    _add_table(s9, 0.55, 1.3, 6.2, 5.4,
        ["Hardware Component", "Interface / Pins", "Specification / Role"],
        [
            ["ESP32 DevKit", "USB Serial 115200", "240 MHz dual-core MCU, 50 Hz acquisition"],
            ["MPU6050 IMU", "I2C SDA=21, SCL=22", "6-axis accel/gyro (0x68/0x70 compatible)"],
            ["5 kg Bar Load Cell", "HX711 DT=32, SCK=33", "80 SPS mode, calibrated pulling force (N)"],
            ["Manual Pulley Rig", "Mechanical Cable", "Weights/bands ONLY (No Motor / No PID)"],
            ["SSD1306 OLED", "I2C 0x3C (21/22)", "128x64 live form, force, ROM & rep display"],
            ["Piezo Buzzer", "GPIO25", "Auditory alert on wrong form / force limit"],
        ],
        font_size=11,
    )
    _add_card(s9, 7.0, 1.3, 5.75, 5.4, "Software & ML Stack", [
        "Firmware: Arduino C++ / ESP32 Core 3.3.11 (non-blocking 50 Hz loop, complementary filter, tare/cal commands)",
        "Deep Learning: PyTorch (CPU) — MF-TCAN, 1D CNN, Ablation models, INT8 quantization",
        "Classical ML: scikit-learn (RBF-SVM, Random Forest, GroupKFold CV)",
        "Signal Processing: SciPy Butterworth LPF, NumPy windowing, Pandas CSV logs",
        "Desktop Apps: Tkinter + Matplotlib real-time data collector & live serial inference app",
        "Web Application: FastAPI backend + React/Vite frontend with interactive MF-TCAN Demo page",
    ], fill_rgb=WHITE, border_rgb=TEAL, font_size=12.5)

    # ---- SLIDE 10: SYSTEM DESIGN AND IMPLEMENTATION ----
    s10 = _new_slide(prs, "9. System Design and Implementation", "Integrated edge-to-laptop workflow and interactive MF-TCAN Demo Studio", 10, TOTAL)
    _add_pic(s10, "ppt_hardware_and_pipeline.png", left=0.55, top=1.18, width=12.2)
    _add_card(s10, 0.55, 5.95, 12.2, 1.05, "Implementation Highlights", [
        "Strict participant-independent splitting (8 train / 2 val / 2 test participants; 576 synthetic repetitions) | Train-only normalization & augmentation | Independent Force-Limit Monitor (6-36 N) | Interactive Web Demo Page (/api/demo/*)",
    ], fill_rgb=ACCENT_BG, border_rgb=BLUE, font_size=11.5)

    # ---- SLIDE 11: RESULTS AND DISCUSSION ----
    s11 = _new_slide(prs, "10. Results and Discussion", "Live test cases, MF-TCAN attention interpretability, and adaptive modality fusion", 11, TOTAL)
    _add_pic(s11, "live_test_cases_summary.png", left=0.45, top=1.22, width=6.2)
    _add_pic(s11, "mf_tcan_fusion_weights.png", left=6.85, top=1.22, width=5.95)
    _add_card(s11, 0.45, 5.05, 12.35, 1.95, "Key Discussion Points (Fabricated Dataset Verification)", [
        "All 4 models achieved 100% accuracy on the clean participant-independent fabricated split, confirming clean separability of the synthetic protocol.",
        "MF-TCAN dynamically adapts modality weights per error class: higher Motion weight for Incomplete_ROM (53.1%) & Too_Fast (52.8%), and higher Force weight for Wrong_Form (52.2%).",
        "10 Live Test Cases verified separation of exercise form from force warnings (e.g., TC07 flags Excessive_Force 42.7 N while keeping Correct_Form; TC10 flags Sensor_Fault).",
    ], fill_rgb=WHITE, border_rgb=TEAL, font_size=11.8)

    # ---- SLIDE 12: COMPARISON AND PERFORMANCE ANALYSIS (ALL 4 MODELS + ABLATION) ----
    s12 = _new_slide(prs, "11. Comparison and Performance Analysis (4 Algorithms & Ablation)", "Measured performance across SVM, Random Forest, 1D CNN, MF-TCAN, and modality ablation", 12, TOTAL)
    m_rows = []
    for m in ("SVM", "Random Forest", "1D CNN", "MF-TCAN"):
        r = summary["models"][m]
        m_rows.append([
            m,
            f"{r['accuracy']*100:.2f}%",
            f"{r['macro_f1']*100:.2f}%",
            f"{r['inference_time_ms']:.3f} ms",
            f"{r['training_time_s']:.2f} s",
            f"{r['model_size_kb']:.1f} KB",
            f"{r['trainable_params']:,}",
        ])
    _add_table(s12, 0.5, 1.2, 12.3, 2.35,
        ["Algorithm", "Accuracy", "Macro F1", "Inference Latency", "Training Time", "Model Size", "Params"],
        m_rows, font_size=11.5
    )
    _add_pic(s12, "ablation_modality_f1.png", left=0.5, top=3.72, width=4.0)
    _add_pic(s12, "ablation_architecture_f1.png", left=4.65, top=3.72, width=4.0)
    _add_pic(s12, "inference_time_comparison.png", left=8.8, top=3.72, width=4.0)

    # ---- SLIDE 13: HEAD-TO-HEAD 1D CNN vs MF-TCAN ANALYSIS (FABRICATED DATASET) ----
    s13 = _new_slide(prs, "12. Deep Comparison: 1D CNN vs. Proposed MF-TCAN (Fabricated Dataset)", "Accuracy, noise robustness, convergence, force-dropout resilience, and architectural analysis", 13, TOTAL)
    _add_pic(s13, "ppt_cnn_vs_mftcan_comparison.png", left=0.4, top=1.18, width=8.25)

    cnn_r = summary["models"]["1D CNN"]
    mf_r = summary["models"]["MF-TCAN"]
    n_idx = -1  # highest noise level sigma=1.25
    _add_table(s13, 8.8, 1.25, 4.1, 3.6,
        ["Criterion", "1D CNN", "MF-TCAN"],
        [
            ["Clean Acc / F1", f"{cnn_r['accuracy']*100:.1f}%", f"{mf_r['accuracy']*100:.1f}%"],
            ["Noise sigma=1.25 F1", f"{robust['cnn_macro_f1'][n_idx]*100:.1f}%", f"{robust['mftcan_macro_f1'][n_idx]*100:.1f}%"],
            ["Force-Dropout F1", f"{robust['force_dropout_f1']['1D CNN']*100:.1f}%", f"{robust['force_dropout_f1']['MF-TCAN']*100:.1f}%"],
            ["Inference Latency", f"{cnn_r['inference_time_ms']:.2f} ms", f"{mf_r['inference_time_ms']:.2f} ms"],
            ["Parameters", f"{cnn_r['trainable_params']:,}", f"{mf_r['trainable_params']:,}"],
            ["INT8 Tiny Size", "N/A", f"{embedded['mf_tcan_tiny']['int8_size_kb']:.1f} KB"],
            ["Interpretability", "Black-box", "Attn + Gate"],
        ],
        font_size=10.5,
    )
    _add_card(s13, 8.8, 5.0, 4.1, 2.0, "Analysis Takeaway", [
        "Both hit 100% on clean synthetic data; MF-TCAN adds phase-level temporal attention, SE channel focus, and gated fusion.",
        "Real-time latency (2.75 ms) easily supports 50 Hz (20 ms/sample) streaming.",
    ], fill_rgb=ACCENT_BG, border_rgb=BLUE, font_size=10.5)

    # ---- SLIDE 14: CONCLUSION AND FUTURE SCOPE ----
    s14 = _new_slide(prs, "13. Conclusion and Future Scope", "Summary of achievements, honest deployment status, and next clinical milestones", 14, TOTAL)
    _add_card(s14, 0.55, 1.35, 5.95, 5.4, "Conclusion", [
        "Built a complete non-motorized ESP32 + MPU6050 + HX711 physiotherapy monitoring system with manual pulley resistance and OLED/buzzer feedback.",
        "Developed and mathematically formalized MF-TCAN with dual residual dilated TCN branches, SE channel attention, temporal attention, and adaptive gated fusion.",
        "Verified full end-to-end software pipeline on a clearly separated fabricated dataset (4 models, 4-fold GroupKFold CV, ablation studies, 10 live test cases, and React Demo studio).",
        "Evaluated INT8 quantization & MFTCAN-Tiny (12.8 KB INT8, ~62 KB est. arena) while honestly reporting that on-chip ESP32 TFLM flashing remains pending ESP-NN integration.",
    ], fill_rgb=WHITE, border_rgb=BLUE, font_size=12.8)
    _add_card(s14, 6.8, 1.35, 5.95, 5.4, "Future Scope", [
        "Collect IRB-approved multi-participant real hardware datasets across elbow, shoulder, and knee rehabilitation exercises using data_collector_gui.py.",
        "Compile and benchmark MFTCAN-Tiny directly on ESP32-D0WD-V3 using esp-tflite-micro with ESP-NN SIMD kernels.",
        "Add wireless BLE / Wi-Fi telemetry and mobile Android deployment via the integrated Capacitor frontend.",
        "Extend clinician dashboards with longitudinal ROM recovery tracking and personalized force prescriptions.",
    ], fill_rgb=WHITE, border_rgb=TEAL, font_size=12.8)

    # ---- SLIDE 15: REFERENCES ----
    s15 = _new_slide(prs, "14. References", "Key literature supporting TCN, attention, multimodal fusion, and wearable physiotherapy", 15, TOTAL)
    _add_bullets(s15, 0.6, 1.3, 12.1, 5.6, [
        "[1] S. Bai, J. Z. Kolter, and V. Koltun, 'An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling,' arXiv:1803.01271, 2018.",
        "[2] J. Hu, L. Shen, and G. Sun, 'Squeeze-and-Excitation Networks,' Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 7132–7141, 2018.",
        "[3] D. Bahdanau, K. Cho, and Y. Bengio, 'Neural Machine Translation by Jointly Learning to Align and Translate,' ICLR, 2015 (Additive Attention).",
        "[4] O. M. Giggins, K. T. Sweeney, and B. Caulfield, 'Rehabilitation Exercise Assessment Using Inertial Sensors: A Cross-Sectional Analytical Study,' J. NeuroEngineering & Rehabilitation, vol. 11, 2014.",
        "[5] J. Arevalo, T. Solorio, M. Montes-y-Gomez, and F. A. Gonzalez, 'Gated Multimodal Units for Information Fusion,' ICLR Workshop, 2017.",
        "[6] R. David et al., 'TensorFlow Lite Micro: Embedded Machine Learning for TinyML Systems,' Proc. MLSys, vol. 3, pp. 800–811, 2021.",
        "[7] Espressif Systems, 'ESP32 Series Datasheet' & InvenSense, 'MPU-6050 Six-Axis MEMS MotionTracking Device Datasheet' & Avia Semiconductor, 'HX711 24-Bit ADC for Weigh Scales.'",
    ], font_size=13.5)

    out_pptx = DOCS_DIR / "MF_TCAN_Physiotherapy_Presentation.pptx"
    prs.save(str(out_pptx))
    print(f"Generated 15-slide PowerPoint presentation -> {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    build_presentation()
