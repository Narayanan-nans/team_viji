"""End-to-End Training, Participant-Independent Evaluation, Ablation Study, and Visualization Pipeline."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    ALT_WINDOW_SIZES,
    CLASSES,
    DATASET_DIR,
    DATASET_PROVENANCE,
    FIGURES_DIR,
    MODELS_DIR,
    MULTI_SEEDS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    WINDOW_SIZE,
)
from .models import (
    BasicTCN,
    Conventional1DCNN,
    MFTCAN,
    MFTCANModalityOnly,
    TCNMultimodalFusion,
    TCNTemporalAttention,
    count_parameters,
    estimate_macs,
)
from .preprocessing import (
    MultimodalNormalizer,
    augment_training_windows,
    build_window_dataset,
    extract_tabular_features,
    participant_independent_split,
)
from .synthetic_dataset import generate_synthetic_dataset

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_torch_model(
    model: nn.Module,
    xm_train: np.ndarray,
    xf_train: np.ndarray,
    y_train: np.ndarray,
    xm_val: np.ndarray,
    xf_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 38,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    patience: int = 9,
    seed: int = RANDOM_SEED,
) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    """Train a PyTorch model with class-balanced CE loss, LR scheduler, and early stopping."""
    set_seed(seed)
    device = torch.device("cpu")
    model = model.to(device)

    # Class balancing weights
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(np.float32)
    weights = len(y_train) / (len(CLASSES) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    train_ds = TensorDataset(
        torch.tensor(xm_train, dtype=torch.float32),
        torch.tensor(xf_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    xm_v = torch.tensor(xm_val, dtype=torch.float32)
    xf_v = torch.tensor(xf_val, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.long)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for bm, bf, by in train_loader:
            optimizer.zero_grad()
            logits = model(bm, bf)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(by)
            tr_correct += int((logits.argmax(dim=1) == by).sum().item())
            tr_total += len(by)

        model.eval()
        with torch.no_grad():
            v_logits = model(xm_v, xf_v)
            v_loss = float(criterion(v_logits, y_v).item())
            v_acc = float((v_logits.argmax(dim=1) == y_v).float().mean().item())

        history["train_loss"].append(tr_loss / max(tr_total, 1))
        history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_correct / max(tr_total, 1))
        history["val_acc"].append(v_acc)
        scheduler.step(v_loss)

        if v_loss < best_val_loss - 1e-4:
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history, train_time


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    per_class = {
        CLASSES[i]: {
            "precision": float(per_p[i]),
            "recall": float(per_r[i]),
            "f1": float(per_f1[i]),
            "support": int(per_sup[i]),
        }
        for i in range(len(CLASSES))
    }
    return {
        "accuracy": acc,
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "report_text": classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0),
    }


def measure_torch_inference_ms(model: nn.Module, xm: np.ndarray, xf: np.ndarray, runs: int = 40) -> float:
    model.eval()
    s_m = torch.tensor(xm[:1], dtype=torch.float32)
    s_f = torch.tensor(xf[:1], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(5):
            model(s_m, s_f)
        t0 = time.perf_counter()
        for _ in range(runs):
            model(s_m, s_f)
        elapsed = (time.perf_counter() - t0) * 1000.0 / runs
    return float(elapsed)


def measure_sklearn_inference_ms(model, x_feat: np.ndarray, runs: int = 40) -> float:
    sample = x_feat[:1]
    for _ in range(5):
        model.predict(sample)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(sample)
    return float((time.perf_counter() - t0) * 1000.0 / runs)


def plot_metric_bar(models: List[str], values: List[float], title: str, ylabel: str, out_name: str, fmt: str = "{:.4f}") -> None:
    colors = ["#4E79A7", "#59A14F", "#F28E2B", "#E15759"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(models, values, color=colors[: len(models)], edgecolor="#222", linewidth=0.8, width=0.56)
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ymax = max(values) * 1.18 if max(values) > 0 else 1.0
    if ylabel.lower().endswith("score") or "accuracy" in ylabel.lower():
        ax.set_ylim(0.0, min(1.08, max(1.02, ymax)))
    else:
        ax.set_ylim(0.0, ymax)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ymax * 0.02, fmt.format(v), ha="center", va="bottom", fontweight="bold", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, title: str, out_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar=True)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name)
    plt.close(fig)


def plot_dl_training_curves(cnn_hist: Dict, mftcan_hist: Dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(cnn_hist["train_acc"], "--", label="1D CNN Train", color="#F28E2B")
    axes[0].plot(cnn_hist["val_acc"], "-", label="1D CNN Val", color="#F28E2B", linewidth=2)
    axes[0].plot(mftcan_hist["train_acc"], "--", label="MF-TCAN Train", color="#E15759")
    axes[0].plot(mftcan_hist["val_acc"], "-", label="MF-TCAN Val", color="#E15759", linewidth=2)
    axes[0].set_title("Training & Validation Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.35)
    axes[0].legend()

    axes[1].plot(cnn_hist["train_loss"], "--", label="1D CNN Train", color="#F28E2B")
    axes[1].plot(cnn_hist["val_loss"], "-", label="1D CNN Val", color="#F28E2B", linewidth=2)
    axes[1].plot(mftcan_hist["train_loss"], "--", label="MF-TCAN Train", color="#E15759")
    axes[1].plot(mftcan_hist["val_loss"], "-", label="MF-TCAN Val", color="#E15759", linewidth=2)
    axes[1].set_title("Training & Validation Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "dl_training_curves.png")
    plt.close(fig)


def plot_rf_feature_importance(rf_model: RandomForestClassifier, feat_names: List[str], top_k: int = 15) -> None:
    imp = rf_model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh([feat_names[i] for i in idx][::-1], imp[idx][::-1], color="#59A14F", edgecolor="#222")
    ax.set_title("Random Forest Top-15 Multimodal Feature Importances", fontweight="bold")
    ax.set_xlabel("Gini Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "rf_feature_importance.png")
    plt.close(fig)


def plot_mftcan_interpretability(model: MFTCAN, xm_test: np.ndarray, xf_test: np.ndarray, y_test: np.ndarray) -> Dict[str, object]:
    model.eval()
    with torch.no_grad():
        _, interp = model(
            torch.tensor(xm_test, dtype=torch.float32),
            torch.tensor(xf_test, dtype=torch.float32),
            return_interpretability=True,
        )
    m_ta = interp["motion_temporal_attn"].numpy()  # (N, T)
    f_ta = interp["force_temporal_attn"].numpy()   # (N, T)
    m_ca = interp["motion_channel_attn"].numpy()   # (N, C_m)
    gate = interp["fusion_gate"].numpy()           # (N, D)

    # 1. Temporal attention per class
    t_axis = np.linspace(0.0, 3.0, m_ta.shape[1])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for c_idx, cname in enumerate(CLASSES):
        mask = y_test == c_idx
        if mask.any():
            ax.plot(t_axis, m_ta[mask].mean(axis=0), label=f"{cname} (Motion)", linewidth=2)
    ax.set_title("MF-TCAN Temporal Attention Weights Across Exercise Phase", fontweight="bold")
    ax.set_xlabel("Time in Window (s)")
    ax.set_ylabel("Mean Attention Weight")
    ax.grid(alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "mf_tcan_temporal_attention.png")
    plt.close(fig)

    # 2. Channel importance (top 16 motion TCN channels + mean force channel importance)
    ch_mean = m_ca.mean(axis=0)
    top_ch = np.argsort(ch_mean)[::-1][:16]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar([f"Ch{i}" for i in top_ch], ch_mean[top_ch], color="#4E79A7", edgecolor="#222")
    ax.set_title("MF-TCAN Channel Attention (SE) Importance — Top 16 Motion Feature Maps", fontweight="bold")
    ax.set_ylabel("Mean Sigmoid Gate Weight")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "mf_tcan_channel_importance.png")
    plt.close(fig)

    # 3. Motion vs Force adaptive fusion weights per class
    motion_w_per_class, force_w_per_class = [], []
    for c_idx in range(len(CLASSES)):
        mask = y_test == c_idx
        mw = float(gate[mask].mean()) if mask.any() else 0.5
        motion_w_per_class.append(mw)
        force_w_per_class.append(1.0 - mw)

    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.bar(x - 0.18, motion_w_per_class, 0.35, label="Motion Branch Gate (g)", color="#4E79A7", edgecolor="#222")
    ax.bar(x + 0.18, force_w_per_class, 0.35, label="Force Branch Gate (1 - g)", color="#E15759", edgecolor="#222")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Adaptive Gate Weight")
    ax.set_title("MF-TCAN Adaptive Gated Multimodal Fusion Weights by Class", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "mf_tcan_fusion_weights.png")
    plt.close(fig)

    return {
        "mean_motion_gate": float(gate.mean()),
        "mean_force_gate": float(1.0 - gate.mean()),
        "per_class_motion_gate": {CLASSES[i]: motion_w_per_class[i] for i in range(len(CLASSES))},
        "per_class_force_gate": {CLASSES[i]: force_w_per_class[i] for i in range(len(CLASSES))},
    }


def plot_mftcan_architecture() -> None:
    """Draw a clean publication-grade block diagram of the proposed MF-TCAN architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#E8F1FA", ec="#2B5B84", fs=8.8):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#1A2530")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    ax.text(50, 59, "Proposed MF-TCAN: Multimodal Fusion Temporal Convolutional Attention Network", ha="center", fontsize=12.5, fontweight="bold", color="#102A43")

    # Motion branch (top)
    box(2, 38, 15, 11, "MPU6050 Motion\n(T=150, C=6)\nAx,Ay,Az,Gx,Gy,Gz", fc="#DCEEFB")
    box(21, 38, 22, 11, "Residual Dilated TCN\nBlock 1 (d=1, 32ch)\nBlock 2 (d=2, 48ch)\nBlock 3 (d=4, 48ch)", fc="#B6E0FE")
    box(47, 38, 14, 11, "Channel Attn\n(SE Block)\n48 -> 12 -> 48", fc="#D3F9D8", ec="#2B8A3E")
    box(65, 38, 13, 11, "Temporal Attn\nPooling\n(h_m: 48-d)", fc="#FFF3BF", ec="#E67700")

    # Force branch (bottom)
    box(2, 14, 15, 11, "HX711 Load Cell\n(T=150, C=2)\nForce (N), dF/dt", fc="#FFE3E3", ec="#C92A2A")
    box(21, 14, 22, 11, "Lightweight TCN\nConv1d (d=1, 16ch)\nConv1d (d=2, 24ch)", fc="#FFC9C9", ec="#C92A2A")
    box(47, 14, 14, 11, "Channel Attn\n(SE Block)\n24 -> 6 -> 24", fc="#D3F9D8", ec="#2B8A3E")
    box(65, 14, 13, 11, "Temporal Attn\nPooling\n(h_f: 24-d)", fc="#FFF3BF", ec="#E67700")

    # Fusion & Head
    box(82, 26, 16, 12, "Adaptive Gated\nFusion\ng = sig(W[h_m;h_f])\nh = g*h_m+(1-g)*h_f", fc="#E5DBFF", ec="#5F3DC4")
    box(82, 6, 16, 12, "FC(48->32)+Drop\nFC(32->4)\nSoftmax Output\n(4 Form Classes)", fc="#C3FAE8", ec="#087F5B")

    # Independent force monitor note
    box(2, 2, 74, 7.5, "Independent Force-Limit Monitor (Parallel Safety Check): Normal_Force / Insufficient_Force / Excessive_Force\nSent with Form Class to ESP32 OLED Display & Buzzer (Manual Pulley Resistance — No Motor / No PID)", fc="#F8F9FA", ec="#495057", fs=8.2)

    for (x1, y1, x2, y2) in [
        (17.6, 43.5, 20.4, 43.5), (43.6, 43.5, 46.4, 43.5), (61.6, 43.5, 64.4, 43.5),
        (17.6, 19.5, 20.4, 19.5), (43.6, 19.5, 46.4, 19.5), (61.6, 19.5, 64.4, 19.5),
        (78.6, 43.5, 81.4, 34.5), (78.6, 19.5, 81.4, 29.5), (90.0, 25.4, 90.0, 18.6),
    ]:
        arrow(x1, y1, x2, y2)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "mf_tcan_architecture.png")
    plt.close(fig)


def run_full_pipeline() -> Dict[str, object]:
    print("=== Step 1: Generating Clearly Labeled Synthetic Dataset ===")
    df, ds_meta = generate_synthetic_dataset(n_participants=12, reps_per_class_per_participant=12, seed=RANDOM_SEED)

    print("=== Step 2: Preprocessing & Participant-Independent Split ===")
    data = build_window_dataset(df, window_size=WINDOW_SIZE)
    tr_idx, val_idx, te_idx = participant_independent_split(data["participants"])

    norm = MultimodalNormalizer().fit(data["X_motion"][tr_idx], data["X_force"][tr_idx])
    norm.save(MODELS_DIR / "normalization_params.json")

    xm_tr, xf_tr = norm.transform(data["X_motion"][tr_idx], data["X_force"][tr_idx])
    xm_val, xf_val = norm.transform(data["X_motion"][val_idx], data["X_force"][val_idx])
    xm_te, xf_te = norm.transform(data["X_motion"][te_idx], data["X_force"][te_idx])
    y_tr, y_val, y_te = data["y"][tr_idx], data["y"][val_idx], data["y"][te_idx]

    # Train-only realistic augmentation
    xm_tr_aug, xf_tr_aug, y_tr_aug = augment_training_windows(xm_tr, xf_tr, y_tr, seed=RANDOM_SEED, factor=2)

    # Tabular multimodal features for SVM & RF (fit on train+val or train only; here train only for strict parity)
    X_feat_tr, feat_names = extract_tabular_features(xm_tr_aug, xf_tr_aug)
    X_feat_te, _ = extract_tabular_features(xm_te, xf_te)

    results: Dict[str, Dict] = {}

    # 1. SVM
    print("=== Training SVM ===")
    t0 = time.perf_counter()
    svm_clf = make_pipeline(StandardScaler(), SVC(C=4.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=RANDOM_SEED))
    svm_clf.fit(X_feat_tr, y_tr_aug)
    svm_train_time = time.perf_counter() - t0
    svm_pred = svm_clf.predict(X_feat_te)
    svm_path = MODELS_DIR / "svm.joblib"
    joblib.dump(svm_clf, svm_path)
    svm_eval = eval_predictions(y_te, svm_pred)
    results["SVM"] = {
        **svm_eval,
        "inference_time_ms": measure_sklearn_inference_ms(svm_clf, X_feat_te),
        "training_time_s": float(svm_train_time),
        "model_size_kb": float(svm_path.stat().st_size / 1024.0),
        "trainable_params": int(svm_clf.named_steps["svc"].support_vectors_.size),
        "memory_mb": float(svm_path.stat().st_size / (1024.0 * 1024.0) * 3.5),
    }

    # 2. Random Forest
    print("=== Training Random Forest ===")
    t0 = time.perf_counter()
    rf_clf = RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    rf_clf.fit(X_feat_tr, y_tr_aug)
    rf_train_time = time.perf_counter() - t0
    rf_pred = rf_clf.predict(X_feat_te)
    rf_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(rf_clf, rf_path)
    rf_eval = eval_predictions(y_te, rf_pred)
    results["Random Forest"] = {
        **rf_eval,
        "inference_time_ms": measure_sklearn_inference_ms(rf_clf, X_feat_te),
        "training_time_s": float(rf_train_time),
        "model_size_kb": float(rf_path.stat().st_size / 1024.0),
        "trainable_params": int(sum(est.tree_.node_count for est in rf_clf.estimators_)),
        "memory_mb": float(rf_path.stat().st_size / (1024.0 * 1024.0) * 3.0),
    }

    # 3. Conventional 1D CNN
    print("=== Training Conventional 1D CNN ===")
    cnn_model, cnn_hist, cnn_train_time = train_torch_model(
        Conventional1DCNN(in_channels=8, num_classes=len(CLASSES)),
        xm_tr_aug, xf_tr_aug, y_tr_aug, xm_val, xf_val, y_val, epochs=38, seed=RANDOM_SEED
    )
    with torch.no_grad():
        cnn_pred = cnn_model(torch.tensor(xm_te), torch.tensor(xf_te)).argmax(dim=1).numpy()
    cnn_path = MODELS_DIR / "cnn_1d.pt"
    torch.save(cnn_model.state_dict(), cnn_path)
    cnn_eval = eval_predictions(y_te, cnn_pred)
    cnn_params = count_parameters(cnn_model)
    results["1D CNN"] = {
        **cnn_eval,
        "inference_time_ms": measure_torch_inference_ms(cnn_model, xm_te, xf_te),
        "training_time_s": float(cnn_train_time),
        "model_size_kb": float(cnn_path.stat().st_size / 1024.0),
        "trainable_params": int(cnn_params),
        "macs": int(estimate_macs(cnn_model, WINDOW_SIZE)),
        "memory_mb": float((cnn_params * 4 * 6) / (1024.0 * 1024.0) + 0.4),
    }

    # 4. Proposed MF-TCAN
    print("=== Training Proposed MF-TCAN ===")
    mftcan_model, mftcan_hist, mftcan_train_time = train_torch_model(
        MFTCAN(motion_channels=6, force_channels=2, num_classes=len(CLASSES)),
        xm_tr_aug, xf_tr_aug, y_tr_aug, xm_val, xf_val, y_val, epochs=42, seed=RANDOM_SEED
    )
    with torch.no_grad():
        mftcan_pred = mftcan_model(torch.tensor(xm_te), torch.tensor(xf_te)).argmax(dim=1).numpy()
    mftcan_path = MODELS_DIR / "mf_tcan.pt"
    torch.save(mftcan_model.state_dict(), mftcan_path)
    mftcan_eval = eval_predictions(y_te, mftcan_pred)
    mftcan_params = count_parameters(mftcan_model)
    results["MF-TCAN"] = {
        **mftcan_eval,
        "inference_time_ms": measure_torch_inference_ms(mftcan_model, xm_te, xf_te),
        "training_time_s": float(mftcan_train_time),
        "model_size_kb": float(mftcan_path.stat().st_size / 1024.0),
        "trainable_params": int(mftcan_params),
        "macs": int(estimate_macs(mftcan_model, WINDOW_SIZE)),
        "memory_mb": float((mftcan_params * 4 * 6) / (1024.0 * 1024.0) + 0.5),
    }

    # Save individual classification reports
    for name, res in results.items():
        slug = name.lower().replace(" ", "_").replace("-", "_")
        (REPORTS_DIR / f"{slug}_classification_report.txt").write_text(
            f"Model: {name}\nDataset: {DATASET_PROVENANCE}\n\n{res['report_text']}\n",
            encoding="utf-8",
        )

    # Multi-seed stability check for MF-TCAN
    print("=== Running Multi-Seed Stability & 4-Fold Participant-Grouped CV for MF-TCAN ===")
    multi_seed_scores = []
    for s in MULTI_SEEDS:
        m_s, _, _ = train_torch_model(MFTCAN(), xm_tr_aug, xf_tr_aug, y_tr_aug, xm_val, xf_val, y_val, epochs=30, seed=s)
        with torch.no_grad():
            p_s = m_s(torch.tensor(xm_te), torch.tensor(xf_te)).argmax(dim=1).numpy()
        ev_s = eval_predictions(y_te, p_s)
        multi_seed_scores.append({"seed": s, "accuracy": ev_s["accuracy"], "macro_f1": ev_s["macro_f1"]})

    # Participant-grouped 4-fold CV for MF-TCAN
    gkf = GroupKFold(n_splits=4)
    cv_scores = []
    for fold, (f_tr, f_te) in enumerate(gkf.split(data["X_motion"], data["y"], groups=data["participants"]), start=1):
        fnorm = MultimodalNormalizer().fit(data["X_motion"][f_tr], data["X_force"][f_tr])
        fxm_tr, fxf_tr = fnorm.transform(data["X_motion"][f_tr], data["X_force"][f_tr])
        fxm_te, fxf_te = fnorm.transform(data["X_motion"][f_te], data["X_force"][f_te])
        m_cv, _, _ = train_torch_model(
            MFTCAN(), fxm_tr, fxf_tr, data["y"][f_tr], fxm_te, fxf_te, data["y"][f_te], epochs=28, seed=RANDOM_SEED + fold
        )
        with torch.no_grad():
            p_cv = m_cv(torch.tensor(fxm_te), torch.tensor(fxf_te)).argmax(dim=1).numpy()
        ev_cv = eval_predictions(data["y"][f_te], p_cv)
        cv_scores.append({"fold": fold, "accuracy": ev_cv["accuracy"], "macro_f1": ev_cv["macro_f1"]})

    # Architecture Ablation Study
    print("=== Running Architecture & Modality Ablation Studies ===")
    ablation_arch = {
        "1D CNN": {"accuracy": results["1D CNN"]["accuracy"], "macro_f1": results["1D CNN"]["macro_f1"], "params": results["1D CNN"]["trainable_params"]},
    }
    for ab_name, ab_cls in [
        ("Basic TCN", BasicTCN),
        ("TCN + Temporal Attn", TCNTemporalAttention),
        ("TCN + Multimodal Fusion", TCNMultimodalFusion),
    ]:
        ab_m, _, _ = train_torch_model(ab_cls(), xm_tr_aug, xf_tr_aug, y_tr_aug, xm_val, xf_val, y_val, epochs=35, seed=RANDOM_SEED)
        with torch.no_grad():
            ab_p = ab_m(torch.tensor(xm_te), torch.tensor(xf_te)).argmax(dim=1).numpy()
        ab_ev = eval_predictions(y_te, ab_p)
        ablation_arch[ab_name] = {"accuracy": ab_ev["accuracy"], "macro_f1": ab_ev["macro_f1"], "params": count_parameters(ab_m)}
    ablation_arch["Complete MF-TCAN"] = {
        "accuracy": results["MF-TCAN"]["accuracy"],
        "macro_f1": results["MF-TCAN"]["macro_f1"],
        "params": results["MF-TCAN"]["trainable_params"],
    }

    # Modality Ablation Study
    ablation_mod = {}
    for mod_label, mod_mode in [("MPU6050 Only", "motion_only"), ("Load Cell Only", "force_only")]:
        mm, _, _ = train_torch_model(MFTCANModalityOnly(mode=mod_mode), xm_tr_aug, xf_tr_aug, y_tr_aug, xm_val, xf_val, y_val, epochs=35, seed=RANDOM_SEED)
        with torch.no_grad():
            mp = mm(torch.tensor(xm_te), torch.tensor(xf_te)).argmax(dim=1).numpy()
        mev = eval_predictions(y_te, mp)
        ablation_mod[mod_label] = {"accuracy": mev["accuracy"], "macro_f1": mev["macro_f1"]}
    ablation_mod["MPU6050 + Load Cell (MF-TCAN)"] = {
        "accuracy": results["MF-TCAN"]["accuracy"],
        "macro_f1": results["MF-TCAN"]["macro_f1"],
    }

    # Alternative window-length sensitivity study
    print("=== Evaluating Alternative Window Lengths (100, 150, 200 samples) ===")
    win_results = {}
    for wlen in ALT_WINDOW_SIZES:
        wdata = build_window_dataset(df, window_size=wlen)
        wnorm = MultimodalNormalizer().fit(wdata["X_motion"][tr_idx], wdata["X_force"][tr_idx])
        wxm_tr, wxf_tr = wnorm.transform(wdata["X_motion"][tr_idx], wdata["X_force"][tr_idx])
        wxm_val, wxf_val = wnorm.transform(wdata["X_motion"][val_idx], wdata["X_force"][val_idx])
        wxm_te, wxf_te = wnorm.transform(wdata["X_motion"][te_idx], wdata["X_force"][te_idx])
        wm, _, _ = train_torch_model(MFTCAN(), wxm_tr, wxf_tr, wdata["y"][tr_idx], wxm_val, wxf_val, wdata["y"][val_idx], epochs=28, seed=RANDOM_SEED)
        with torch.no_grad():
            wp = wm(torch.tensor(wxm_te), torch.tensor(wxf_te)).argmax(dim=1).numpy()
        wev = eval_predictions(wdata["y"][te_idx], wp)
        win_results[f"{wlen}_samples_{wlen/50:.1f}s"] = {"window_size": wlen, "duration_s": wlen / 50.0, "accuracy": wev["accuracy"], "macro_f1": wev["macro_f1"]}

    # Generate ALL required high-res PNG charts
    print("=== Generating High-Resolution PNG Figures ===")
    model_names = ["SVM", "Random Forest", "1D CNN", "MF-TCAN"]
    plot_metric_bar(model_names, [results[m]["accuracy"] for m in model_names], "Accuracy Comparison (All 4 Algorithms)", "Accuracy", "accuracy_comparison.png")
    plot_metric_bar(model_names, [results[m]["macro_precision"] for m in model_names], "Macro Precision Comparison (All 4 Algorithms)", "Macro Precision", "precision_comparison.png")
    plot_metric_bar(model_names, [results[m]["macro_recall"] for m in model_names], "Macro Recall Comparison (All 4 Algorithms)", "Macro Recall", "recall_comparison.png")
    plot_metric_bar(model_names, [results[m]["macro_f1"] for m in model_names], "Macro F1-Score Comparison (All 4 Algorithms)", "Macro F1-Score", "f1_comparison.png")
    plot_metric_bar(model_names, [results[m]["inference_time_ms"] for m in model_names], "Inference Latency Comparison (Single Window)", "Inference Time (ms)", "inference_time_comparison.png", fmt="{:.3f} ms")
    plot_metric_bar(model_names, [results[m]["training_time_s"] for m in model_names], "Training Time Comparison", "Training Time (s)", "training_time_comparison.png", fmt="{:.2f} s")
    plot_metric_bar(model_names, [results[m]["model_size_kb"] for m in model_names], "Serialized Model Size Comparison", "Model Size (KB)", "model_size_comparison.png", fmt="{:.1f} KB")
    plot_metric_bar(model_names, [results[m]["memory_mb"] for m in model_names], "Estimated Runtime Memory Footprint", "Memory (MB)", "memory_comparison.png", fmt="{:.2f} MB")

    for name in model_names:
        slug = name.lower().replace(" ", "_").replace("-", "_")
        plot_confusion_matrix(np.array(results[name]["confusion_matrix"]), f"Confusion Matrix — {name}", f"confusion_matrix_{slug}.png")

    plot_dl_training_curves(cnn_hist, mftcan_hist)
    plot_rf_feature_importance(rf_clf, feat_names)
    interp_summary = plot_mftcan_interpretability(mftcan_model, xm_te, xf_te, y_te)
    plot_mftcan_architecture()

    # Ablation charts
    arch_keys = list(ablation_arch.keys())
    plot_metric_bar(arch_keys, [ablation_arch[k]["accuracy"] for k in arch_keys], "Architecture Ablation Study — Accuracy", "Accuracy", "ablation_architecture_accuracy.png")
    plot_metric_bar(arch_keys, [ablation_arch[k]["macro_f1"] for k in arch_keys], "Architecture Ablation Study — Macro F1-Score", "Macro F1-Score", "ablation_architecture_f1.png")

    mod_keys = list(ablation_mod.keys())
    plot_metric_bar(mod_keys, [ablation_mod[k]["accuracy"] for k in mod_keys], "Modality Ablation Study — Accuracy", "Accuracy", "ablation_modality_accuracy.png")
    plot_metric_bar(mod_keys, [ablation_mod[k]["macro_f1"] for k in mod_keys], "Modality Ablation Study — Macro F1-Score", "Macro F1-Score", "ablation_modality_f1.png")

    # Window length chart
    w_keys = [f"{w} ({w/50:.1f}s)" for w in ALT_WINDOW_SIZES]
    w_vals = [win_results[f"{w}_samples_{w/50:.1f}s"]["macro_f1"] for w in ALT_WINDOW_SIZES]
    plot_metric_bar(w_keys, w_vals, "Window Length Sensitivity (MF-TCAN Macro F1)", "Macro F1-Score", "window_length_comparison.png")

    # Determine best model strictly by measured Macro F1 (tie-break Accuracy)
    best_model = max(model_names, key=lambda m: (results[m]["macro_f1"], results[m]["accuracy"]))

    # Save combined comparison CSV & JSON
    comp_rows = []
    for m in model_names:
        r = results[m]
        comp_rows.append({
            "Model": m,
            "Accuracy": round(r["accuracy"], 4),
            "Macro_Precision": round(r["macro_precision"], 4),
            "Macro_Recall": round(r["macro_recall"], 4),
            "Macro_F1": round(r["macro_f1"], 4),
            "Inference_Time_ms": round(r["inference_time_ms"], 3),
            "Training_Time_s": round(r["training_time_s"], 2),
            "Model_Size_KB": round(r["model_size_kb"], 1),
            "Trainable_Params": r["trainable_params"],
            "Memory_MB": round(r["memory_mb"], 2),
        })
    pd.DataFrame(comp_rows).to_csv(OUTPUTS_DIR / "model_comparison_summary.csv", index=False)

    summary = {
        "provenance": DATASET_PROVENANCE,
        "dataset_metadata": ds_meta,
        "split_info": {
            "train_participants": sorted(set(data["participants"][tr_idx].tolist())),
            "val_participants": sorted(set(data["participants"][val_idx].tolist())),
            "test_participants": sorted(set(data["participants"][te_idx].tolist())),
            "train_windows_raw": int(len(tr_idx)),
            "train_windows_augmented": int(len(y_tr_aug)),
            "val_windows": int(len(val_idx)),
            "test_windows": int(len(te_idx)),
        },
        "best_model": best_model,
        "models": results,
        "mftcan_multi_seed": multi_seed_scores,
        "mftcan_group_cv": cv_scores,
        "ablation_architecture": ablation_arch,
        "ablation_modality": ablation_mod,
        "window_length_study": win_results,
        "mftcan_interpretability": interp_summary,
        "dl_history": {"cnn_1d": cnn_hist, "mf_tcan": mftcan_hist},
    }
    (OUTPUTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Pipeline Complete! Best measured model: {best_model} (F1={results[best_model]['macro_f1']:.4f}) ===")
    return summary


if __name__ == "__main__":
    run_full_pipeline()
