"""Signal preprocessing, feature engineering, windowing, augmentation, and independent force monitoring."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from .config import (
    CLASS_TO_IDX,
    DEFAULT_FORCE_MAX_N,
    DEFAULT_FORCE_MIN_N,
    MODELS_DIR,
    SAMPLE_RATE_HZ,
    WINDOW_SIZE,
)


def lowpass_filter(signal: np.ndarray, cutoff_hz: float = 12.0, fs: int = SAMPLE_RATE_HZ, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter for sensor noise suppression."""
    if len(signal) < 15:
        return signal.astype(np.float32)
    nyq = 0.5 * fs
    b, a = butter(order, min(cutoff_hz / nyq, 0.95), btype="low")
    return filtfilt(b, a, signal, axis=0).astype(np.float32)


def complementary_filter_orientation(
    ax: np.ndarray, ay: np.ndarray, az: np.ndarray, gx: np.ndarray, gy: np.ndarray, fs: int = SAMPLE_RATE_HZ, alpha: float = 0.96
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate limb pitch and roll (degrees) via complementary filter."""
    n = len(ax)
    dt = 1.0 / fs
    pitch = np.zeros(n, dtype=np.float32)
    roll = np.zeros(n, dtype=np.float32)
    if n == 0:
        return pitch, roll
    pitch[0] = np.rad2deg(np.arctan2(ay[0], np.sqrt(ax[0] ** 2 + az[0] ** 2) + 1e-6))
    roll[0] = np.rad2deg(np.arctan2(-ax[0], az[0] + 1e-6))
    for i in range(1, n):
        acc_p = np.rad2deg(np.arctan2(ay[i], np.sqrt(ax[i] ** 2 + az[i] ** 2) + 1e-6))
        acc_r = np.rad2deg(np.arctan2(-ax[i], az[i] + 1e-6))
        pitch[i] = alpha * (pitch[i - 1] + gx[i] * dt) + (1.0 - alpha) * acc_p
        roll[i] = alpha * (roll[i - 1] + gy[i] * dt) + (1.0 - alpha) * acc_r
    return pitch, roll


def preprocess_repetition_df(df: pd.DataFrame, target_len: int = WINDOW_SIZE, fs: int = SAMPLE_RATE_HZ) -> Dict[str, np.ndarray]:
    """Clean, filter, compute orientation & force rate, and resample/pad to fixed length."""
    cols = ["ax", "ay", "az", "gx", "gy", "gz", "force_n"]
    work = df[cols].copy()
    # Missing-value detection & linear interpolation
    if work.isna().any().any():
        work = work.interpolate(method="linear", limit_direction="both").fillna(0.0)

    raw_motion = work[["ax", "ay", "az", "gx", "gy", "gz"]].to_numpy(dtype=np.float32)
    raw_force = work["force_n"].to_numpy(dtype=np.float32)

    # Sensor fault detection (flatline / disconnected sensor)
    motion_std = float(np.std(raw_motion))
    sensor_fault = motion_std < 1e-4 and float(np.max(np.abs(raw_motion))) < 1e-3

    # Butterworth noise filtering
    filt_motion = lowpass_filter(raw_motion, cutoff_hz=12.0, fs=fs)
    filt_force = lowpass_filter(raw_force, cutoff_hz=8.0, fs=fs)

    # Gyro stationary offset estimation (first 5 samples if near rest)
    if len(filt_motion) >= 10:
        head_gyro = filt_motion[:5, 3:6]
        if np.max(np.abs(head_gyro)) < 15.0:
            filt_motion[:, 3:6] -= np.mean(head_gyro, axis=0, keepdims=True)

    # Orientation via complementary filter
    pitch, roll = complementary_filter_orientation(
        filt_motion[:, 0], filt_motion[:, 1], filt_motion[:, 2], filt_motion[:, 3], filt_motion[:, 4], fs=fs
    )

    # Force rate of change (dF/dt in N/s)
    force_rate = np.gradient(filt_force, 1.0 / fs).astype(np.float32)

    # Resample/pad to fixed window length
    def _resize(arr: np.ndarray, length: int) -> np.ndarray:
        if len(arr) == length:
            return arr
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, length)
        if arr.ndim == 1:
            return np.interp(x_new, x_old, arr).astype(np.float32)
        return np.stack([np.interp(x_new, x_old, arr[:, c]) for c in range(arr.shape[1])], axis=1).astype(np.float32)

    motion_w = _resize(filt_motion, target_len)          # (T, 6)
    force_w = _resize(filt_force, target_len)            # (T,)
    force_rate_w = _resize(force_rate, target_len)       # (T,)
    pitch_w = _resize(pitch, target_len)                 # (T,)
    roll_w = _resize(roll, target_len)                   # (T,)

    force_pair = np.stack([force_w, force_rate_w], axis=1)  # (T, 2)
    rom_deg = float(np.max(pitch_w) - np.min(pitch_w))
    peak_force_n = float(np.max(force_w))
    mean_force_n = float(np.mean(force_w))

    return {
        "motion": motion_w,
        "force": force_pair,
        "pitch": pitch_w,
        "roll": roll_w,
        "rom_deg": rom_deg,
        "peak_force_n": peak_force_n,
        "mean_force_n": mean_force_n,
        "sensor_fault": sensor_fault,
    }


def build_window_dataset(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> Dict[str, np.ndarray]:
    """Convert raw repetition CSV into synchronized motion/force tensors and participant groups."""
    motions, forces, pitches, labels, participants, rep_ids, roms, peak_forces = [], [], [], [], [], [], [], []
    for rep_id, grp in df.groupby("rep_id", sort=True):
        proc = preprocess_repetition_df(grp, target_len=window_size)
        motions.append(proc["motion"])
        forces.append(proc["force"])
        pitches.append(proc["pitch"])
        labels.append(CLASS_TO_IDX[str(grp["form_label"].iloc[0])])
        participants.append(str(grp["participant_id"].iloc[0]))
        rep_ids.append(str(rep_id))
        roms.append(proc["rom_deg"])
        peak_forces.append(proc["peak_force_n"])

    return {
        "X_motion": np.stack(motions, axis=0).astype(np.float32),   # (N, T, 6)
        "X_force": np.stack(forces, axis=0).astype(np.float32),     # (N, T, 2)
        "pitch": np.stack(pitches, axis=0).astype(np.float32),      # (N, T)
        "y": np.array(labels, dtype=np.int64),
        "participants": np.array(participants),
        "rep_ids": np.array(rep_ids),
        "rom_deg": np.array(roms, dtype=np.float32),
        "peak_force_n": np.array(peak_forces, dtype=np.float32),
    }


def participant_independent_split(
    participants: np.ndarray, train_ratio: float = 0.67, val_ratio: float = 0.16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict participant-grouped train/val/test split (zero repetition or participant leakage)."""
    unique_p = sorted(set(participants.tolist()))
    n_p = len(unique_p)
    n_train = max(1, int(round(n_p * train_ratio)))
    n_val = max(1, int(round(n_p * val_ratio)))
    if n_train + n_val >= n_p:
        n_val = 1
        n_train = max(1, n_p - 2)
    train_p = set(unique_p[:n_train])
    val_p = set(unique_p[n_train : n_train + n_val])
    test_p = set(unique_p[n_train + n_val :])

    train_idx = np.where(np.isin(participants, list(train_p)))[0]
    val_idx = np.where(np.isin(participants, list(val_p)))[0]
    test_idx = np.where(np.isin(participants, list(test_p)))[0]
    return train_idx, val_idx, test_idx


class MultimodalNormalizer:
    """Fits channel-wise z-score normalization on training data only."""

    def __init__(self) -> None:
        self.motion_mean: np.ndarray | None = None
        self.motion_std: np.ndarray | None = None
        self.force_mean: np.ndarray | None = None
        self.force_std: np.ndarray | None = None

    def fit(self, X_motion: np.ndarray, X_force: np.ndarray) -> "MultimodalNormalizer":
        self.motion_mean = X_motion.mean(axis=(0, 1)).astype(np.float32)
        self.motion_std = np.maximum(X_motion.std(axis=(0, 1)), 1e-5).astype(np.float32)
        self.force_mean = X_force.mean(axis=(0, 1)).astype(np.float32)
        self.force_std = np.maximum(X_force.std(axis=(0, 1)), 1e-5).astype(np.float32)
        return self

    def transform(self, X_motion: np.ndarray, X_force: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xm = (X_motion - self.motion_mean) / self.motion_std
        xf = (X_force - self.force_mean) / self.force_std
        return xm.astype(np.float32), xf.astype(np.float32)

    def save(self, path: Path | None = None) -> Path:
        out = path or (MODELS_DIR / "normalization_params.json")
        payload = {
            "motion_mean": self.motion_mean.tolist(),
            "motion_std": self.motion_std.tolist(),
            "force_mean": self.force_mean.tolist(),
            "force_std": self.force_std.tolist(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | None = None) -> "MultimodalNormalizer":
        src = path or (MODELS_DIR / "normalization_params.json")
        data = json.loads(src.read_text(encoding="utf-8"))
        norm = cls()
        norm.motion_mean = np.array(data["motion_mean"], dtype=np.float32)
        norm.motion_std = np.array(data["motion_std"], dtype=np.float32)
        norm.force_mean = np.array(data["force_mean"], dtype=np.float32)
        norm.force_std = np.array(data["force_std"], dtype=np.float32)
        return norm


def augment_training_windows(
    X_motion: np.ndarray, X_force: np.ndarray, y: np.ndarray, seed: int = 42, factor: int = 2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply realistic noise, amplitude scaling, and mild time scaling ONLY to training windows."""
    rng = np.random.default_rng(seed)
    xm_list = [X_motion]
    xf_list = [X_force]
    y_list = [y]
    T = X_motion.shape[1]

    for _ in range(factor):
        xm_aug = X_motion.copy()
        xf_aug = X_force.copy()
        # Mild amplitude variation (+/-6%) + small Gaussian sensor noise
        scale_m = rng.uniform(0.94, 1.06, size=(len(X_motion), 1, X_motion.shape[2])).astype(np.float32)
        scale_f = rng.uniform(0.92, 1.08, size=(len(X_force), 1, X_force.shape[2])).astype(np.float32)
        xm_aug = xm_aug * scale_m + rng.normal(0.0, 0.04, size=xm_aug.shape).astype(np.float32)
        xf_aug = xf_aug * scale_f + rng.normal(0.0, 0.04, size=xf_aug.shape).astype(np.float32)
        # Small time-shift (+/-4 samples)
        for i in range(len(xm_aug)):
            shift = int(rng.integers(-4, 5))
            if shift != 0:
                xm_aug[i] = np.roll(xm_aug[i], shift, axis=0)
                xf_aug[i] = np.roll(xf_aug[i], shift, axis=0)
        xm_list.append(xm_aug)
        xf_list.append(xf_aug)
        y_list.append(y.copy())

    return np.concatenate(xm_list, axis=0), np.concatenate(xf_list, axis=0), np.concatenate(y_list, axis=0)


def extract_tabular_features(X_motion: np.ndarray, X_force: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Extract synchronized statistical + temporal multimodal features for SVM & Random Forest."""
    ch_names = ["ax", "ay", "az", "gx", "gy", "gz", "force_n", "force_rate"]
    X_all = np.concatenate([X_motion, X_force], axis=2)  # (N, T, 8)
    feats = []
    names: List[str] = []

    for c_idx, cname in enumerate(ch_names):
        sig = X_all[:, :, c_idx]
        mean_v = sig.mean(axis=1)
        std_v = sig.std(axis=1)
        min_v = sig.min(axis=1)
        max_v = sig.max(axis=1)
        ptp_v = max_v - min_v
        rms_v = np.sqrt(np.mean(sig ** 2, axis=1))
        energy_v = np.mean(np.abs(np.diff(sig, axis=1)), axis=1)
        # Peak timing (normalized [0, 1]) and zero-crossing-like sign changes
        peak_pos = np.argmax(np.abs(sig), axis=1) / max(sig.shape[1] - 1, 1)
        feats.extend([mean_v, std_v, min_v, max_v, ptp_v, rms_v, energy_v, peak_pos])
        names.extend([f"{cname}_{s}" for s in ("mean", "std", "min", "max", "ptp", "rms", "jerk", "peak_pos")])

    # Cross-modal correlation between flexion angular velocity (gx) and pulling force
    gx = X_motion[:, :, 3]
    fn = X_force[:, :, 0]
    gx_c = gx - gx.mean(axis=1, keepdims=True)
    fn_c = fn - fn.mean(axis=1, keepdims=True)
    corr = np.sum(gx_c * fn_c, axis=1) / (
        np.sqrt(np.sum(gx_c ** 2, axis=1) * np.sum(fn_c ** 2, axis=1)) + 1e-6
    )
    # Lateral-to-primary gyro ratio (detects compensatory off-axis movement)
    lat_ratio = (np.std(X_motion[:, :, 4], axis=1) + np.std(X_motion[:, :, 5], axis=1)) / (
        np.std(gx, axis=1) + 1e-5
    )
    feats.extend([corr, lat_ratio])
    names.extend(["gx_force_corr", "off_axis_gyro_ratio"])

    return np.stack(feats, axis=1).astype(np.float32), names


def evaluate_force_condition(
    peak_force_n: float,
    min_limit_n: float = DEFAULT_FORCE_MIN_N,
    max_limit_n: float = DEFAULT_FORCE_MAX_N,
) -> Dict[str, object]:
    """Independent force-limit monitoring (strictly separate from exercise-form class)."""
    if peak_force_n > max_limit_n:
        return {
            "force_status": "Excessive_Force",
            "warning": True,
            "message": f"Pulling force ({peak_force_n:.1f} N) exceeded upper limit ({max_limit_n:.1f} N). Reduce manual resistance.",
        }
    if peak_force_n < min_limit_n:
        return {
            "force_status": "Insufficient_Force",
            "warning": True,
            "message": f"Pulling force ({peak_force_n:.1f} N) is below target minimum ({min_limit_n:.1f} N). Increase cable tension.",
        }
    return {
        "force_status": "Normal_Force",
        "warning": False,
        "message": f"Pulling force ({peak_force_n:.1f} N) is within configured range ({min_limit_n:.1f}-{max_limit_n:.1f} N).",
    }
