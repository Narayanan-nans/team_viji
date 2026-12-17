"""Synthetic / Fabricated Multimodal Dataset Generator for Elbow-Flexion Physiotherapy.

IMPORTANT:
This dataset is explicitly labeled as SYNTHETIC / FABRICATED for software pipeline
verification, architectural benchmarking, and the interactive Demo page. It is kept
strictly separate from real ESP32 + MPU6050 + HX711 hardware captures.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import CLASSES, DATASET_DIR, DATASET_PROVENANCE, RANDOM_SEED, SAMPLE_RATE_HZ

GRAVITY = 9.80665


def simulate_elbow_flexion_repetition(
    form_label: str,
    rng: np.random.Generator,
    resistance_level: str = "medium",
    participant_profile: Dict[str, float] | None = None,
    duration_s: float = 3.0,
    fs: int = SAMPLE_RATE_HZ,
    force_override_n: float | None = None,
    unfamiliar: bool = False,
    faulty_sensor: bool = False,
) -> pd.DataFrame:
    """Generate one physically plausible multimodal elbow-flexion repetition."""
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    tau = t / max(duration_s, 1e-6)  # Normalized phase [0, 1]

    prof = participant_profile or {
        "rom_scale": 1.0,
        "speed_scale": 1.0,
        "force_scale": 1.0,
        "tremor": 0.02,
        "mount_tilt": 0.0,
    }

    res_map = {"low": 10.5, "medium": 19.5, "high": 29.0}
    base_peak_force = res_map.get(resistance_level, 19.5) * prof["force_scale"]
    if force_override_n is not None:
        base_peak_force = float(force_override_n)

    # Generate angular trajectory theta(t) in degrees and pulling force F(t) in Newtons
    if faulty_sensor:
        ax = np.zeros(n)
        ay = np.zeros(n)
        az = np.zeros(n)
        gx = np.zeros(n)
        gy = np.zeros(n)
        gz = np.zeros(n)
        force_n = np.zeros(n)
        return pd.DataFrame(
            {
                "timestamp_ms": (t * 1000.0).astype(int),
                "ax": ax,
                "ay": ay,
                "az": az,
                "gx": gx,
                "gy": gy,
                "gz": gz,
                "force_n": force_n,
                "true_angle_deg": np.zeros(n),
            }
        )

    if unfamiliar:
        # Unfamiliar multi-axis circular/shaking movement outside elbow-flexion protocol
        theta = 35.0 + 25.0 * np.sin(2.0 * np.pi * 1.9 * t + rng.uniform(0, 3)) * np.cos(2.0 * np.pi * 0.7 * t)
        lateral_deg = 45.0 * np.sin(2.0 * np.pi * 1.4 * t)
        twist_deg = 55.0 * np.cos(2.0 * np.pi * 1.6 * t)
        force_n = np.clip(
            12.0 + 7.0 * np.sin(2.0 * np.pi * 2.3 * t) + rng.normal(0, 2.2, n),
            0.0,
            48.0,
        )
    elif form_label == "Correct_Form":
        # Smooth controlled concentric + brief hold + eccentric elbow flexion (105-130 deg)
        rom = rng.uniform(106.0, 128.0) * prof["rom_scale"]
        center = rng.uniform(0.46, 0.54)
        width = rng.uniform(0.20, 0.25)
        bell = np.exp(-0.5 * ((tau - center) / width) ** 2)
        bell = (bell - bell.min()) / max(bell.max() - bell.min(), 1e-6)
        theta = rom * bell
        lateral_deg = rng.normal(0.0, 2.2, n) + 3.0 * np.sin(np.pi * tau) * prof["mount_tilt"]
        twist_deg = rng.normal(0.0, 2.0, n)
        # Smooth cable tension correlated with flexion phase + slight eccentric lag
        force_env = 0.18 + 0.82 * np.power(np.clip(bell, 0.0, 1.0), 0.9)
        force_n = base_peak_force * force_env + rng.normal(0.0, 0.55, n)
    elif form_label == "Incomplete_ROM":
        # Controlled speed, but stops well short of target ROM (42-74 deg)
        rom = rng.uniform(42.0, 74.0) * prof["rom_scale"]
        center = rng.uniform(0.44, 0.56)
        width = rng.uniform(0.18, 0.24)
        bell = np.exp(-0.5 * ((tau - center) / width) ** 2)
        bell = (bell - bell.min()) / max(bell.max() - bell.min(), 1e-6)
        theta = rom * bell
        lateral_deg = rng.normal(0.0, 2.5, n)
        twist_deg = rng.normal(0.0, 2.2, n)
        # Force plateaus early and drops before full contraction
        force_env = 0.15 + 0.58 * np.power(np.clip(bell, 0.0, 1.0), 1.1)
        force_n = base_peak_force * force_env + rng.normal(0.0, 0.65, n)
    elif form_label == "Too_Fast":
        # Ballistic / rushed movement: sharp high angular velocity peak & inertial force spike
        rom = rng.uniform(92.0, 126.0) * prof["rom_scale"]
        # 1.7x-2.4x faster burst or double rushed rep inside the 3s window
        burst_center = rng.uniform(0.28, 0.55)
        burst_width = rng.uniform(0.075, 0.115) / max(prof["speed_scale"], 0.8)
        bell1 = np.exp(-0.5 * ((tau - burst_center) / burst_width) ** 2)
        if rng.random() < 0.55:
            c2 = min(0.84, burst_center + rng.uniform(0.30, 0.40))
            bell2 = np.exp(-0.5 * ((tau - c2) / burst_width) ** 2)
            bell = np.clip(bell1 + 0.9 * bell2, 0.0, 1.0)
        else:
            bell = bell1
        bell = (bell - bell.min()) / max(bell.max() - bell.min(), 1e-6)
        theta = rom * bell
        lateral_deg = rng.normal(0.0, 4.0, n) + 6.0 * np.gradient(bell, 1.0 / fs) / 5.0
        twist_deg = rng.normal(0.0, 3.5, n)
        # Inertial force jerk spike during rapid acceleration + slack drop on return
        d_bell = np.gradient(bell, 1.0 / fs)
        inertial_spike = np.clip(d_bell, 0.0, None) * 1.4
        force_n = base_peak_force * (0.12 + 0.72 * bell) + inertial_spike + rng.normal(0.0, 1.1, n)
    else:  # Wrong_Form
        # Compensatory shoulder swing, trunk sway, pronation/supination drift, and jerky force
        rom = rng.uniform(72.0, 118.0) * prof["rom_scale"]
        center = rng.uniform(0.42, 0.58)
        width = rng.uniform(0.18, 0.26)
        bell = np.exp(-0.5 * ((tau - center) / width) ** 2)
        jerk = 0.16 * np.sin(2.0 * np.pi * rng.uniform(2.2, 3.6) * t + rng.uniform(0, 3))
        theta = np.clip(rom * (bell + jerk), 0.0, 145.0)
        # Strong off-axis lateral sway and forearm twist (compensatory motion)
        lateral_deg = rng.uniform(20.0, 38.0) * np.sin(np.pi * tau + rng.uniform(-0.4, 0.4)) + 8.0 * np.sin(2 * np.pi * 2.1 * t)
        twist_deg = rng.uniform(18.0, 35.0) * np.sin(2.0 * np.pi * 0.9 * t)
        # Asymmetric / oscillating pulling force due to poor cable alignment
        force_osc = 0.25 * np.sin(2.0 * np.pi * rng.uniform(2.5, 4.2) * t)
        force_n = base_peak_force * np.clip(0.20 + 0.65 * bell + force_osc, 0.05, 1.4) + rng.normal(0.0, 1.5, n)

    # Convert orientation angles to 6-axis MPU6050 signals (m/s^2 and deg/s)
    theta_rad = np.deg2rad(theta)
    lat_rad = np.deg2rad(lateral_deg)
    dt = 1.0 / fs

    gx = np.gradient(theta, dt)
    gy = np.gradient(lateral_deg, dt)
    gz = np.gradient(twist_deg, dt)

    # Linear tangential/centripetal acceleration + gravity projection
    omega_rad = np.deg2rad(gx)
    alpha_rad = np.gradient(omega_rad, dt)
    forearm_len = 0.28  # meters

    ax = -GRAVITY * np.sin(lat_rad) + forearm_len * np.deg2rad(np.gradient(gy, dt)) * 0.35
    ay = GRAVITY * np.sin(theta_rad) * np.cos(lat_rad) + forearm_len * alpha_rad
    az = GRAVITY * np.cos(theta_rad) * np.cos(lat_rad) - forearm_len * (omega_rad ** 2) * 0.4

    # Add realistic MPU6050 sensor noise + tiny participant tremor + slow bias
    noise_scale = 0.22 + prof["tremor"] * 4.0
    ax += rng.normal(0.0, noise_scale, n) + rng.uniform(-0.12, 0.12)
    ay += rng.normal(0.0, noise_scale, n) + rng.uniform(-0.12, 0.12)
    az += rng.normal(0.0, noise_scale, n) + rng.uniform(-0.12, 0.12)
    gx += rng.normal(0.0, 2.2, n) + rng.uniform(-0.8, 0.8)
    gy += rng.normal(0.0, 2.2, n) + rng.uniform(-0.8, 0.8)
    gz += rng.normal(0.0, 2.2, n) + rng.uniform(-0.8, 0.8)
    force_n = np.clip(force_n, 0.0, 49.0)

    return pd.DataFrame(
        {
            "timestamp_ms": (t * 1000.0).astype(int),
            "ax": ax.astype(np.float32),
            "ay": ay.astype(np.float32),
            "az": az.astype(np.float32),
            "gx": gx.astype(np.float32),
            "gy": gy.astype(np.float32),
            "gz": gz.astype(np.float32),
            "force_n": force_n.astype(np.float32),
            "true_angle_deg": theta.astype(np.float32),
        }
    )


def generate_synthetic_dataset(
    n_participants: int = 12,
    reps_per_class_per_participant: int = 12,
    seed: int = RANDOM_SEED,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """Generate a multi-participant synthetic dataset with zero cross-participant overlap."""
    rng = np.random.default_rng(seed)
    rows: List[pd.DataFrame] = []
    resistance_levels = ["low", "medium", "high"]
    rep_counter = 0

    for p_idx in range(1, n_participants + 1):
        pid = f"SYN_P{p_idx:02d}"
        profile = {
            "rom_scale": float(rng.uniform(0.92, 1.08)),
            "speed_scale": float(rng.uniform(0.90, 1.12)),
            "force_scale": float(rng.uniform(0.85, 1.18)),
            "tremor": float(rng.uniform(0.01, 0.04)),
            "mount_tilt": float(rng.uniform(-1.0, 1.0)),
        }
        session_id = f"{pid}_S01"
        for form_label in CLASSES:
            for r_idx in range(reps_per_class_per_participant):
                rep_counter += 1
                res_level = resistance_levels[(r_idx + p_idx) % len(resistance_levels)]
                df_rep = simulate_elbow_flexion_repetition(
                    form_label=form_label,
                    rng=rng,
                    resistance_level=res_level,
                    participant_profile=profile,
                    duration_s=3.0,
                    fs=SAMPLE_RATE_HZ,
                )
                df_rep.insert(0, "participant_id", pid)
                df_rep.insert(1, "session_id", session_id)
                df_rep.insert(2, "rep_id", f"REP_{rep_counter:04d}")
                df_rep.insert(3, "exercise_type", "elbow_flexion")
                df_rep.insert(4, "form_label", form_label)
                df_rep.insert(5, "resistance_level", res_level)
                df_rep.insert(6, "dataset_source", "synthetic_fabricated")
                rows.append(df_rep)

    full_df = pd.concat(rows, ignore_index=True)
    metadata = {
        "provenance": DATASET_PROVENANCE,
        "exercise_type": "elbow_flexion",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "n_participants": n_participants,
        "reps_per_class_per_participant": reps_per_class_per_participant,
        "total_repetitions": rep_counter,
        "total_samples": int(len(full_df)),
        "classes": CLASSES,
        "resistance_levels": resistance_levels,
        "seed": seed,
    }

    if save_csv:
        csv_path = DATASET_DIR / "synthetic_elbow_flexion_dataset.csv"
        meta_path = DATASET_DIR / "synthetic_dataset_metadata.json"
        full_df.to_csv(csv_path, index=False)
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return full_df, metadata


if __name__ == "__main__":
    df, meta = generate_synthetic_dataset()
    print("Generated synthetic dataset:", json.dumps(meta, indent=2))
