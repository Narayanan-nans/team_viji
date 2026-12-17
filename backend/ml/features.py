"""Windowed statistical and orientation feature extraction."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .preprocessing import SENSOR_COLUMNS

FEATURE_VERSION = "1.0"


@dataclass
class OrientationEstimator:
    """Complementary-filter orientation; yaw is gyro-only and will drift."""
    alpha: float = 0.98
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def update(self, sample: dict, dt: float) -> dict[str, float]:
        ax, ay, az = (float(sample[k]) for k in ("ax", "ay", "az"))
        gx, gy, gz = (float(sample[k]) for k in ("gx", "gy", "gz"))
        acc_roll = math.degrees(math.atan2(ay, math.sqrt(ax * ax + az * az)))
        acc_pitch = math.degrees(math.atan2(-ax, math.sqrt(ay * ay + az * az)))
        self.roll = self.alpha * (self.roll + gx * dt) + (1 - self.alpha) * acc_roll
        self.pitch = self.alpha * (self.pitch + gy * dt) + (1 - self.alpha) * acc_pitch
        self.yaw += gz * dt
        return {"roll": self.roll, "pitch": self.pitch, "yaw_estimate": self.yaw}


def extract_features(window: pd.DataFrame) -> dict[str, float]:
    if window.empty:
        raise ValueError("Cannot extract features from an empty window")
    features: dict[str, float] = {}
    for column in SENSOR_COLUMNS:
        values = window[column].astype(float).to_numpy()
        for name, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
            features[f"{column}_{name}"] = float(function(values))
    acc_mag = np.linalg.norm(window[["ax", "ay", "az"]].to_numpy(dtype=float), axis=1)
    gyro_mag = np.linalg.norm(window[["gx", "gy", "gz"]].to_numpy(dtype=float), axis=1)
    for prefix, values in (("acc_mag", acc_mag), ("gyro_mag", gyro_mag)):
        for name, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
            features[f"{prefix}_{name}"] = float(function(values))
    ax, ay, az = (float(window[c].mean()) for c in ("ax", "ay", "az"))
    features["acc_roll"] = math.degrees(math.atan2(ay, math.sqrt(ax * ax + az * az)))
    features["acc_pitch"] = math.degrees(math.atan2(-ax, math.sqrt(ay * ay + az * az)))
    return features

