"""Sensor validation, cleaning, and windowing."""
from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]


def validate_dataset(frame: pd.DataFrame, minimum_samples: int = 100, require_labels: bool = True) -> None:
    missing = set(SENSOR_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing sensor columns: {', '.join(sorted(missing))}")
    if len(frame) < minimum_samples:
        raise ValueError(f"At least {minimum_samples} samples are required; found {len(frame)}")
    if frame[SENSOR_COLUMNS].isna().mean().max() > 0.10:
        raise ValueError("More than 10% of sensor values are missing")
    if require_labels and ("label" not in frame or frame["label"].nunique() < 2):
        raise ValueError("Training requires at least two labels")
    limits = {"ax": 80, "ay": 80, "az": 80, "gx": 3000, "gy": 3000, "gz": 3000}
    for column, limit in limits.items():
        if (frame[column].abs() > limit).mean() > 0.01:
            raise ValueError(f"Unreasonable values detected in {column}")


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result[SENSOR_COLUMNS] = result[SENSOR_COLUMNS].interpolate(limit_direction="both")
    return result.dropna(subset=SENSOR_COLUMNS)


def sliding_windows(frame: pd.DataFrame, size: int, step: int | None = None) -> list[pd.DataFrame]:
    step = step or size // 2
    return [frame.iloc[start:start + size] for start in range(0, len(frame) - size + 1, step)]


def sensor_quality(samples: list[dict]) -> float:
    if not samples:
        return 0.0
    values = np.asarray([[s.get(c, np.nan) for c in SENSOR_COLUMNS] for s in samples], dtype=float)
    return float(max(0, 100 * (1 - np.isnan(values).mean())))

