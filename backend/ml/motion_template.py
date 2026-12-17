"""Learn a time-aligned rotation trajectory from repeated demonstrations."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ALGORITHM = "Motion template"
FEATURE_VERSION = "motion-template-v1"
TOLERANCE = 0.5
ROTATION = ("rx", "ry", "rz")
PHASE = np.linspace(0.0, 1.0, 101)


def fit_template(path: str) -> dict:
    frame = pd.read_csv(path)
    vectors = frame[list(ROTATION)].to_numpy(dtype=float)
    times = frame["motion_time"].to_numpy(dtype=float)
    if len(times) < 100 or not np.isfinite(vectors).all() or not np.isfinite(times).all():
        raise ValueError("Record at least two complete repetitions with a steady sensor signal.")
    if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 0.3):
        raise ValueError("The recording contains a sensor interruption. Record again.")
    magnitude = np.linalg.norm(vectors, axis=1)
    peak_level = float(np.percentile(magnitude, 90))
    if peak_level < 5:
        raise ValueError("The recording needs a measurable movement from the starting pose.")
    peaks, _ = find_peaks(magnitude, prominence=max(3, peak_level * 0.35), distance=max(1, int(0.45 / np.median(np.diff(times)))))
    threshold = max(1.0, peak_level * 0.08)
    trajectories, durations = [], []
    for peak in peaks:
        before = np.flatnonzero(magnitude[:peak] <= threshold)
        after = np.flatnonzero(magnitude[peak + 1:] <= threshold)
        if not len(before) or not len(after):
            continue
        start, end = before[-1] + 1, peak + 1 + after[0]
        duration = times[end] - times[start]
        if duration < 0.4 or duration > 20:
            continue
        phase = (times[start:end + 1] - times[start]) / duration
        trajectories.append(np.column_stack([np.interp(PHASE, phase, axis) for axis in vectors[start:end + 1].T]))
        durations.append(duration)
    if len(trajectories) < 2:
        raise ValueError("Record at least two repetitions. Return to the same starting pose after each repetition.")
    reference = np.median(trajectories, axis=0)
    amplitudes = np.linalg.norm(reference, axis=1)
    peak = float(amplitudes.max())
    if peak < 5:
        raise ValueError("Repeat the movement in a consistent direction before saving a reference.")
    return {
        "vectors": reference.tolist(), "duration": float(np.median(durations)),
        "threshold": threshold, "axis": (reference[amplitudes.argmax()] / peak).tolist(),
        "repetitions": len(trajectories), "peak": peak,
    }


class MotionMatcher:
    def __init__(self, template: dict):
        self.template = template
        self.vectors = np.asarray(template["vectors"])
        self.axis = np.asarray(template["axis"])
        self.started: float | None = None
        self.outside_since: float | None = None
        self.alerted = False
        self.ready = False

    def update(self, vector: list[float], now: float) -> dict:
        magnitude = math.sqrt(sum(value**2 for value in vector))
        threshold, duration = self.template["threshold"], self.template["duration"]
        neutral = magnitude <= threshold
        if neutral and self.started is None:
            self.ready = True
        if not neutral and self.ready and self.started is None:
            self.started = now
            self.ready = False
        elapsed = now - self.started if self.started is not None else 0
        phase = min(1.0, elapsed / duration)
        target = np.array([np.interp(phase, PHASE, axis) for axis in self.vectors.T])
        angle = float(np.dot(vector, self.axis))
        target_angle = float(np.dot(target, self.axis))
        deviation = float(np.linalg.norm(vector - target))
        tracking = self.started is not None
        outside = tracking and deviation > TOLERANCE + 1e-9
        if outside and self.outside_since is None:
            self.outside_since = now
        if not outside:
            self.outside_since = None
        alert = self.outside_since is not None and now - self.outside_since >= 0.15
        self.alerted |= alert
        completed = tracking and ((neutral and elapsed >= 0.2) or elapsed > duration * 2)
        rep_status = None
        if completed:
            timing_error = abs(elapsed - duration) > max(0.15, duration * 0.12)
            rep_status = "incorrect" if self.alerted or timing_error else "correct"
            self.started, self.outside_since = None, None
            self.alerted, self.ready = False, neutral
        message = "Follow the reference path" if abs(angle - target_angle) <= TOLERANCE else (
            "Match the higher reference angle" if angle < target_angle else "Match the lower reference angle"
        )
        return {
            "angle": angle, "target_angle": target_angle if tracking else 0.0,
            "deviation": deviation if tracking else None, "phase": phase,
            "status": "incorrect" if alert else ("correct" if tracking and not outside else "uncertain"),
            "coaching": message if alert else None, "rep_status": rep_status,
        }
