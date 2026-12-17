"""Buffered model inference."""
from __future__ import annotations

from collections import deque

import pandas as pd

from ..config import CONFIDENCE_THRESHOLD
from .features import extract_features


class InferenceBuffer:
    def __init__(self, model, window_size: int = 50, threshold: float = CONFIDENCE_THRESHOLD):
        self.model, self.samples, self.window_size, self.threshold = model, deque(maxlen=window_size), window_size, threshold

    def add(self, sample: dict) -> dict | None:
        self.samples.append(sample)
        if len(self.samples) < self.window_size:
            return None
        features = pd.DataFrame([extract_features(pd.DataFrame(self.samples))])
        prediction = str(self.model.predict(features)[0])
        confidence = 1.0
        if hasattr(self.model, "predict_proba"):
            confidence = float(self.model.predict_proba(features).max())
        return {"status": prediction if confidence >= self.threshold else "uncertain", "confidence": confidence}

