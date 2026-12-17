"""Realistic deterministic-enough sensor simulation for hardware-free demos."""
from __future__ import annotations

import math
import random
import time


def sensor_sample(elapsed: float, quality: str = "correct", sample_rate: int = 50) -> dict:
    frequency = 0.35 if quality == "correct" else 0.85
    amplitude = 58 if quality == "correct" else 82
    jitter = 0.7 if quality == "correct" else 4.0
    phase = 2 * math.pi * frequency * elapsed
    angle = max(0.0, amplitude * (0.5 + 0.5 * math.sin(phase))) + random.gauss(0, jitter)
    speed = amplitude * math.pi * frequency * math.cos(phase)
    radians = math.radians(angle)
    force = max(0.2, 4 + angle / 18 + random.gauss(0, 0.25 if quality == "correct" else 1.2))
    return {
        "type": "sensor", "timestamp": int(time.time() * 1000),
        "ax": 9.81 * math.sin(radians) + random.gauss(0, 0.08),
        "ay": random.gauss(0, 0.08), "az": 9.81 * math.cos(radians) + random.gauss(0, 0.08),
        "gx": speed + random.gauss(0, 0.4), "gy": random.gauss(0, 0.3), "gz": random.gauss(0, 0.3),
        "angle": angle, "speed": speed, "force": force, "simulated_quality": quality,
    }

