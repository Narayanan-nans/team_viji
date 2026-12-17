"""Therapy session metrics and repetition counting."""
from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass, field

from ..database import execute, utcnow


def reliability(correct: int, total: int) -> float:
    return 0.0 if total <= 0 else round(correct / total * 100, 2)


class RepetitionDetector:
    def __init__(self, neutral: float = 15, peak: float = 45):
        self.neutral, self.peak, self.reached_peak = neutral, peak, False

    def update(self, angle: float) -> bool:
        if angle >= self.peak:
            self.reached_peak = True
        if self.reached_peak and angle <= self.neutral:
            self.reached_peak = False
            return True
        return False


@dataclass
class LiveSession:
    id: str
    patient_id: str
    body_part: str
    exercise: str
    model_id: str | None
    started_at: str
    angles: list[float] = field(default_factory=list)
    forces: list[float] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    total: int = 0
    correct: int = 0
    incorrect: int = 0
    last_status: str = "uncertain"
    detector: RepetitionDetector = field(default_factory=RepetitionDetector)

    def record_repetition(self, status: str) -> None:
        self.total += 1
        if status == "correct":
            self.correct += 1
        elif status == "incorrect":
            self.incorrect += 1

    def add(self, angle: float, force: float, status: str, confidence: float, detect: bool = True) -> bool:
        self.angles.append(angle); self.forces.append(force); self.confidences.append(confidence)
        self.last_status = status
        repetition = detect and self.detector.update(angle)
        if repetition:
            self.record_repetition(status)
        return repetition


class SessionService:
    def __init__(self) -> None:
        self.active: dict[str, LiveSession] = {}

    def start(self, patient_id: str, body_part: str, exercise: str, model_id: str | None) -> LiveSession:
        identifier = f"SESS-{uuid.uuid4().hex[:10].upper()}"
        item = LiveSession(identifier, patient_id, body_part, exercise, model_id, utcnow())
        self.active[identifier] = item
        execute("INSERT INTO sessions (id,patient_id,body_part,exercise,model_id,start_time) VALUES (?,?,?,?,?,?)", (identifier, patient_id, body_part, exercise, model_id, item.started_at))
        return item

    def stop(self, identifier: str) -> dict:
        item = self.active.pop(identifier, None)
        if not item:
            raise ValueError("Live session is not active")
        avg_angle = statistics.fmean(item.angles) if item.angles else 0
        avg_force = statistics.fmean(item.forces) if item.forces else 0
        values = (utcnow(), item.total, item.correct, item.incorrect, avg_angle, max(item.angles, default=0), min(item.angles, default=0), avg_force, max(item.forces, default=0), reliability(item.correct, item.total), statistics.fmean(item.confidences) if item.confidences else 0, identifier)
        execute("UPDATE sessions SET end_time=?,total_repetitions=?,correct_repetitions=?,incorrect_repetitions=?,average_angle=?,maximum_angle=?,minimum_angle=?,average_force=?,maximum_force=?,reliability=?,prediction_confidence=? WHERE id=?", values)
        return {"session_id": identifier, "total_repetitions": item.total, "correct_repetitions": item.correct, "incorrect_repetitions": item.incorrect, "reliability": reliability(item.correct, item.total)}


session_service = SessionService()

