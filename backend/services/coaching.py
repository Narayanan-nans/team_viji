"""Isolated capture and live coaching workflows for one sensor stream."""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from ..config import SAMPLE_RATE
from ..database import rows
from ..ml.model_registry import load_model
from ..ml.motion_template import FEATURE_VERSION, PHASE, ROTATION, MotionMatcher
from ..websocket_manager import manager
from .dataset_service import dataset_service
from .session_service import session_service
from .simulation import sensor_sample


class SensorRotation:
    """Estimate sensor rotation from stationary-calibrated, degree/second gyro data."""

    def __init__(self):
        self.orientation = Rotation.identity()
        self.bias_samples: list[list[float]] = []
        self.bias = None
        self.previous = None

    def update(self, sample: dict, now: float) -> list[float] | None:
        gyro = [sample[key] for key in ("gx", "gy", "gz")]
        if self.bias is None:
            self.bias_samples.append(gyro)
            if len(self.bias_samples) >= max(5, SAMPLE_RATE // 2):
                if np.max(np.std(self.bias_samples, axis=0)) < 3:
                    self.bias = np.mean(self.bias_samples, axis=0)
                    self.previous = now
                self.bias_samples.clear()
            return None
        elapsed = now - self.previous
        self.previous = now
        if not 0 < elapsed <= 0.3:
            return None
        delta = np.deg2rad((np.asarray(gyro) - self.bias) * elapsed)
        self.orientation = self.orientation * Rotation.from_rotvec(delta)
        return np.rad2deg(self.orientation.as_rotvec()).tolist()


@dataclass
class Workflow:
    id: str
    mode: str
    kind: str
    part: str
    exercise: str
    matcher: MotionMatcher | None = None
    variation: str = "correct"
    estimator: SensorRotation = field(default_factory=SensorRotation)
    task: asyncio.Task | None = None
    last_emit: float = -1.0
    last_alert: bool = False
    origin: float | None = None
    last_sensor_time: float | None = None

    async def ingest(self, sample: dict, now: float, vector: list[float] | None = None) -> None:
        if vector is None:
            if self.last_sensor_time is not None and now - self.last_sensor_time > 0.3:
                self.estimator = SensorRotation()
                if self.matcher:
                    self.matcher = MotionMatcher(self.matcher.template)
            self.last_sensor_time = now
            vector = self.estimator.update(sample, now)
        if vector is None:
            return
        if self.origin is None:
            self.origin = now
        packet = {**sample, **dict(zip(ROTATION, vector)), "motion_time": now - self.origin}
        if self.matcher is None:
            angle = math.sqrt(sum(value ** 2 for value in vector))
            dataset_service.append(self.id, {**packet, "angle": angle})
            result = {"type": "capture", "angle": angle, "samples": dataset_service.active[self.id].count}
        else:
            session = session_service.active[self.id]
            result = self.matcher.update(vector, now)
            session.add(result["angle"], 0, result["status"], 0, detect=False)
            if result["rep_status"]:
                session.record_repetition(result["rep_status"])
            result.update(type="coaching", repetitions=session.total, matched=session.correct, corrections=session.incorrect)
        alert = bool(result.get("coaching"))
        if now - self.last_emit >= 0.065 or alert != self.last_alert or result.get("rep_status"):
            self.last_emit, self.last_alert = now, alert
            await manager.broadcast(f"coach:{self.id}", {**result, "elapsed": packet["motion_time"]})


workflows: dict[str, Workflow] = {}


def get_reference(patient_id: str, part: str, exercise: str, mode: str) -> dict | None:
    candidates = rows(
        "SELECT * FROM models WHERE patient_id=? AND body_part=? AND exercise=? AND feature_version=? AND status='active' ORDER BY created_at DESC",
        (patient_id, part, exercise, FEATURE_VERSION),
    )
    return next((item for item in candidates if item["metrics"].get("source") == mode), None)


async def simulate(workflow: Workflow) -> None:
    step = 1 / SAMPLE_RATE
    index = 0
    previous = np.zeros(3)
    while workflow.id in workflows:
        now = index * step
        if workflow.matcher:
            matcher = workflow.matcher
            duration = matcher.template["duration"]
            period_samples = math.ceil(duration / step) + round(0.64 / step)
            position = (index % period_samples - round(0.3 / step)) * step
            phase = position / duration
            vector = [float(np.interp(phase, PHASE, axis)) for axis in matcher.vectors.T] if 0 <= phase <= 1 else [0., 0., 0.]
            if workflow.variation == "incorrect":
                vector = [value * 0.72 for value in vector]
                direction = int(np.argmin(np.abs(matcher.axis)))
                vector[direction] += matcher.template["threshold"] * 1.2 if 0 <= phase <= 1 else 0
        else:
            axis = (sum(map(ord, workflow.exercise)) + len(workflow.part)) % 3
            amplitude = 33 + sum(map(ord, workflow.part + workflow.exercise)) % 41
            period = (110 + len(workflow.exercise) * 2) * step
            progress = max(0.0, now - 0.6)
            vector = [0., 0., 0.]
            vector[axis] = amplitude * math.sin(math.pi * (progress % period) / period) ** 2
        sample = sensor_sample(now)
        acceleration = Rotation.from_rotvec(-np.deg2rad(vector)).apply([0, 0, 9.81])
        velocity = (np.array(vector) - previous) / step
        sample.update(zip(("ax", "ay", "az", "gx", "gy", "gz"), [*acceleration, *velocity]))
        sample["timestamp"] = round(now * 1000)
        previous = np.array(vector)
        await workflow.ingest(sample, now, vector)
        index += 1
        await asyncio.sleep(step)


async def run(workflow: Workflow) -> None:
    try:
        if workflow.mode == "simulation":
            await asyncio.wait_for(simulate(workflow), timeout=120 if workflow.kind == "train" else 900)
        else:
            await asyncio.sleep(120 if workflow.kind == "train" else 900)
    except asyncio.TimeoutError:
        pass
    finally:
        if workflows.get(workflow.id) is workflow:
            finish(workflow.id, cancel_task=False)
            await manager.broadcast(f"coach:{workflow.id}", {"type": "closed"})


def activate(workflow: Workflow) -> None:
    workflows[workflow.id] = workflow
    workflow.task = asyncio.create_task(run(workflow))


def finish(identifier: str, cancel_task: bool = True) -> dict:
    workflow = workflows.pop(identifier)
    if cancel_task and workflow.task:
        workflow.task.cancel()
    if workflow.kind == "train":
        return dataset_service.stop(identifier)
    return session_service.stop(identifier)


async def hardware_sample(sample: dict, now: float) -> None:
    for workflow in tuple(workflows.values()):
        if workflow.mode == "hardware":
            await workflow.ingest(sample, now)


def load_matcher(reference: dict) -> MotionMatcher:
    return MotionMatcher(load_model(reference["id"]))
