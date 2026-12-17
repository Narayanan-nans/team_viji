"""Shared real-time sensor pipeline for serial, Wi-Fi, and simulation inputs."""
from __future__ import annotations

import asyncio
import logging
import time

from .config import MAX_FORCE, SAMPLE_RATE
from .ml.inference import InferenceBuffer
from .ml.model_registry import load_model
from .services.calibration_service import calibration_service
from .services.dataset_service import dataset_service
from .services.hardware import ForceSensor, ResistanceController
from .services.session_service import session_service
from .services.simulation import sensor_sample
from .websocket_manager import manager

logger = logging.getLogger(__name__)
tasks: dict[str, asyncio.Task] = {}
live_buffers: dict[str, InferenceBuffer] = {}
controller = ResistanceController()
force_sensor = ForceSensor()


async def process_sample(sample: dict, dataset_id: str | None = None, calibration_id: str | None = None, live_id: str | None = None) -> None:
    if dataset_id:
        dataset_service.append(dataset_id, sample)
        await manager.broadcast(f"dataset:{dataset_id}", {**sample, "samples_collected": dataset_service.active.get(dataset_id).count if dataset_id in dataset_service.active else 0})
    if calibration_id:
        calibration_service.append(calibration_id, sample)
        await manager.broadcast(f"calibration:{calibration_id}", sample)
    if live_id and live_id in session_service.active:
        session = session_service.active[live_id]
        status, confidence = sample.get("simulated_quality", "uncertain"), 0.85
        buffer = live_buffers.get(live_id)
        if buffer:
            result = buffer.add(sample)
            if result:
                status, confidence = result["status"], result["confidence"]
        try:
            force = force_sensor.validate(sample.get("force", 0))
        except (ValueError, OverflowError) as exc:
            controller.emergency_stop()
            status, force = "warning", float(sample.get("force") or 0)
            await manager.broadcast("live", {"type": "alert", "status": "warning", "message": str(exc), "session_id": live_id})
        angle = float(sample.get("angle", 0))
        repeated = session.add(angle, force, status, confidence)
        if status == "correct": controller.increase_resistance(0.25)
        elif status == "incorrect": controller.decrease_resistance(1.0)
        message = {"type": "prediction", "session_id": live_id, "status": status, "confidence": confidence, "angle": angle, "speed": sample.get("speed", 0), "force": force, "resistance": controller.value, "repetitions": session.total, "correct_count": session.correct, "incorrect_count": session.incorrect, "reliability": round(session.correct / session.total * 100, 2) if session.total else 0, "repetition": repeated, "sensor": sample}
        await manager.broadcast("live", message)
        if status == "incorrect":
            await manager.broadcast("live", {"type": "alert", "status": "incorrect", "message": "Incorrect movement detected", "session_id": live_id})


async def simulation_loop(identifier: str, purpose: str, quality: str = "correct") -> None:
    start = time.monotonic()
    try:
        while True:
            sample = sensor_sample(time.monotonic() - start, quality, SAMPLE_RATE)
            await process_sample(sample, dataset_id=identifier if purpose == "dataset" else None, calibration_id=identifier if purpose == "calibration" else None, live_id=identifier if purpose == "live" else None)
            await asyncio.sleep(1 / SAMPLE_RATE)
    except asyncio.CancelledError:
        return
    except Exception:
        logger.exception("Simulation loop failed for %s", identifier)


def start_simulation(identifier: str, purpose: str, quality: str = "correct") -> None:
    tasks[identifier] = asyncio.create_task(simulation_loop(identifier, purpose, quality))


def stop_task(identifier: str) -> None:
    task = tasks.pop(identifier, None)
    if task:
        task.cancel()


def configure_live_model(session_id: str, model_id: str | None) -> None:
    if model_id:
        live_buffers[session_id] = InferenceBuffer(load_model(model_id), SAMPLE_RATE)

