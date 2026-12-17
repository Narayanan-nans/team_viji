"""FastAPI entry point for the Physio Rehab research prototype."""
from __future__ import annotations

import asyncio
import logging
import math
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .api import body_parts, calibration, coaching, datasets, demo, live, models, patients, sessions, training
from .config import SAMPLE_RATE, SERIAL_BAUD, SERIAL_PORT, ensure_directories
from .database import init_db
from .runtime import process_sample, tasks
from .serial_bridge import SerialTransport
from .services.calibration_service import calibration_service
from .services.coaching import hardware_sample, workflows
from .services.dataset_service import dataset_service
from .services.session_service import session_service
from .websocket_manager import manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
last_device_sample = float("-inf")


async def forward_sensor(raw: dict) -> bool:
    global last_device_sample
    try:
        fields = ("timestamp", "ax", "ay", "az", "gx", "gy", "gz")
        sample = {key: float(raw[key]) for key in fields}
    except (TypeError, KeyError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(value) for value in sample.values()):
        return False
    if any(abs(sample[key]) > 3000 for key in ("gx", "gy", "gz")):
        return False
    last_device_sample = time.monotonic()
    await hardware_sample(sample, sample["timestamp"] / 1000)
    # Legacy workflows keep their own simulation and equipment inputs.
    dataset = next((key for key in dataset_service.active if key not in tasks and key not in workflows), None)
    calibration_id = next((key for key in calibration_service.active if key not in tasks), None)
    live_id = next((key for key in session_service.active if key not in tasks and key not in workflows), None)
    await process_sample({**raw, **sample}, dataset, calibration_id, live_id)
    return True


async def read_serial() -> None:
    while True:
        transport = None
        try:
            transport = await asyncio.to_thread(SerialTransport, SERIAL_PORT, SERIAL_BAUD)
            while True:
                sample = await asyncio.to_thread(transport.read_sample)
                if sample:
                    await forward_sensor(sample)
        except OSError as error:
            logger.warning("Serial input unavailable: %s", error)
        finally:
            if transport:
                transport.close()
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_directories(); init_db()
    serial_task = asyncio.create_task(read_serial()) if SERIAL_PORT else None
    try:
        yield
    finally:
        pending = [*tasks.values(), *(item.task for item in workflows.values() if item.task)]
        if serial_task:
            pending.append(serial_task)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


app = FastAPI(title="Physio Rehab Platform", version="0.1.0", lifespan=lifespan, description="Research/prototype exercise-performance system. Not a medical device.")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "capacitor://localhost", "http://localhost", "https://localhost"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
for router in (patients.router, body_parts.router, datasets.router, training.router, models.router, calibration.router, live.router, sessions.router, coaching.router, demo.router): app.include_router(router)


@app.get("/api/health")
def health():
    return {"status": "ok", "device": "simulation", "mpu6050": "simulated", "sample_rate": SAMPLE_RATE, "disclaimer": "Research prototype; not a medical device."}


@app.get("/api/device")
def device():
    return {"mode": "simulation", "connected": True, "hardware_connected": time.monotonic() - last_device_sample < 2, "sensor": "MPU6050", "sample_rate": SAMPLE_RATE}


@app.websocket("/ws/coaching/{identifier}")
async def coaching_socket(socket: WebSocket, identifier: str):
    channel = f"coach:{identifier}"
    if identifier not in workflows:
        await socket.close(code=1008)
        return
    await manager.connect(channel, socket)
    try:
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(channel, socket)


@app.websocket("/ws/live")
async def live_socket(socket: WebSocket):
    await manager.connect("live", socket)
    try:
        while True: await socket.receive_text()
    except WebSocketDisconnect: manager.disconnect("live", socket)


@app.websocket("/ws/dataset/{session_id}")
async def dataset_socket(socket: WebSocket, session_id: str):
    channel = f"dataset:{session_id}"; await manager.connect(channel, socket)
    try:
        while True: await socket.receive_text()
    except WebSocketDisconnect: manager.disconnect(channel, socket)


@app.websocket("/ws/training/{job_id}")
async def training_socket(socket: WebSocket, job_id: str):
    await manager.connect(f"training:{job_id}", socket)
    await socket.send_json({"type": "info", "message": "Training progress is also available from the REST status endpoint."})
    try:
        while True: await socket.receive_text()
    except WebSocketDisconnect: manager.disconnect(f"training:{job_id}", socket)


@app.websocket("/ws/device")
async def device_socket(socket: WebSocket):
    await socket.accept()
    try:
        while True:
            sample = await socket.receive_json()
            if not await forward_sensor(sample):
                await socket.send_json({"type": "error", "message": "Invalid sensor data"}); continue
            await socket.send_json({"type": "ack", "timestamp": sample["timestamp"]})
    except WebSocketDisconnect:
        logger.info("Device WebSocket disconnected")
    except Exception:
        logger.exception("Device WebSocket error")
        await socket.close(code=1011)

