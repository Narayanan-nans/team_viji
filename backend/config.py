"""Central application configuration."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


def _env_path(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else ROOT_DIR / value


BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8000"))
FRONTEND_PORT = int(os.getenv("FRONTEND_PORT", "5173"))
SERIAL_PORT = os.getenv("SERIAL_PORT", "")
SERIAL_BAUD = int(os.getenv("SERIAL_BAUD", "115200"))
SAMPLE_RATE = int(os.getenv("MPU_SAMPLE_RATE", "50"))
DATA_DIR = _env_path("DATA_DIR", "data")
DATABASE_PATH = DATA_DIR / "app.db"
MAX_FORCE = float(os.getenv("MAX_FORCE", "30"))
MIN_RESISTANCE = float(os.getenv("MIN_RESISTANCE", "0"))
MAX_RESISTANCE = float(os.getenv("MAX_RESISTANCE", "100"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
WINDOW_SECONDS = 1.0
MIN_TRAINING_SAMPLES = 100

BODY_PARTS: dict[str, list[str]] = {
    "shoulder": ["flexion", "extension", "abduction", "adduction", "internal_rotation", "external_rotation"],
    "elbow": ["flexion", "extension"],
    "wrist": ["flexion", "extension", "pronation", "supination"],
    "hip": ["flexion", "extension", "abduction", "adduction"],
    "knee": ["flexion", "extension"],
    "ankle": ["dorsiflexion", "plantarflexion", "inversion", "eversion"],
}


def ensure_directories() -> None:
    for path in (
        DATA_DIR / "raw", DATA_DIR / "datasets", DATA_DIR / "models" / "base",
        DATA_DIR / "models" / "patient", DATA_DIR / "calibrations", DATA_DIR / "sessions",
    ):
        path.mkdir(parents=True, exist_ok=True)

