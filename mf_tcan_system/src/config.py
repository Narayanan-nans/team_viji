"""Shared configuration for the MF-TCAN physiotherapy ML & hardware system."""
from __future__ import annotations

from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = SYSTEM_ROOT / "dataset"
MODELS_DIR = SYSTEM_ROOT / "models"
OUTPUTS_DIR = SYSTEM_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
DOCS_DIR = SYSTEM_ROOT / "docs"
EMBEDDED_DIR = SYSTEM_ROOT / "embedded"

for _d in (DATASET_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR, DOCS_DIR, EMBEDDED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Sampling & windowing
SAMPLE_RATE_HZ = 50
WINDOW_SIZE = 150          # 3.0 seconds at 50 Hz
STRIDE_TRAIN = 50          # 1.0 second stride
STRIDE_LIVE = 25           # 0.5 second stride for responsive live inference
ALT_WINDOW_SIZES = [100, 150, 200]  # 2.0s, 3.0s, 4.0s sensitivity evaluation

# Primary exercise-form classes (distinct from independent force-limit monitoring)
CLASSES = ["Correct_Form", "Incomplete_ROM", "Too_Fast", "Wrong_Form"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}

# Sensor channels
MOTION_CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
FORCE_CHANNELS = ["force_n", "force_rate"]  # Pulling force (N) + temporal force derivative
ALL_RAW_CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz", "force_n"]

# Configurable independent force-monitoring limits (Newtons, 5 kg load cell max ~49.05 N)
DEFAULT_FORCE_MIN_N = 6.0
DEFAULT_FORCE_MAX_N = 36.0
UNCERTAIN_CONFIDENCE_THRESHOLD = 0.62

# Reproducibility
RANDOM_SEED = 42
MULTI_SEEDS = [42, 77, 123]

# Dataset transparency tag
DATASET_PROVENANCE = (
    "SYNTHETIC / FABRICATED PIPELINE-VERIFICATION DATASET "
    "(Clearly separated from real hardware MPU6050 + HX711 captures)"
)
