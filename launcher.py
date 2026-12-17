"""Windows-friendly launcher for the backend and Vite frontend."""
from __future__ import annotations

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ("fastapi", "uvicorn", "pydantic", "numpy", "pandas", "sklearn", "joblib", "serial")


def verify_dependencies() -> None:
    missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit(f"Missing Python dependencies: {', '.join(missing)}\nRun: pip install -r requirements.txt")
    if not (ROOT / "frontend" / "node_modules").exists():
        raise SystemExit("Frontend dependencies are missing. Run: cd frontend; npm install")
    if not shutil.which("node"):
        raise SystemExit("Node.js is not available on PATH")


def create_directories() -> None:
    for relative in ("data/raw", "data/datasets", "data/models/base", "data/models/patient", "data/calibrations", "data/sessions"):
        (ROOT / relative).mkdir(parents=True, exist_ok=True)


def main() -> None:
    create_directories(); verify_dependencies()
    python = sys.executable
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    backend = subprocess.Popen([python, "-m", "uvicorn", "backend.main:app", "--host", os.getenv("BACKEND_HOST", "127.0.0.1"), "--port", os.getenv("BACKEND_PORT", "8000")], cwd=ROOT, creationflags=flags)
    vite = ROOT / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"
    frontend = subprocess.Popen(["node", str(vite), "--port", os.getenv("FRONTEND_PORT", "5173")], cwd=ROOT / "frontend", creationflags=flags)
    children = [backend, frontend]
    print("""
================================
 Physio Rehab Platform
================================

Backend:  http://127.0.0.1:8000
API:      http://127.0.0.1:8000/docs
Frontend: http://127.0.0.1:5173
WebSocket: ws://127.0.0.1:8000

Research prototype — not a medical device.
Press Ctrl+C to stop.
""")
    try:
        while all(child.poll() is None for child in children): time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping services...")
    finally:
        for child in children:
            if child.poll() is None:
                if os.name == "nt": child.send_signal(signal.CTRL_BREAK_EVENT)
                else: child.terminate()
        for child in children:
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: child.kill()


if __name__ == "__main__": main()

