"""Real-Time Hardware-Based MF-TCAN Live Inference Application (ESP32 USB Serial).

Maintains a rolling 150-sample (3.0s @ 50 Hz) sensor buffer, applies identical
training preprocessing, runs MF-TCAN inference + independent force monitoring,
counts repetitions, and sends corrective feedback back to the ESP32 OLED & buzzer.
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import pandas as pd
import serial

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from mf_tcan_system.src.config import DEFAULT_FORCE_MAX_N, DEFAULT_FORCE_MIN_N, STRIDE_LIVE, WINDOW_SIZE
from mf_tcan_system.src.live_test_cases import ModelBundle


def run_live_inference(port: str, baud: int = 115200, force_min: float = DEFAULT_FORCE_MIN_N, force_max: float = DEFAULT_FORCE_MAX_N) -> None:
    bundle = ModelBundle()
    buf = collections.deque(maxlen=WINDOW_SIZE)
    samples_since_infer = 0
    rep_count = 0

    print(f"Connecting to ESP32 on {port} @ {baud} baud...")
    with serial.Serial(port, baud, timeout=1.0) as ser:
        print("Connected! Waiting for 150-sample rolling window (3.0s @ 50 Hz)...")
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw or raw.startswith("#") or raw.startswith("timestamp"):
                continue
            parts = raw.split(",")
            if len(parts) < 10:
                continue
            try:
                sample = {
                    "timestamp_ms": int(float(parts[0])),
                    "ax": float(parts[1]), "ay": float(parts[2]), "az": float(parts[3]),
                    "gx": float(parts[4]), "gy": float(parts[5]), "gz": float(parts[6]),
                    "force_n": float(parts[9]),
                }
            except ValueError:
                continue

            buf.append(sample)
            samples_since_infer += 1

            if len(buf) == WINDOW_SIZE and samples_since_infer >= STRIDE_LIVE:
                samples_since_infer = 0
                df_win = pd.DataFrame(list(buf))
                out = bundle.predict_all(df_win, force_min_n=force_min, force_max_n=force_max)
                rep_count += int(out["rep_count_delta"])
                cls = out["primary_class"]
                conf_pct = int(round(out["primary_confidence"] * 100))
                f_status = out["force_monitoring"]["force_status"]
                lat_ms = out["predictions"]["MF-TCAN"]["inference_ms"]

                # Send feedback back to ESP32 OLED & buzzer
                fb_cmd = f"FB:{cls}|{f_status}|{rep_count}|{conf_pct}\n"
                ser.write(fb_cmd.encode("utf-8"))

                print(
                    f"[{time.strftime('%H:%M:%S')}] Form={cls:15s} ({conf_pct:3d}%) | "
                    f"Force={out['peak_force_n']:5.1f}N [{f_status:18s}] | "
                    f"ROM={out['rom_deg']:5.1f}deg | Reps={rep_count:2d} | Latency={lat_ms:.2f}ms"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live ESP32 MF-TCAN Inference")
    parser.add_argument("--port", default="COM13", help="ESP32 COM port (e.g. COM13)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--force-min", type=float, default=DEFAULT_FORCE_MIN_N)
    parser.add_argument("--force-max", type=float, default=DEFAULT_FORCE_MAX_N)
    args = parser.parse_args()
    run_live_inference(args.port, args.baud, args.force_min, args.force_max)
