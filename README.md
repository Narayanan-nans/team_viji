# Physio Rehab Platform

A research prototype for sensor-assisted physiotherapy using ESP32/MPU6050 acquisition, a FastAPI backend, and a React app packaged for Android with Capacitor.

> **Safety:** This software is a research/prototype system and is not a medical device. It does not diagnose, establish clinical accuracy, or guarantee recovery. Resistance is simulated. Any future motor integration must retain independent force limits, emergency stop, watchdog, communication timeout, sensor-failure handling, and a safe default state.

## Architecture

```text
MPU6050 / simulator -> FastAPI sensor pipeline
  -> recorded repetitions -> versioned motion template
  -> live trajectory comparison -> WebSocket -> React / Capacitor
  -> repetition and session metrics -> SQLite -> Recovery
```

Raw sensor data is stored as CSV under `data/datasets/<patient>/<body-part>/<exercise>`. Application metadata is stored in SQLite. Models and JSON metadata are versioned under `data/models`. Coaching estimates relative sensor rotation by integrating the gyro after stationary calibration. A single sensor measures its mounted segment, and the estimate can drift over time.

## Requirements

- Python 3.11+
- Node.js 20+ and npm
- Arduino IDE or PlatformIO
- ESP32 board and MPU6050 (optional; simulation works without hardware)
- Android Studio/JDK for Android packaging (optional)

## Install

```powershell
cd physio-rehab-platform
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

Copy `.env.example` to `.env` and edit it when using serial hardware. Do not commit `.env`.

## Start

Start both services from the repository root:

```powershell
python launcher.py
```

Or start them independently:

```powershell
uvicorn backend.main:app --reload
cd frontend
npm run dev
```

- App: <http://127.0.0.1:5173>
- API and Swagger: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/api/health>

## Hardware and firmware

Wire MPU6050 `VCC` to ESP32 `3.3V`, `GND` to `GND`, `SDA` to GPIO 21, and `SCL` to GPIO 22. The default address is `0x68`; set `AD0` high and change the sketch constant to use `0x69`.

1. In Arduino IDE, install the ESP32 board package plus **Adafruit MPU6050**, **Adafruit Unified Sensor**, and dependencies.
2. Upload `firmware/i2c_scanner/i2c_scanner.ino`; confirm `0x68` or `0x69`.
3. Upload `firmware/mpu6050_test/mpu6050_test.ino`; inspect acceleration, gyro, and temperature at 115200 baud.
4. Identify the Windows COM port and set `SERIAL_PORT` in `.env`.
5. Upload `mpu6050_data_collection` for header + CSV capture, or `mpu6050_live` for a strict data-only stream.

The stream is `timestamp,ax,ay,az,gx,gy,gz`. Sampling defaults to 50 Hz; the firmware constant can target 20, 50, or 100 Hz. `SerialTransport` validates each row. `WiFiTransport` is an explicit extension point. For Wi-Fi devices, send structured sensor JSON to `/ws/device`.

## Demonstration without hardware

1. Open **Train mode**. Select a profile, tap a joint on the body map, choose an exercise, and leave **Sensor source** set to **Simulator**. Create a profile in **Patients** if the database is empty.
2. Start recording. After the simulated repetitions finish, choose **Save & train**. The new reference is saved for the selected patient, joint, exercise, and sensor source.
3. Open **Live mode**. The matching reference loads automatically. Start a session and toggle **Deviation** to exercise the coaching alert. The motion monitor shows the measured and reference poses together.
4. Finish the session and open **Recovery** to see repetitions, reference match rate, and range of motion. Recovery filters keep simulated sessions separate from device sessions.

For device capture, set `SERIAL_PORT` to the ESP32 COM port in `.env` and restart the backend, or send the same sensor fields via `/ws/device`. Timestamps use milliseconds and gyro values use degrees per second. Select **MPU6050 device** in the app. Begin each recording or live session with the sensor stationary in the same starting pose and mounted in the same orientation. Demonstrate at least two full repetitions, returning to that pose each time.

The separate classifier workflow can still use demo datasets created with:

```powershell
python -m backend.ml.generate_demo_data
```

This creates a non-sensitive demo patient and correct/incorrect shoulder, elbow, and knee recordings. Then:

1. Open **Classifier training**, select the demo patient, body part, exercise, and both labels.
2. Train and inspect accuracy, precision, recall, F1, and confusion matrix metadata.
3. Open **Calibration** for neutral then movement capture. A doctor/supervisor must explicitly accept each result. The base artifact is never modified; movement calibration creates a separate patient model.
4. Open **Classifier live**, select a model (or simulation rule), and start.
5. Stop the session and inspect **Recovery**.

## Dataset collection

Create/select a patient, choose any body part, exercise, and label, then start. Order is unrestricted. Live charts display acceleration and gyro while CSV data is written. Stop cleanly to update sample count and duration in SQLite. Collect both `correct` and `incorrect`; `neutral` is optional.

Required columns are `timestamp, patient_id, body_part, exercise, label, ax, ay, az, gx, gy, gz`. Force, angle, and session ID are also stored. Training rejects missing sensor columns, excessive missing data, implausible ranges, fewer than 100 samples, and single-label data.

## Machine learning

Train and Live modes use a **time-normalized motion template**. Training extracts complete rotation trajectories, resamples them onto a common phase grid, and saves the median trajectory and repetition duration. Live mode compares three-axis sensor rotation to the recorded trajectory at the current phase. A deviation above 0.5° for 150 ms raises an alert and highlights the corresponding target pose. Repetition summaries also consider the time taken to return to the starting pose. The 0.5° value is an application threshold on the computed signal. Sensor drift and mounting variation can exceed it. The pose illustrations animate the selected joint from sensor estimates and display the corresponding reference motion.

The included synthetic classification benchmark ranks the 1D CNN first (97.9% accuracy), followed by Random Forest (96.9%) and SVM (91.7%). Those figures measure classification on the supplied synthetic split. The motion template was chosen for this workflow because it supplies a target trajectory for live feedback and can be trained from a few accepted demonstrations.

The separate classifier tools use `RandomForestClassifier` with features computed from overlapping one-second windows. Models from either workflow are versioned and saved in the existing registry.

## Calibration

Neutral calibration records baseline acceleration, gyro, and angle. Movement calibration reports minimum/maximum angle, range of motion, movement speed, duration/sample count, and pattern data. Acceptance is an explicit doctor action. A patient-specific model records its `base_model_id`, `patient_id`, and `calibration_id`. Calibration offsets are intended to express relative angle: `measured_angle - neutral_angle`.

## Live sessions and recovery

Live inference uses a rolling buffer rather than classifying individual samples. A repetition is counted only after a configurable peak followed by a return to neutral. Session reliability is `correct repetitions / total repetitions * 100`; sensor quality, prediction confidence, and data completeness stay separate. Recovery charts are explicitly project-defined movement metrics, not validated medical scores.

Incorrect movement emits:

```json
{"type":"alert","status":"incorrect","message":"Incorrect movement detected"}
```

The client responds visually, with a short sound, and with vibration when supported. The SVG body uses reusable `BodyModel`, `Joint`, and `JointAnimator` components driven by the actual incoming angle.

## Mobile / Android

The responsive React app is packaged in the included Capacitor Android project. Start the backend on port 8000 before launching the APK. The Android debug build uses the emulator's host address, `10.0.2.2`, and permits HTTP to that address for local development.

```powershell
cd frontend
npm run build
npx cap sync android
cd android
.\gradlew.bat assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.physio.rehab/.MainActivity
```

Start an Android Virtual Device before running `adb install`. Set `ANDROID_HOME` to the SDK directory if Gradle cannot locate it. For a physical phone, set `VITE_API_URL` to an HTTPS backend URL reachable from the phone before building.

## Tests and validation

Tests do not require hardware:

```powershell
python -m compileall backend
pytest
cd frontend
npm run build
```

The tests cover feature extraction, dataset validation, training/prediction, orientation, repetition and reliability calculations, resistance/force safety, and core APIs.

## Key API and WebSocket routes

REST routes include health, body parts/exercises, patients, datasets start/stop/list/archive, training/status, models, calibration start/stop/finalize, live start/stop, sessions, and patient recovery. Swagger is the authoritative interactive contract.

- `/ws/device`: device to backend sensor JSON
- `/ws/live`: backend predictions and alerts to clients
- `/ws/dataset/{session_id}`: collection progress
- `/ws/training/{job_id}`: training channel (REST polling is also available)
- `/api/coaching/reference`: resolve the active reference by patient, joint, exercise, and sensor source
- `/api/coaching/start`, `/api/coaching/{id}/finish`: start or finish capture or live coaching
- `/ws/coaching/{id}`: session-specific motion, reference, correction, and repetition events

Disconnects are isolated; one failed WebSocket does not stop the backend. Python logging uses INFO/WARNING/ERROR without printing every sensor sample.

# team_viji
