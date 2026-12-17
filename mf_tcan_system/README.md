# Intelligent Physiotherapy Exercise Form Correction and Resistance Monitoring Using a Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN)

## Overview
End-to-end hardware-integrated physiotherapy monitoring and real-time exercise-form correction system using:
- **ESP32 DevKit**
- **MPU6050** 6-axis IMU (`SDA=GPIO21`, `SCL=GPIO22`, supports `WHO_AM_I=0x68` and `0x70`)
- **5 kg Bar-Type Load Cell + HX711 Amplifier** (`DT=GPIO32`, `SCK=GPIO33`, 80 SPS mode)
- **Manual Pulley & Cable Mechanism** (weights/resistance bands — **no DC motor, no motor driver, no PID controller, no automatic resistance adjustment**)
- **SSD1306 128x64 OLED Display** (`I2C 0x3C`) & **Buzzer** (`GPIO25`)

> **Dataset Provenance Notice:** All pre-trained demo models and benchmark results in `outputs/` are generated from the clearly separated **Synthetic / Fabricated** elbow-flexion dataset (`dataset/synthetic_elbow_flexion_dataset.csv`) for pipeline verification and the web application Demo page. Real hardware captures saved by `apps/data_collector_gui.py` are stored separately as `dataset/hardware_dataset_*.csv`.

## Folder Structure
- `firmware/esp32_mf_tcan_acquisition/` — Complete ESP32 Arduino firmware (50 Hz synchronized IMU + HX711 + OLED + Buzzer)
- `src/config.py` — Shared constants, classes, force limits, paths
- `src/synthetic_dataset.py` — Multi-participant synthetic elbow-flexion generator
- `src/preprocessing.py` — Filtering, complementary filter orientation, windowing, train-only normalization & augmentation, independent force monitor
- `src/models.py` — Conventional 1D CNN, ablation baselines, proposed **MF-TCAN**, and lightweight `MFTCAN-Tiny`
- `src/train_and_evaluate.py` — Participant-independent training, evaluation, multi-seed & GroupKFold CV, ablation study, window study, and 300 DPI PNG generation
- `src/live_test_cases.py` — 10 live test cases with side-by-side predictions from SVM, RF, 1D CNN, and MF-TCAN
- `src/embedded_deployment.py` — INT8 quantization, `MFTCAN-Tiny` evaluation, ESP32 RAM/Flash analysis, C header export
- `src/generate_word_docs.py` — Generates `Model_Explanation_MF_TCAN.docx`, `Model_Comparison_Report.docx`, and `Technical_Project_Report.docx`
- `apps/data_collector_gui.py` — Real-time Tkinter + Matplotlib graphical data collector
- `apps/live_inference_app.py` — Real-time ESP32 serial live inference + OLED/buzzer feedback controller
- `docs/` — Generated Word documents (`.docx`)
- `outputs/figures/` — High-resolution (300 DPI) PNG charts & architecture diagram

## Hardware Wiring
| Component | Pin | ESP32 GPIO |
|---|---|---|
| MPU6050 | VCC / GND | 3.3V / GND |
| MPU6050 | SDA / SCL | GPIO21 / GPIO22 |
| HX711 | VCC / GND | 3.3V / GND |
| HX711 | DT / SCK | GPIO32 / GPIO33 |
| SSD1306 OLED | SDA / SCL | GPIO21 / GPIO22 (shared I2C) |
| Buzzer | Signal / GND | GPIO25 / GND |

## Installation & Commands
```powershell
# 1. Install dependencies (inside venv)
.\venv\Scripts\pip.exe install -r requirements.txt
.\venv\Scripts\pip.exe install --index-url https://download.pytorch.org/whl/cpu torch
.\venv\Scripts\pip.exe install python-docx

# 2. Generate synthetic dataset, train all 4 models, run ablation & generate charts
.\venv\Scripts\python.exe -m mf_tcan_system.src.train_and_evaluate

# 3. Run the 10 live test cases side-by-side
.\venv\Scripts\python.exe -m mf_tcan_system.src.live_test_cases

# 4. Run ESP32 embedded deployment & INT8 quantization study
.\venv\Scripts\python.exe -m mf_tcan_system.src.embedded_deployment

# 5. Generate Word documents (Model Explanation, Model Comparison, Technical Report)
.\venv\Scripts\python.exe -m mf_tcan_system.src.generate_word_docs

# 6. Launch real-time graphical hardware data collector
.\venv\Scripts\python.exe mf_tcan_system\apps\data_collector_gui.py

# 7. Launch live ESP32 serial inference + OLED/buzzer feedback
.\venv\Scripts\python.exe mf_tcan_system\apps\live_inference_app.py --port COM13
```
