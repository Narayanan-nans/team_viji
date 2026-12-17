"""Real-Time Graphical Dataset Collection Application (ESP32 + MPU6050 + HX711).

Supports COM port selection, connect/disconnect, participant ID, exercise type
(elbow_flexion), form label, start/stop recording, live 4-panel graphs (Accel, Gyro,
Orientation, Pulling Force), session/rep ID tracking, review/relabel/remove reps,
and non-destructive CSV saving.
"""
from __future__ import annotations

import datetime as dt
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, List

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd
import serial
import serial.tools.list_ports

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from mf_tcan_system.src.config import CLASSES, DATASET_DIR


class DataCollectorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MF-TCAN Real-Time Physiotherapy Dataset Collector (ESP32 + MPU6050 + HX711)")
        self.geometry("1180x760")

        self.ser: serial.Serial | None = None
        self.reader_thread: threading.Thread | None = None
        self.running = False
        self.recording = False
        self.sample_queue: queue.Queue = queue.Queue()

        self.live_buf: List[Dict] = []
        self.current_rep_rows: List[Dict] = []
        self.recorded_reps: List[Dict] = []
        self.session_id = f"SES_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.rep_counter = 0

        self._build_ui()
        self._refresh_ports()
        self.after(60, self._poll_queue)

    def _build_ui(self) -> None:
        top = ttk.LabelFrame(self, text="Device & Recording Controls", padding=8)
        top.pack(fill="x", padx=10, pady=6)

        ttk.Label(top, text="COM Port:").grid(row=0, column=0, padx=4)
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(top, textvariable=self.port_var, width=14, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=4)
        ttk.Button(top, text="Refresh", command=self._refresh_ports).grid(row=0, column=2, padx=4)
        self.conn_btn = ttk.Button(top, text="Connect", command=self._toggle_connect)
        self.conn_btn.grid(row=0, column=3, padx=4)

        ttk.Label(top, text="Participant ID:").grid(row=0, column=4, padx=4)
        self.pid_var = tk.StringVar(value="P01")
        ttk.Entry(top, textvariable=self.pid_var, width=10).grid(row=0, column=5, padx=4)

        ttk.Label(top, text="Exercise:").grid(row=0, column=6, padx=4)
        self.ex_var = tk.StringVar(value="elbow_flexion")
        ttk.Combobox(top, textvariable=self.ex_var, values=["elbow_flexion"], width=14, state="readonly").grid(row=0, column=7, padx=4)

        ttk.Label(top, text="Form Label:").grid(row=0, column=8, padx=4)
        self.label_var = tk.StringVar(value=CLASSES[0])
        ttk.Combobox(top, textvariable=self.label_var, values=CLASSES, width=16, state="readonly").grid(row=0, column=9, padx=4)

        self.rec_btn = ttk.Button(top, text="Start Recording", command=self._toggle_record)
        self.rec_btn.grid(row=1, column=0, columnspan=2, pady=6, padx=4, sticky="ew")
        ttk.Button(top, text="Tare Load Cell", command=lambda: self._send_cmd("TARE")).grid(row=1, column=2, columnspan=2, pady=6, padx=4, sticky="ew")
        ttk.Button(top, text="Calibrate IMU", command=lambda: self._send_cmd("CAL_IMU")).grid(row=1, column=4, columnspan=2, pady=6, padx=4, sticky="ew")
        ttk.Button(top, text="Save Dataset CSV", command=self._save_csv).grid(row=1, column=8, columnspan=2, pady=6, padx=4, sticky="ew")

        # Live 4-panel plots
        fig = Figure(figsize=(10.5, 4.4), dpi=100)
        self.ax_acc = fig.add_subplot(221)
        self.ax_gyr = fig.add_subplot(222)
        self.ax_ori = fig.add_subplot(223)
        self.ax_frc = fig.add_subplot(224)
        fig.tight_layout(pad=2.0)
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=4)

        # Repetition review table
        bottom = ttk.LabelFrame(self, text="Recorded Repetitions Review (Relabel or Remove Before Saving)", padding=8)
        bottom.pack(fill="x", padx=10, pady=6)
        cols = ("rep_id", "participant", "exercise", "label", "samples")
        self.tree = ttk.Treeview(bottom, columns=cols, show="headings", height=5)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=130)
        self.tree.pack(side="left", fill="x", expand=True)

        btns = ttk.Frame(bottom)
        btns.pack(side="right", padx=8)
        self.relabel_var = tk.StringVar(value=CLASSES[0])
        ttk.Combobox(btns, textvariable=self.relabel_var, values=CLASSES, width=15, state="readonly").pack(pady=3)
        ttk.Button(btns, text="Relabel Selected", command=self._relabel_selected).pack(fill="x", pady=3)
        ttk.Button(btns, text="Remove Selected", command=self._remove_selected).pack(fill="x", pady=3)

        self.status_var = tk.StringVar(value=f"Session: {self.session_id} | Disconnected")
        ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def _refresh_ports(self) -> None:
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])

    def _toggle_connect(self) -> None:
        if self.ser and self.ser.is_open:
            self.running = False
            self.ser.close()
            self.ser = None
            self.conn_btn.config(text="Connect")
            self.status_var.set(f"Session: {self.session_id} | Disconnected")
            return
        port = self.port_var.get()
        if not port:
            messagebox.showwarning("No Port", "Select a COM port first.")
            return
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.5)
            self.running = True
            self.reader_thread = threading.Thread(target=self._serial_loop, daemon=True)
            self.reader_thread.start()
            self.conn_btn.config(text="Disconnect")
            self.status_var.set(f"Session: {self.session_id} | Connected to {port}")
        except Exception as exc:
            messagebox.showerror("Connection Error", str(exc))

    def _send_cmd(self, cmd: str) -> None:
        if self.ser and self.ser.is_open:
            self.ser.write((cmd + "\n").encode("utf-8"))

    def _serial_loop(self) -> None:
        while self.running and self.ser and self.ser.is_open:
            try:
                raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw or raw.startswith("#") or raw.startswith("timestamp"):
                    continue
                parts = raw.split(",")
                if len(parts) < 10:
                    continue
                row = {
                    "timestamp_ms": int(float(parts[0])),
                    "ax": float(parts[1]), "ay": float(parts[2]), "az": float(parts[3]),
                    "gx": float(parts[4]), "gy": float(parts[5]), "gz": float(parts[6]),
                    "pitch_deg": float(parts[7]), "roll_deg": float(parts[8]),
                    "force_n": float(parts[9]),
                }
                self.sample_queue.put(row)
            except Exception:
                continue

    def _toggle_record(self) -> None:
        if not self.recording:
            self.recording = True
            self.current_rep_rows = []
            self.rec_btn.config(text="Stop Recording")
            self.status_var.set(f"Recording {self.label_var.get()} for {self.pid_var.get()}...")
        else:
            self.recording = False
            self.rec_btn.config(text="Start Recording")
            if self.current_rep_rows:
                self.rep_counter += 1
                rep_id = f"{self.session_id}_R{self.rep_counter:03d}"
                entry = {
                    "rep_id": rep_id,
                    "participant_id": self.pid_var.get().strip() or "P01",
                    "session_id": self.session_id,
                    "exercise_type": self.ex_var.get(),
                    "form_label": self.label_var.get(),
                    "rows": list(self.current_rep_rows),
                }
                self.recorded_reps.append(entry)
                self.tree.insert("", "end", iid=rep_id, values=(rep_id, entry["participant_id"], entry["exercise_type"], entry["form_label"], len(entry["rows"])))
                self.status_var.set(f"Captured {rep_id} ({len(entry['rows'])} samples)")

    def _relabel_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        new_lbl = self.relabel_var.get()
        for rid in sel:
            for item in self.recorded_reps:
                if item["rep_id"] == rid:
                    item["form_label"] = new_lbl
                    self.tree.item(rid, values=(rid, item["participant_id"], item["exercise_type"], new_lbl, len(item["rows"])))

    def _remove_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        self.recorded_reps = [r for r in self.recorded_reps if r["rep_id"] not in sel]
        for rid in sel:
            self.tree.delete(rid)

    def _save_csv(self) -> None:
        if not self.recorded_reps:
            messagebox.showinfo("Empty", "No recorded repetitions to save.")
            return
        all_rows = []
        for rep in self.recorded_reps:
            for r in rep["rows"]:
                all_rows.append({
                    "participant_id": rep["participant_id"],
                    "session_id": rep["session_id"],
                    "rep_id": rep["rep_id"],
                    "exercise_type": rep["exercise_type"],
                    "form_label": rep["form_label"],
                    "dataset_source": "real_hardware_esp32",
                    **r,
                })
        out_path = DATASET_DIR / f"hardware_dataset_{self.session_id}.csv"
        pd.DataFrame(all_rows).to_csv(out_path, index=False)
        messagebox.showinfo("Saved", f"Saved {len(all_rows)} samples to:\n{out_path}")

    def _poll_queue(self) -> None:
        updated = False
        while not self.sample_queue.empty():
            row = self.sample_queue.get_nowait()
            self.live_buf.append(row)
            if self.recording:
                self.current_rep_rows.append(row)
            updated = True
        if len(self.live_buf) > 200:
            self.live_buf = self.live_buf[-200:]
        if updated:
            self._redraw_plots()
        self.after(60, self._poll_queue)

    def _redraw_plots(self) -> None:
        xs = list(range(len(self.live_buf)))
        for ax, title, keys in [
            (self.ax_acc, "Accelerometer (m/s^2)", ["ax", "ay", "az"]),
            (self.ax_gyr, "Gyroscope (deg/s)", ["gx", "gy", "gz"]),
            (self.ax_ori, "Limb Orientation (deg)", ["pitch_deg", "roll_deg"]),
            (self.ax_frc, "Pulling Force (N)", ["force_n"]),
        ]:
            ax.clear()
            for k in keys:
                ax.plot(xs, [r[k] for r in self.live_buf], label=k)
            ax.set_title(title, fontsize=9)
            ax.legend(loc="upper right", fontsize=7)
            ax.grid(alpha=0.3)
        self.canvas.draw_idle()


if __name__ == "__main__":
    DataCollectorApp().mainloop()
