"""Replaceable device transports."""
from __future__ import annotations

import csv
import io
from abc import ABC, abstractmethod

import serial


class DeviceTransport(ABC):
    @abstractmethod
    def read_sample(self) -> dict | None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class SerialTransport(DeviceTransport):
    def __init__(self, port: str, baud: int = 115200):
        self.connection = serial.Serial(port, baud, timeout=1)

    def read_sample(self) -> dict | None:
        line = self.connection.readline().decode("utf-8", errors="ignore").strip()
        if not line or line.startswith("timestamp"):
            return None
        values = next(csv.reader(io.StringIO(line)))
        if len(values) != 7:
            return None
        keys = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"]
        try:
            return {key: float(value) for key, value in zip(keys, values)}
        except ValueError:
            return None

    def close(self) -> None:
        self.connection.close()


class WiFiTransport(DeviceTransport):
    def read_sample(self) -> dict | None:
        raise NotImplementedError("Wi-Fi transport is an extension point")
    def close(self) -> None:
        return None

