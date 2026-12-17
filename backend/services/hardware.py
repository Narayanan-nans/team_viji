"""Safety-bounded simulated resistance and force abstractions."""
from __future__ import annotations

import math
import time

from ..config import MAX_FORCE, MAX_RESISTANCE, MIN_RESISTANCE


class ResistanceController:
    def __init__(self) -> None:
        self.value = MIN_RESISTANCE
        self.emergency = False
        self.last_command = time.monotonic()

    def set_resistance(self, value: float) -> float:
        if self.emergency:
            self.value = MIN_RESISTANCE
            return self.value
        self.value = min(MAX_RESISTANCE, max(MIN_RESISTANCE, float(value)))
        self.last_command = time.monotonic()
        return self.value

    def increase_resistance(self, step: float = 1.0) -> float:
        return self.set_resistance(self.value + step)

    def decrease_resistance(self, step: float = 3.0) -> float:
        return self.set_resistance(self.value - step)

    def stop(self) -> None:
        self.value = MIN_RESISTANCE

    def emergency_stop(self) -> None:
        self.emergency = True
        self.stop()

    def watchdog(self, timeout: float = 2.0) -> None:
        if time.monotonic() - self.last_command > timeout:
            self.stop()


class ForceSensor:
    def __init__(self, maximum_safe_force: float = MAX_FORCE) -> None:
        self.maximum_safe_force = maximum_safe_force

    def validate(self, force: float | None) -> float:
        if force is None or not math.isfinite(float(force)):
            raise ValueError("Force sensor is disconnected or invalid")
        force = float(force)
        if force > self.maximum_safe_force:
            raise OverflowError("Maximum safe force exceeded")
        return force

