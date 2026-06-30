"""Small shared utilities."""

from __future__ import annotations

import re
import time
from pathlib import Path


class FPSCounter:
    """Smooth frames-per-second measurements for a real-time loop."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self._smoothing = smoothing
        self._last_time = time.perf_counter()
        self.value = 0.0

    def tick(self) -> float:
        """Update and return the smoothed FPS value."""
        now = time.perf_counter()
        delta = now - self._last_time
        self._last_time = now

        if delta <= 0:
            return self.value

        instant = 1.0 / delta
        if self.value <= 0:
            self.value = instant
        else:
            self.value = (self.value * self._smoothing) + (
                instant * (1.0 - self._smoothing)
            )
        return self.value


def sanitize_gesture_name(name: str) -> str:
    """Convert user-facing names into safe JSON file names."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "gesture"


def next_gesture_name(gestures_dir: Path, prefix: str = "gesture") -> str:
    """Return the next available gestureNN name."""
    gestures_dir.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = f"{prefix}{index:02d}"
        if not (gestures_dir / f"{candidate}.json").exists():
            return candidate
        index += 1


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a float to an inclusive range."""
    return max(low, min(high, value))
