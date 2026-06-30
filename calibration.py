"""Gesture calibration workflow."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from config import AppConfig
from hand_tracker import HandData
from normalizer import normalize_landmarks
from storage import GestureProfile, GestureStorage


@dataclass
class CalibrationStatus:
    """Current calibration state for the HUD."""

    active: bool = False
    status: str = "IDLE"
    progress: float = 0.0
    message: str = ""
    sub_message: str = ""


class CalibrationSession:
    """Capture, average, normalize, and save a two-hand gesture."""

    def __init__(self, config: AppConfig, storage: GestureStorage) -> None:
        self.config = config
        self.storage = storage
        self._started_at: float | None = None
        self._capture_started_at: float | None = None
        self._samples: list[np.ndarray] = []
        self._gesture_name = config.default_gesture_name

    def start(self, gesture_name: str) -> None:
        """Start the hands-free countdown before collecting samples."""
        self._started_at = time.perf_counter()
        self._capture_started_at = None
        self._samples = []
        self._gesture_name = gesture_name

    def cancel(self) -> None:
        """Cancel the current calibration."""
        self._started_at = None
        self._capture_started_at = None
        self._samples = []

    @property
    def active(self) -> bool:
        """Return True while calibration is running."""
        return self._started_at is not None

    def update(self, hands: list[HandData]) -> tuple[CalibrationStatus, GestureProfile | None]:
        """Capture the current frame if possible and finish when time expires."""
        if self._started_at is None:
            return CalibrationStatus(), None

        now = time.perf_counter()
        countdown_elapsed = now - self._started_at
        if countdown_elapsed < self.config.calibration_countdown:
            remaining = self.config.calibration_countdown - countdown_elapsed
            return CalibrationStatus(
                active=True,
                status="GET READY",
                progress=countdown_elapsed / self.config.calibration_countdown,
                message=f"Get ready {remaining:0.1f}s",
                sub_message="Move both hands into position",
            ), None

        if self._capture_started_at is None:
            if len(hands) != 2:
                return CalibrationStatus(
                    active=True,
                    status="WAITING FOR HANDS",
                    progress=0.0,
                    message="Show both hands",
                    sub_message="Capture starts automatically",
                ), None
            self._capture_started_at = now

        elapsed = now - self._capture_started_at
        progress = min(elapsed / self.config.calibration_duration, 1.0)

        if len(hands) == 2:
            self._samples.append(np.stack([hand.landmarks for hand in hands], axis=0))
            status = CalibrationStatus(
                active=True,
                status="CALIBRATING",
                progress=progress,
                message="CALIBRATING",
                sub_message="Hold Still",
            )
        else:
            status = CalibrationStatus(
                active=True,
                status="NEED TWO HANDS",
                progress=progress,
                message="Need two hands",
                sub_message="Capture continues when both are visible",
            )

        if elapsed < self.config.calibration_duration:
            return status, None

        if not self._samples:
            self.cancel()
            return CalibrationStatus(
                active=False,
                status="FAILED",
                progress=0.0,
                message="Need two hands",
            ), None

        averaged = np.mean(np.stack(self._samples, axis=0), axis=0)
        normalized = normalize_landmarks(averaged)
        profile = self.storage.save(
            self._gesture_name,
            normalized,
            samples=len(self._samples),
            threshold=self.config.threshold,
        )
        self.cancel()
        return CalibrationStatus(
            active=False,
            status="SAVED",
            progress=1.0,
            message="Gesture saved",
            sub_message=profile.name,
        ), profile
