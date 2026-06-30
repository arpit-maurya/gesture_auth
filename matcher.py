"""Gesture matching strategy.

Replace this module to add a different matching algorithm without touching the
camera, tracker, HUD, calibration, or storage modules.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from config import AppConfig
from storage import GestureProfile
from utils import clamp


@dataclass
class MatchResult:
    """Current gesture match state."""

    state: str
    similarity: float
    distance: float | None
    hold_progress: float
    is_match: bool


class GestureMatcher:
    """Euclidean-distance gesture matcher with a hold-to-match gate."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._above_threshold_since: float | None = None

    def reset_hold(self) -> None:
        """Clear any in-progress match hold timer."""
        self._above_threshold_since = None

    def compare(
        self,
        current_landmarks: np.ndarray | None,
        profile: GestureProfile | None,
    ) -> MatchResult:
        """Compare current normalized landmarks against a saved profile."""
        if profile is None:
            self.reset_hold()
            return MatchResult("NO GESTURE", 0.0, None, 0.0, False)

        if current_landmarks is None:
            self.reset_hold()
            return MatchResult("NO HAND", 0.0, None, 0.0, False)

        current = np.asarray(current_landmarks, dtype=np.float32).reshape(-1, 3)
        saved = np.asarray(profile.normalized_landmarks, dtype=np.float32).reshape(-1, 3)
        if current.shape != saved.shape:
            self.reset_hold()
            return MatchResult("NO MATCH", 0.0, None, 0.0, False)

        distance = float(np.sqrt(np.mean(np.sum((current - saved) ** 2, axis=1))))
        similarity = clamp(100.0 * (1.0 - distance), 0.0, 100.0)
        threshold = profile.threshold

        now = time.perf_counter()
        if similarity >= threshold:
            if self._above_threshold_since is None:
                self._above_threshold_since = now
            elapsed = now - self._above_threshold_since
            progress = clamp(elapsed / self.config.hold_time, 0.0, 1.0)
            if elapsed >= self.config.hold_time:
                return MatchResult("MATCH", similarity, distance, progress, True)
            return MatchResult("HOLD", similarity, distance, progress, False)

        self.reset_hold()
        return MatchResult("NO MATCH", similarity, distance, 0.0, False)
