"""JSON storage for gesture profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import AppConfig
from normalizer import LANDMARKS_PER_HAND
from utils import sanitize_gesture_name


@dataclass
class GestureProfile:
    """A saved gesture and its matching settings."""

    name: str
    created_at: str
    samples: int
    normalized_landmarks: np.ndarray
    threshold: float
    path: Path | None = None


class GestureStorage:
    """Read, write, list, and delete gesture JSON files."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.gestures_dir = config.gestures_dir
        self.gestures_dir.mkdir(parents=True, exist_ok=True)

    def list_names(self) -> list[str]:
        """Return all saved gesture names sorted by file name."""
        return [path.stem for path in sorted(self.gestures_dir.glob("*.json"))]

    def save(
        self,
        name: str,
        normalized_landmarks: np.ndarray,
        samples: int,
        threshold: float | None = None,
    ) -> GestureProfile:
        """Save a gesture profile and return the saved object."""
        safe_name = sanitize_gesture_name(name)
        profile = GestureProfile(
            name=safe_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            samples=samples,
            normalized_landmarks=np.asarray(normalized_landmarks, dtype=np.float32),
            threshold=threshold if threshold is not None else self.config.threshold,
            path=self.gestures_dir / f"{safe_name}.json",
        )
        payload = {
            "name": profile.name,
            "creation_date": profile.created_at,
            "number_of_samples": profile.samples,
            "normalized_landmarks": profile.normalized_landmarks.tolist(),
            "threshold": profile.threshold,
        }
        with open(profile.path, "w", encoding="utf-8") as gesture_file:
            json.dump(payload, gesture_file, indent=2)
        return profile

    def load(self, name: str) -> GestureProfile | None:
        """Load a gesture profile. Corrupted or invalid JSON returns None."""
        path = self.gestures_dir / f"{sanitize_gesture_name(name)}.json"
        try:
            with open(path, "r", encoding="utf-8") as gesture_file:
                payload = json.load(gesture_file)

            landmarks = np.asarray(payload["normalized_landmarks"], dtype=np.float32)
            if landmarks.ndim != 3 or landmarks.shape[1:] != (LANDMARKS_PER_HAND, 3):
                return None

            return GestureProfile(
                name=str(payload.get("name", path.stem)),
                created_at=str(payload.get("creation_date", "")),
                samples=int(payload.get("number_of_samples", 0)),
                normalized_landmarks=landmarks,
                threshold=float(payload.get("threshold", self.config.threshold)),
                path=path,
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def load_first(self) -> GestureProfile | None:
        """Load the first valid gesture profile, if one exists."""
        for name in self.list_names():
            profile = self.load(name)
            if profile is not None:
                return profile
        return None

    def delete(self, name: str) -> bool:
        """Delete a saved gesture by name."""
        path = self.gestures_dir / f"{sanitize_gesture_name(name)}.json"
        try:
            path.unlink(missing_ok=False)
            return True
        except OSError:
            return False
