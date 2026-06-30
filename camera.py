"""Webcam capture wrapper."""

from __future__ import annotations

import cv2

from config import AppConfig


class Camera:
    """OpenCV camera helper with mirrored preview frames."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.capture = cv2.VideoCapture(config.camera_index)
        if self.capture.isOpened():
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
            self.capture.set(cv2.CAP_PROP_FPS, config.target_fps)

    @property
    def is_open(self) -> bool:
        """Return True when the camera was opened successfully."""
        return bool(self.capture.isOpened())

    def read(self):
        """Read one mirrored frame. Returns None on failure."""
        ok, frame = self.capture.read()
        if not ok:
            return None
        return cv2.flip(frame, 1)

    def release(self) -> None:
        """Release the camera device."""
        self.capture.release()
