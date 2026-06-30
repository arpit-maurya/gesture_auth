"""Landmark normalization for gesture matching."""

from __future__ import annotations

import math

import numpy as np


LANDMARKS_PER_HAND = 21


def _rotation_reference(points: np.ndarray) -> np.ndarray:
    """Choose a stable 2D vector used to remove in-frame rotation."""
    hands = points.reshape(-1, LANDMARKS_PER_HAND, 3)

    if hands.shape[0] == 2:
        wrist_delta = hands[1, 0, :2] - hands[0, 0, :2]
        if np.linalg.norm(wrist_delta) > 1e-6:
            return wrist_delta

    # Fallback: wrist to middle-finger MCP on the first visible hand.
    hand_axis = hands[0, 9, :2] - hands[0, 0, :2]
    if np.linalg.norm(hand_axis) > 1e-6:
        return hand_axis

    return np.array([1.0, 0.0], dtype=np.float32)


def normalize_landmarks(landmarks: np.ndarray | list) -> np.ndarray:
    """
    Normalize 1 or 2 hands for translation, rotation, and scale.

    Input shape: ``(hands, 21, 3)``.
    Output shape matches the input.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 3 or points.shape[1:] != (LANDMARKS_PER_HAND, 3):
        raise ValueError("Expected landmarks shaped as (hands, 21, 3).")

    original_shape = points.shape
    flat = points.reshape(-1, 3).copy()

    flat -= flat.mean(axis=0, keepdims=True)

    reference = _rotation_reference(flat.reshape(original_shape))
    angle = math.atan2(float(reference[1]), float(reference[0]))
    cos_a = math.cos(-angle)
    sin_a = math.sin(-angle)
    rotation = np.array(
        [[cos_a, -sin_a], [sin_a, cos_a]],
        dtype=np.float32,
    )
    flat[:, :2] = flat[:, :2] @ rotation.T

    scale = float(np.sqrt(np.mean(np.sum(flat * flat, axis=1))))
    if scale > 1e-6:
        flat /= scale

    return flat.reshape(original_shape)
