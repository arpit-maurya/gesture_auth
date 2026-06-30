"""Application configuration for gesture_auth."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
GESTURES_DIR = BASE_DIR / "gestures"
SCRIPTS_DIR = BASE_DIR / "scripts"
SCRIPT_BINDINGS_FILE = BASE_DIR / "gesture_scripts.json"


@dataclass(frozen=True)
class Colors:
    """BGR colors used by OpenCV drawing functions."""

    background: tuple[int, int, int] = (12, 18, 24)
    hud_border: tuple[int, int, int] = (95, 220, 255)
    hud_text: tuple[int, int, int] = (210, 245, 255)
    match: tuple[int, int, int] = (80, 255, 120)
    calibrating: tuple[int, int, int] = (0, 230, 255)
    no_match: tuple[int, int, int] = (55, 75, 255)
    hand_detected: tuple[int, int, int] = (255, 170, 80)
    landmark: tuple[int, int, int] = (50, 230, 255)
    connection: tuple[int, int, int] = (80, 255, 120)
    grid: tuple[int, int, int] = (45, 65, 72)


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings for the gesture recognition app."""

    camera_index: int = 0
    target_fps: int = 30
    frame_width: int = 1280
    frame_height: int = 720
    max_hands: int = 2
    threshold: float = 80.0
    hold_time: float = 1.0
    calibration_countdown: float = 2.0
    calibration_duration: float = 3.0
    window_title: str = "gesture_auth"
    show_landmark_ids: bool = True
    draw_boxes: bool = True
    draw_grid: bool = True
    gestures_dir: Path = GESTURES_DIR
    scripts_dir: Path = SCRIPTS_DIR
    script_bindings_file: Path = SCRIPT_BINDINGS_FILE
    default_gesture_name: str = "gesture01"
    colors: Colors = Colors()
