"""OpenCV debug HUD drawing."""

from __future__ import annotations

import cv2

from calibration import CalibrationStatus
from config import AppConfig
from matcher import MatchResult
from script_runner import ScriptStatus
from storage import GestureProfile


def _box(frame, top_left, bottom_right, color, alpha: float = 0.5) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    cv2.rectangle(frame, top_left, bottom_right, (85, 225, 255), 1)


def _bar(value: float, width: int = 18) -> str:
    filled = int(max(0, min(width, round(value * width))))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _state_color(config: AppConfig, state: str, calibration: CalibrationStatus, hands: int):
    if calibration.active:
        return config.colors.calibrating
    if state == "MATCH":
        return config.colors.match
    if hands > 0 and state in {"NO GESTURE", "NO HAND"}:
        return config.colors.hand_detected
    return config.colors.no_match


def draw_grid(frame, config: AppConfig) -> None:
    """Draw a faint debug grid."""
    if not config.draw_grid:
        return

    height, width = frame.shape[:2]
    step = 80
    for x in range(0, width, step):
        cv2.line(frame, (x, 0), (x, height), config.colors.grid, 1)
    for y in range(0, height, step):
        cv2.line(frame, (0, y), (width, y), config.colors.grid, 1)


def draw_hud(
    frame,
    config: AppConfig,
    fps: float,
    hands_count: int,
    match: MatchResult,
    calibration: CalibrationStatus,
    current_profile: GestureProfile | None,
    loaded_names: list[str],
    script_status: ScriptStatus,
    transient_message: str = "",
) -> None:
    """Draw the full movie-style debug overlay."""
    height, width = frame.shape[:2]
    colors = config.colors
    state_color = _state_color(config, match.state, calibration, hands_count)
    profile_name = current_profile.name if current_profile else "NONE"
    loaded_profile = "YES" if current_profile else "NO"
    threshold = current_profile.threshold if current_profile else config.threshold
    confidence_color = (
        colors.match
        if match.similarity >= threshold and not calibration.active
        else state_color
    )

    _box(frame, (14, 14), (455, 342), colors.background, 0.58)
    rows = [
        ("FPS", f"{fps:05.1f}"),
        ("HANDS", str(hands_count)),
        ("STATE", match.state),
        ("SIMILARITY", f"{match.similarity:05.1f}%"),
        ("CALIBRATION", calibration.status),
        ("HOLD", f"{match.hold_progress * config.hold_time:0.1f}s"),
        ("GESTURE", profile_name),
        ("PROFILE", loaded_profile),
        ("SCRIPT", script_status.script),
        ("SCRIPT STATE", script_status.state),
    ]

    y = 42
    for label, value in rows:
        color = state_color if label == "STATE" else colors.hud_text
        cv2.putText(
            frame,
            f"{label:<12}: {value}",
            (28, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            1,
            cv2.LINE_AA,
        )
        y += 24

    cv2.putText(
        frame,
        f"CONF {_bar(match.similarity / 100.0)}",
        (28, y + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        confidence_color,
        1,
        cv2.LINE_AA,
    )

    meter_x1, meter_y1 = 28, y + 18
    meter_x2, meter_y2 = 360, y + 30
    cv2.rectangle(frame, (meter_x1, meter_y1), (meter_x2, meter_y2), (60, 80, 88), 1)
    fill = int((meter_x2 - meter_x1) * max(0.0, min(1.0, match.similarity / 100.0)))
    cv2.rectangle(
        frame,
        (meter_x1, meter_y1),
        (meter_x1 + fill, meter_y2),
        confidence_color,
        -1,
    )

    if script_status.detail:
        cv2.putText(
            frame,
            f"DETAIL: {script_status.detail[:56]}",
            (28, meter_y2 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            colors.hud_text,
            1,
            cv2.LINE_AA,
        )

    bottom_top = max(height - 72, 0)
    _box(frame, (14, bottom_top), (min(width - 14, 780), height - 14), colors.background, 0.54)
    controls = "C record | L load | N new | TAB cycle | R recalibrate | D delete | Q quit"
    cv2.putText(
        frame,
        controls,
        (28, height - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        colors.hud_text,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Saved: {', '.join(loaded_names) if loaded_names else 'none'}",
        (28, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        colors.hud_text,
        1,
        cv2.LINE_AA,
    )

    message = calibration.message or transient_message
    sub_message = calibration.sub_message
    if message:
        lines = [message] + ([sub_message] if sub_message else [])
        sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0] for line in lines]
        box_width = max(size[0] for size in sizes)
        box_height = 54 + (34 * (len(lines) - 1))
        x = max((width - box_width) // 2, 12)
        y_mid = max(height // 2, 80)
        _box(
            frame,
            (x - 18, y_mid - 40),
            (x + box_width + 18, y_mid - 40 + box_height),
            colors.background,
            0.65,
        )
        for index, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (x, y_mid + (index * 34)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                state_color,
                2,
                cv2.LINE_AA,
            )
