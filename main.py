"""Entry point for gesture_auth."""

from __future__ import annotations

import time

import cv2
import numpy as np

from calibration import CalibrationSession, CalibrationStatus
from camera import Camera
from config import AppConfig
from hand_tracker import HandTracker
from hud import draw_grid, draw_hud
from matcher import GestureMatcher
from normalizer import normalize_landmarks
from script_runner import WindowsScriptRunner
from storage import GestureProfile, GestureStorage
from utils import FPSCounter, next_gesture_name


def _stack_current_landmarks(hands) -> np.ndarray | None:
    if len(hands) not in {1, 2}:
        return None
    return np.stack([hand.landmarks for hand in hands], axis=0)


def _cycle_profile(
    storage: GestureStorage,
    current: GestureProfile | None,
) -> GestureProfile | None:
    names = storage.list_names()
    if not names:
        return None
    if current is None or current.name not in names:
        return storage.load(names[0])
    next_index = (names.index(current.name) + 1) % len(names)
    return storage.load(names[next_index])


def main() -> None:
    """Run the real-time gesture recognition app."""
    config = AppConfig()
    storage = GestureStorage(config)
    matcher = GestureMatcher(config)
    script_runner = WindowsScriptRunner(config)
    calibration = CalibrationSession(config, storage)
    camera = Camera(config)

    if not camera.is_open:
        print("Camera unavailable. Check camera index and permissions.")
        return

    tracker = HandTracker(config)
    fps_counter = FPSCounter()
    current_profile = storage.load_first()
    current_gesture_name = (
        current_profile.name
        if current_profile
        else next_gesture_name(config.gestures_dir)
    )
    transient_message = "Gesture Loaded" if current_profile else "No Gesture Saved"
    message_until = time.perf_counter() + 2.0

    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("Camera read failed. Shutting down gracefully.")
                break

            fps = fps_counter.tick()
            hands = tracker.process(frame)
            tracker.draw(frame, hands)
            draw_grid(frame, config)

            calibration_status = CalibrationStatus()
            if calibration.active:
                calibration_status, saved_profile = calibration.update(hands)
                if saved_profile is not None:
                    current_profile = saved_profile
                    current_gesture_name = saved_profile.name
                    matcher.reset_hold()
                    transient_message = "Gesture saved"
                    message_until = time.perf_counter() + 1.8

            normalized_current = None
            current_landmarks = _stack_current_landmarks(hands)
            if current_landmarks is not None and not calibration.active:
                try:
                    normalized_current = normalize_landmarks(current_landmarks)
                except ValueError:
                    normalized_current = None

            match_result = matcher.compare(normalized_current, current_profile)
            script_status = script_runner.status_for(
                current_profile.name if current_profile else None
            )
            if match_result.is_match and current_profile is not None:
                script_status = script_runner.trigger(current_profile.name)
            else:
                script_runner.reset_match()

            if time.perf_counter() >= message_until:
                transient_message = ""

            draw_hud(
                frame,
                config,
                fps=fps,
                hands_count=len(hands),
                match=match_result,
                calibration=calibration_status,
                current_profile=current_profile,
                loaded_names=storage.list_names(),
                script_status=script_status,
                transient_message=transient_message,
            )

            cv2.imshow(config.window_title, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("n"), ord("N")):
                current_gesture_name = next_gesture_name(config.gestures_dir)
                current_profile = None
                matcher.reset_hold()
                transient_message = f"New gesture: {current_gesture_name}"
                message_until = time.perf_counter() + 1.8

            if key in (ord("l"), ord("L")):
                loaded = storage.load(current_gesture_name) or storage.load_first()
                current_profile = loaded
                matcher.reset_hold()
                transient_message = "Gesture Loaded" if loaded else "No Gesture Saved"
                message_until = time.perf_counter() + 1.8

            if key == 9:
                current_profile = _cycle_profile(storage, current_profile)
                if current_profile is not None:
                    current_gesture_name = current_profile.name
                    transient_message = f"Loaded: {current_profile.name}"
                else:
                    transient_message = "No Gesture Saved"
                matcher.reset_hold()
                message_until = time.perf_counter() + 1.8

            if key in (ord("d"), ord("D")):
                if current_profile is not None and storage.delete(current_profile.name):
                    transient_message = f"Deleted: {current_profile.name}"
                    current_profile = storage.load_first()
                    current_gesture_name = (
                        current_profile.name
                        if current_profile
                        else next_gesture_name(config.gestures_dir)
                    )
                else:
                    transient_message = "No gesture to delete"
                matcher.reset_hold()
                message_until = time.perf_counter() + 1.8

            if key in (ord("c"), ord("C"), ord("r"), ord("R")):
                calibration.start(current_gesture_name)
                matcher.reset_hold()
                transient_message = ""

    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
