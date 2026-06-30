"""MediaPipe Hands integration and hand debug drawing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from config import AppConfig


@dataclass
class HandData:
    """One tracked hand."""

    landmarks: np.ndarray
    mediapipe_landmarks: object
    bbox: tuple[int, int, int, int]


class HandTracker:
    """Track up to two hands using MediaPipe Hands."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.model = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.max_hands,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.55,
        )

    def process(self, frame) -> list[HandData]:
        """Detect hands in a BGR OpenCV frame."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.model.process(rgb)

        if not results.multi_hand_landmarks:
            return []

        height, width = frame.shape[:2]
        hands: list[tuple[float, HandData]] = []
        for hand_landmarks in results.multi_hand_landmarks[: self.config.max_hands]:
            points = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            )
            xs = [int(lm.x * width) for lm in hand_landmarks.landmark]
            ys = [int(lm.y * height) for lm in hand_landmarks.landmark]
            padding = 14
            bbox = (
                max(min(xs) - padding, 0),
                max(min(ys) - padding, 0),
                min(max(xs) + padding, width - 1),
                min(max(ys) + padding, height - 1),
            )
            hands.append((float(points[:, 0].mean()), HandData(points, hand_landmarks, bbox)))

        hands.sort(key=lambda item: item[0])
        return [item[1] for item in hands]

    def draw(self, frame, hands: list[HandData]) -> None:
        """Draw skeleton, landmarks, landmark IDs, and bounding boxes."""
        colors = self.config.colors
        height, width = frame.shape[:2]
        landmark_spec = self.mp_drawing.DrawingSpec(
            color=colors.landmark,
            thickness=1,
            circle_radius=2,
        )
        connection_spec = self.mp_drawing.DrawingSpec(
            color=colors.connection,
            thickness=2,
            circle_radius=1,
        )

        for hand in hands:
            self.mp_drawing.draw_landmarks(
                frame,
                hand.mediapipe_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                landmark_drawing_spec=landmark_spec,
                connection_drawing_spec=connection_spec,
            )

            for index, landmark in enumerate(hand.mediapipe_landmarks.landmark):
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                cv2.circle(frame, (x, y), 3, colors.landmark, -1, cv2.LINE_AA)
                if self.config.show_landmark_ids:
                    cv2.putText(
                        frame,
                        str(index),
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        colors.hud_text,
                        1,
                        cv2.LINE_AA,
                    )

            if self.config.draw_boxes:
                x1, y1, x2, y2 = hand.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), colors.connection, 2)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.model.close()
