from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum, auto

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
    drawing_styles,
    drawing_utils,
)

class Stage(Enum):
    CALIB_OPEN = auto()
    CALIB_PINCH = auto()
    CALIB_FIST = auto()
    CALIB_TAPPING = auto()
    CALIB_CLENCHING = auto()
    SUMMARY = auto()

@dataclass(frozen=True)
class TrackerConfig:
    model_path: str = "hand_landmarker.task"
    camera_index: int = 0
    window_name: str = "Hand Tracking"
    num_hands: int = 1
    min_confidence: float = 0.6

    min_cutoff: float = 1.0            # Lower = less jitter when still
    beta: float = 0.05                 # Higher = less lag when moving fast
    d_cutoff: float = 1.0              # Derivative cutoff frequency
    filter_reset_timeout: float = 0.3  # Seconds before resetting a lost hand's filter

    exit_key: int = 27                 # ESC

WRITST=0
THUMB_TIP=4
INDEX_TIP=8
MIDDLE_MCP=9
FINGER_TIPS=(8, 12, 16, 20)

def ComputeHandMetrics(raw_coords: np.ndarray, width: int, height: int) -> tuple[float, float]:
    pts = raw_coords[:, :2]*np.array([width, height], dtype=np.float64)
    palm_size = float(np.linalg.norm(pts[MIDDLE_MCP])-pts[WRIST])
    if palm_size < 1e-6:
        return 0.0, 0.0
    tap_ratio = float(np.linalg.norm(pts[THUMB_TIP]-pts[INDEX_TIP]))/palm_size
    tip_dists = [np.linalg.norm(pts[i]-pts[WRIST]) for i in FINGER_TIPS]
    clench_ratio = float(np.mean(tip_dists))/palm_size

    return tap_ratio, clench_ratio

@dataclass
class CalibrationProfile:
    hand_label: str = "Unknown"
    tap_min: float = 0.0
    tap_max: float = 1.0
    clench_min: float = 0.0
    clench_max: float = 1.0

    @staticmethod
    def _norm(val: float, low: float, high: float):
        return float(np.clip((cal-low)/max(high-low, 1e-6), 0.0, 1.0))
    
    def norm_finger_tap(self, ratio: float) -> float:
        return self._norm(ratio, self.tap_min, self.tap_max)
    
    def norm_hand_clench(self, ratio: float) -> float:
        return self._norm(ratio, self.clench_min, self.clench_max)

@dataclass
class TrackedHand:
    label: str
    landmarks: list[NormalizedLandmark]
    coords: np.ndarray  # Shape (21, 3): smoothed (x, y, z) coordinates
    raw_coords: np.ndarray

class OneEuroFilter:
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
        reset_timeout: float = 0.3,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset_timeout = reset_timeout
        self.reset()

    def reset(self) -> None:
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, timestamp: float) -> np.ndarray:
        if self._t_prev is None or (timestamp - self._t_prev) > self.reset_timeout:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = timestamp
            return x.copy()

        dt = timestamp - self._t_prev
        if dt <= 0.0:
            return self._x_prev.copy()

        alpha_d = self._alpha(self.d_cutoff, dt)
        dx = (x - self._x_prev) / dt
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat

class HandTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._detector = self._create_detector(config)
        self._filters: dict[str, OneEuroFilter] = {}
        self._last_timestamp_ms: int = 0

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._detector.close()

    @staticmethod
    def _create_detector(config: TrackerConfig) -> HandLandmarker:
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_confidence,
            min_hand_presence_confidence=config.min_confidence,
            min_tracking_confidence=config.min_confidence,
        )
        return HandLandmarker.create_from_options(options)

    def _new_filter(self) -> OneEuroFilter:
        return OneEuroFilter(
            min_cutoff=self.config.min_cutoff,
            beta=self.config.beta,
            d_cutoff=self.config.d_cutoff,
            reset_timeout=self.config.filter_reset_timeout,
        )

    def _next_timestamp(self) -> tuple[float, int]:
        now = time.monotonic()
        timestamp_ms = max(int(now * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        return now, timestamp_ms

    @staticmethod
    def _extract_label(handedness: list, index: int) -> str:
        if index < len(handedness) and handedness[index]:
            return handedness[index][0].category_name
        return f"hand_{index}"

    @staticmethod
    def _to_landmarks(
        raw_landmarks: list[NormalizedLandmark],
        coords: np.ndarray,
    ) -> list[NormalizedLandmark]:
        return [
            NormalizedLandmark(
                x=float(x),
                y=float(y),
                z=float(z),
                visibility=lm.visibility,
                presence=lm.presence,
            )
            for lm, (x, y, z) in zip(raw_landmarks, coords)
        ]

    def process(self, rgb_frame: np.ndarray) -> list[TrackedHand]:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        now, timestamp_ms = self._next_timestamp()
        result = self._detector.detect_for_video(mp_image, timestamp_ms)

        tracked_hands: list[TrackedHand] = []
        used_keys: set[str] = set()

        for i, raw_hand in enumerate(result.hand_landmarks):
            label = self._extract_label(result.handedness, i)
            filter_key = label if label not in used_keys else f"{label}_{i}"
            used_keys.add(filter_key)

            hand_filter = self._filters.setdefault(filter_key, self._new_filter())
            raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in raw_hand], dtype=np.float64)
            smoothed_coords = hand_filter(raw_coords, now)

            tracked_hands.append(
                TrackedHand(
                    label=label,
                    landmarks=self._to_landmarks(raw_hand, smoothed_coords),
                    coords=smoothed_coords,
                )
            )

        return tracked_hands

def draw_hands(rgb_frame: np.ndarray, hands: list[TrackedHand]) -> np.ndarray:
    output = rgb_frame.copy()
    for hand in hands:
        drawing_utils.draw_landmarks(
            output,
            hand.landmarks,
            HandLandmarksConnections.HAND_CONNECTIONS,
            drawing_styles.get_default_hand_landmarks_style(),
            drawing_styles.get_default_hand_connections_style(),
        )
    return output

def run(config: TrackerConfig) -> None:
    cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {config.camera_index}.")

    try:
        with HandTracker(config) as tracker:
            while True:
                ok, bgr_frame = cap.read()
                if not ok:
                    break

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                hands = tracker.process(rgb_frame)
                annotated_rgb = draw_hands(rgb_frame, hands)

                cv2.imshow(config.window_name, cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
                if (cv2.waitKey(1) & 0xFF) == config.exit_key:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    run(TrackerConfig())

if __name__ == "__main__":
    main()