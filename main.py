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
from camera import open_tuned_camera

class Stage(Enum):
    CALIB_OPEN = auto()
    CALIB_PINCH = auto()
    CALIB_FIST = auto()
    TEST_TAPPING = auto()
    TEST_CLENCHING = auto()
    SUMMARY = auto()


STAGE_PROMPTS: dict[Stage, str] = {
    Stage.CALIB_OPEN: "Calibrare 1/3: Tine palma DESCHISA",
    Stage.CALIB_PINCH: "Calibrare 2/3: Lipeste degetul mare de aratator",
    Stage.CALIB_FIST: "Calibrare 3/3: Strange PUMNUL",
    Stage.TEST_TAPPING: "Test 1/2: Atinge rapid degetul mare si aratatorul",
    Stage.TEST_CLENCHING: "Test 2/2: Deschide si strange pumnul rapid",
    Stage.SUMMARY: "Finalizat! Apasa R pentru restart, ESC pentru iesire",
}


class AssessmentSession:
    CALIB_DURATION = 2.5
    SETTLE_TIME = 0.5
    TEST_DURATION = 10.0
    PAUSE_DURATION = 3.0

    MIN_PROMINENCE = 0.15
    MAX_VALLEY = 0.55
    MIN_INTERVAL = 0.10

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.stage = Stage.CALIB_OPEN
        self.elapsed = 0.0
        self.pause_remaining = 0.0
        self.profile = CalibrationProfile()

        self._calib_tap: list[float] = []
        self._calib_clench: list[float] = []

        self.live_tap_ratio = 0.0
        self.live_clench_ratio = 0.0

        self.tapping = TestRecorder(self.MIN_PROMINENCE, self.MAX_VALLEY, self.MIN_INTERVAL)
        self.clenching = TestRecorder(self.MIN_PROMINENCE, self.MAX_VALLEY, self.MIN_INTERVAL)
        self.results: dict[str, TestMetrics] = {}

    @property
    def active_recorder(self) -> TestRecorder | None:
        if self.stage == Stage.TEST_TAPPING:
            return self.tapping
        if self.stage == Stage.TEST_CLENCHING:
            return self.clenching
        return None

    @property
    def live_norm_value(self) -> float:
        if self.stage == Stage.TEST_TAPPING:
            return self.profile.norm_finger_tap(self.live_tap_ratio)
        if self.stage == Stage.TEST_CLENCHING:
            return self.profile.norm_hand_clench(self.live_clench_ratio)
        return 0.0

    def set_live_ratios(self, tap_ratio: float, clench_ratio: float) -> None:
        self.live_tap_ratio = tap_ratio
        self.live_clench_ratio = clench_ratio

    @property
    def is_paused(self) -> bool:
        return self.pause_remaining > 0.0

    @property
    def stage_duration(self) -> float:
        if self.stage in (Stage.CALIB_OPEN, Stage.CALIB_PINCH, Stage.CALIB_FIST):
            return self.CALIB_DURATION
        if self.stage in (Stage.TEST_TAPPING, Stage.TEST_CLENCHING):
            return self.TEST_DURATION
        return 0.0

    @property
    def progress(self) -> float:
        if self.is_paused:
            return self.pause_remaining / self.PAUSE_DURATION
        duration = self.stage_duration
        return min(self.elapsed / duration, 1.0) if duration > 0 else 0.0

    def banner_text(self) -> str:
        prompt = STAGE_PROMPTS[self.stage]
        return f"Urmeaza: {prompt}" if self.is_paused else prompt

    def status_text(self, hand_detected: bool) -> str:
        if self.is_paused:
            seconds_left = math.ceil(self.pause_remaining)
            return f"Pauza - incepe in {seconds_left}s... (SPACE = sari peste)"
        if not hand_detected:
            return "Arata mana la camera..."
        if self.stage == Stage.TEST_TAPPING:
            return f"Taps: {self.tapping.count}"
        if self.stage == Stage.TEST_CLENCHING:
            return f"Clenches: {self.clenching.count}"
        return f"{self.elapsed:.1f}s / {self.stage_duration:.1f}s"

    def tick_pause(self, dt: float) -> None:
        if self.is_paused:
            self.pause_remaining = max(0.0, self.pause_remaining - dt)

    def skip_pause(self) -> None:
        self.pause_remaining = 0.0

    def update(self, dt: float, hand_label: str, tap_ratio: float, clench_ratio: float) -> None:
        if self.stage == Stage.SUMMARY or self.is_paused:
            return

        self.elapsed += dt

        if self.stage == Stage.CALIB_OPEN:
            self._step_calib_open(hand_label, tap_ratio, clench_ratio)
        elif self.stage == Stage.CALIB_PINCH:
            self._step_calib_pinch(tap_ratio)
        elif self.stage == Stage.CALIB_FIST:
            self._step_calib_fist(clench_ratio)
        elif self.stage == Stage.TEST_TAPPING:
            norm_tap = self.profile.norm_finger_tap(tap_ratio)
            self._step_test("tapping", self.tapping, norm_tap, Stage.TEST_CLENCHING)
        elif self.stage == Stage.TEST_CLENCHING:
            norm_clench = self.profile.norm_hand_clench(clench_ratio)
            self._step_test("clenching", self.clenching, norm_clench, Stage.SUMMARY)

    def _step_calib_open(self, hand_label: str, tap_ratio: float, clench_ratio: float) -> None:
        self.profile.hand_label = hand_label
        if self.elapsed >= self.SETTLE_TIME:
            self._calib_tap.append(tap_ratio)
            self._calib_clench.append(clench_ratio)

        if self.elapsed >= self.CALIB_DURATION:
            self.profile.tap_max = self._median_or(self._calib_tap, self.profile.tap_max)
            self.profile.clench_max = self._median_or(self._calib_clench, self.profile.clench_max)
            self._advance_to(Stage.CALIB_PINCH)

    def _step_calib_pinch(self, tap_ratio: float) -> None:
        if self.elapsed >= self.SETTLE_TIME:
            self._calib_tap.append(tap_ratio)

        if self.elapsed >= self.CALIB_DURATION:
            self.profile.tap_min = self._median_or(self._calib_tap, self.profile.tap_min)
            self._advance_to(Stage.CALIB_FIST)

    def _step_calib_fist(self, clench_ratio: float) -> None:
        if self.elapsed >= self.SETTLE_TIME:
            self._calib_clench.append(clench_ratio)

        if self.elapsed >= self.CALIB_DURATION:
            self.profile.clench_min = self._median_or(self._calib_clench, self.profile.clench_min)
            self._advance_to(Stage.TEST_TAPPING)

    def _step_test(
        self,
        name: str,
        recorder: TestRecorder,
        norm_value: float,
        next_stage: Stage,
    ) -> None:
        recorder.record(self.elapsed, norm_value)
        if self.elapsed >= self.TEST_DURATION:
            self.results[name] = recorder.analyze()
            self._advance_to(next_stage, pause=(next_stage != Stage.SUMMARY))

    def _advance_to(self, new_stage: Stage, pause: bool = True) -> None:
        self.stage = new_stage
        self.elapsed = 0.0
        self.pause_remaining = self.PAUSE_DURATION if pause else 0.0
        self._calib_tap.clear()
        self._calib_clench.clear()
        print(f"-> Stage: {new_stage.name}")
        if new_stage == Stage.SUMMARY:
            self._print_summary()

    def _print_summary(self) -> None:
        print("\n=== Rezultate Evaluare ===")
        print(f"Mana: {self.profile.hand_label}")
        for name, metrics in self.results.items():
            print(metrics.summary_line(name))
        print("==========================\n")

    @staticmethod
    def _median_or(values: list[float], fallback: float) -> float:
        return float(np.median(values)) if values else fallback

@dataclass(frozen=True)
class TrackerConfig:
    model_path: str = "hand_landmarker.task"
    camera_index: int = 0
    window_name: str = "Hand Tracking"
    num_hands: int = 1
    min_confidence: float = 0.6

    min_cutoff: float = 1.0
    beta: float = 0.05
    d_cutoff: float = 1.0
    filter_reset_timeout: float = 0.3

    exit_key: int = 27


WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
FINGER_TIPS = (8, 12, 16, 20)

def compute_hand_metrics(raw_coords: np.ndarray, width: int, height: int) -> tuple[float, float]:
    pts = raw_coords[:, :2] * np.array([width, height], dtype=np.float64)
    palm_size = float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]))
    if palm_size < 1e-6:
        return 0.0, 0.0

    tap_dist = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]))
    mean_tip_dist = float(np.mean([np.linalg.norm(pts[i] - pts[WRIST]) for i in FINGER_TIPS]))
    return tap_dist / palm_size, mean_tip_dist / palm_size


@dataclass(frozen=True)
class TestMetrics:
    count: int = 0
    freq_hz: float = 0.0
    mean_amp: float = 0.0
    amp_slope: float = 0.0
    rhythm_cv: float = 0.0
    peak_speed: float = 0.0

    def summary_line(self, name: str) -> str:
        return (
            f"{name.upper()}: {self.count}x | {self.freq_hz:.2f} Hz | "
            f"amp={self.mean_amp:.2f} | slope={self.amp_slope:+.3f}/s | "
            f"cv={self.rhythm_cv:.2f} | speed={self.peak_speed:.2f}/s"
        )


class CycleCounter:
    def __init__(
        self,
        min_prominence: float = 0.15,
        max_valley: float = 0.55,
        min_interval: float = 0.10,
    ) -> None:
        self.min_prominence = min_prominence
        self.max_valley = max_valley
        self.min_interval = min_interval

        self._closing = True
        self._extreme_val: float | None = None
        self._extreme_t = 0.0
        self.last_value = 0.0
        self.count = 0
        self.valley_times: list[float] = []

    @property
    def state_label(self) -> str:
        return "CLOSING" if self._closing else "OPENING"

    @property
    def swing(self) -> float:
        if self._extreme_val is None:
            return 0.0
        return abs(self.last_value - self._extreme_val)

    def update(self, t: float, value: float) -> None:
        self.last_value = value
        if self._extreme_val is None:
            self._extreme_val = value
            self._extreme_t = t
            return

        if self._closing:
            if value < self._extreme_val:
                self._extreme_val = value
                self._extreme_t = t
            elif value - self._extreme_val >= self.min_prominence:
                enough_time = (
                    not self.valley_times
                    or (self._extreme_t - self.valley_times[-1]) >= self.min_interval
                )
                if self._extreme_val <= self.max_valley and enough_time:
                    self.valley_times.append(self._extreme_t)
                    self.count += 1
                self._closing = False
                self._extreme_val = value
                self._extreme_t = t
        else:
            if value > self._extreme_val:
                self._extreme_val = value
                self._extreme_t = t
            elif self._extreme_val - value >= self.min_prominence:
                self._closing = True
                self._extreme_val = value
                self._extreme_t = t


class TestRecorder:
    def __init__(
        self,
        min_prominence: float = 0.15,
        max_valley: float = 0.55,
        min_interval: float = 0.10,
    ) -> None:
        self.counter = CycleCounter(min_prominence, max_valley, min_interval)
        self.samples: list[tuple[float, float]] = []

    @property
    def count(self) -> int:
        return self.counter.count

    def record(self, t: float, value: float) -> None:
        self.samples.append((t, value))
        self.counter.update(t, value)

    def analyze(self) -> TestMetrics:
        return analyze_test(self.samples, self.counter.valley_times)


def _find_cycle_peaks(
    times: np.ndarray,
    values: np.ndarray,
    valley_times: list[float],
) -> tuple[list[float], list[float]]:
    peak_times: list[float] = []
    peak_amps: list[float] = []

    for start, end in zip(valley_times[:-1], valley_times[1:]):
        in_cycle = (times >= start) & (times <= end)
        if np.any(in_cycle):
            peak_idx = int(np.argmax(values[in_cycle]))
            peak_times.append(float(times[in_cycle][peak_idx]))
            peak_amps.append(float(values[in_cycle][peak_idx]))

    return peak_times, peak_amps


def _linear_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or np.ptp(xs) <= 1e-6:
        return 0.0
    return float(np.polyfit(xs, ys, 1)[0])


def _compute_peak_speed(times: np.ndarray, values: np.ndarray) -> float:
    dt = np.diff(times)
    valid = dt > 1e-6
    if not np.any(valid):
        return 0.0
    speeds = np.abs(np.diff(values)[valid] / dt[valid])
    return float(np.percentile(speeds, 95))


def analyze_test(
    samples: list[tuple[float, float]],
    valley_times: list[float],
) -> TestMetrics:
    if len(samples) < 2 or len(valley_times) < 2:
        return TestMetrics(count=len(valley_times))

    times = np.array([t for t, _ in samples], dtype=np.float64)
    values = np.array([v for _, v in samples], dtype=np.float64)

    intervals = np.diff(valley_times)
    mean_interval = max(float(np.mean(intervals)), 1e-6)
    peak_times, peak_amps = _find_cycle_peaks(times, values, valley_times)

    return TestMetrics(
        count=len(valley_times),
        freq_hz=1.0 / mean_interval,
        mean_amp=float(np.mean(peak_amps)) if peak_amps else 0.0,
        amp_slope=_linear_slope(peak_times, peak_amps),
        rhythm_cv=float(np.std(intervals)) / mean_interval,
        peak_speed=_compute_peak_speed(times, values),
    )

@dataclass
class CalibrationProfile:
    hand_label: str = "Unknown"
    tap_min: float = 0.0
    tap_max: float = 1.0
    clench_min: float = 0.0
    clench_max: float = 1.0

    @staticmethod
    def _norm(val: float, low: float, high: float) -> float:
        return float(np.clip((val - low) / max(high - low, 1e-6), 0.0, 1.0))

    def norm_finger_tap(self, ratio: float) -> float:
        return self._norm(ratio, self.tap_min, self.tap_max)

    def norm_hand_clench(self, ratio: float) -> float:
        return self._norm(ratio, self.clench_min, self.clench_max)


@dataclass
class TrackedHand:
    label: str
    landmarks: list[NormalizedLandmark]
    coords: np.ndarray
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
                    raw_coords=raw_coords,
                )
            )

        return tracked_hands

HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_BG = (20, 20, 20)
COLOR_TRACK = (70, 70, 70)
COLOR_FILL = (0, 200, 100)
COLOR_PAUSE = (0, 165, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_STATUS = (0, 255, 255)
COLOR_RESULT = (0, 255, 180)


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


def _draw_banner(frame: np.ndarray, text: str) -> None:
    width = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (width, 70), COLOR_BG, -1)
    cv2.putText(frame, text, (14, 28), HUD_FONT, 0.65, COLOR_WHITE, 2)


def _draw_progress(
    frame: np.ndarray,
    progress: float,
    status: str,
    fill_color: tuple[int, int, int] = COLOR_FILL,
) -> None:
    bar_width = frame.shape[1] - 28
    filled_width = int(bar_width * progress)
    cv2.rectangle(frame, (14, 44), (14 + bar_width, 58), COLOR_TRACK, -1)
    cv2.rectangle(frame, (14, 44), (14 + filled_width, 58), fill_color, -1)
    cv2.putText(frame, status, (14, 94), HUD_FONT, 0.65, COLOR_STATUS, 2)


def _draw_summary(frame: np.ndarray, results: dict[str, TestMetrics]) -> None:
    width = frame.shape[1]
    y = 105
    for name, metrics in results.items():
        cv2.rectangle(frame, (10, y - 22), (width - 10, y + 8), COLOR_BG, -1)
        cv2.putText(frame, metrics.summary_line(name), (16, y), HUD_FONT, 0.50, COLOR_RESULT, 2)
        y += 38


def _draw_tuning_bar(frame: np.ndarray, session: AssessmentSession) -> None:
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, height - 64), (width, height), COLOR_BG, -1)

    recorder = session.active_recorder
    if recorder is not None:
        val = session.live_norm_value
        counter = recorder.counter
        bar_w = width - 28
        bar_y1, bar_y2 = height - 54, height - 40
        cv2.rectangle(frame, (14, bar_y1), (14 + bar_w, bar_y2), COLOR_TRACK, -1)
        cv2.rectangle(frame, (14, bar_y1), (14 + int(bar_w * val), bar_y2), COLOR_FILL, -1)

        valley_x = 14 + int(bar_w * counter.max_valley)
        cv2.line(frame, (valley_x, bar_y1 - 3), (valley_x, bar_y2 + 3), COLOR_PAUSE, 2)

        if session.stage == Stage.TEST_TAPPING:
            cal_min, cal_max = session.profile.tap_min, session.profile.tap_max
        else:
            cal_min, cal_max = session.profile.clench_min, session.profile.clench_max

        info = (
            f"val={val:.2f} | swing={counter.swing:.2f}/{counter.min_prominence:.2f} | "
            f"max_v={counter.max_valley:.2f} | {counter.state_label} | cal=[{cal_min:.2f}..{cal_max:.2f}]"
        )
        cv2.putText(frame, info, (14, height - 14), HUD_FONT, 0.45, COLOR_WHITE, 1)
    else:
        info = (
            f"raw tap={session.live_tap_ratio:.2f} | raw clench={session.live_clench_ratio:.2f} | "
            f"prom={session.MIN_PROMINENCE:.2f} | max_v={session.MAX_VALLEY:.2f}"
        )
        cv2.putText(frame, info, (14, height - 24), HUD_FONT, 0.48, COLOR_WHITE, 1)


def draw_hud(bgr_frame: np.ndarray, session: AssessmentSession, hand_detected: bool) -> None:
    _draw_banner(bgr_frame, session.banner_text())
    if session.stage == Stage.SUMMARY:
        _draw_summary(bgr_frame, session.results)
    else:
        bar_color = COLOR_PAUSE if session.is_paused else COLOR_FILL
        _draw_progress(bgr_frame, session.progress, session.status_text(hand_detected), bar_color)
        _draw_tuning_bar(bgr_frame, session)

def run(config: TrackerConfig) -> None:
    cap, cam_info = open_tuned_camera(config.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {config.camera_index}.")

    session = AssessmentSession()
    prev_t = time.monotonic()

    try:
        with HandTracker(config) as tracker:
            while True:
                ok, bgr_frame = cap.read()
                if not ok:
                    break

                now = time.monotonic()
                dt = min(now - prev_t, 0.2)
                prev_t = now

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                hands = tracker.process(rgb_frame)

                if hands:
                    h, w = rgb_frame.shape[:2]
                    tap_ratio, clench_ratio = compute_hand_metrics(hands[0].raw_coords, w, h)
                    session.set_live_ratios(tap_ratio, clench_ratio)
                else:
                    tap_ratio, clench_ratio = 0.0, 0.0

                if session.is_paused:
                    session.tick_pause(dt)
                elif hands:
                    session.update(dt, hands[0].label, tap_ratio, clench_ratio)

                display_bgr = cv2.cvtColor(draw_hands(rgb_frame, hands), cv2.COLOR_RGB2BGR)
                draw_hud(display_bgr, session, hand_detected=bool(hands))
                cv2.imshow(config.window_name, display_bgr)

                key = cv2.waitKey(1) & 0xFF
                if key == config.exit_key:
                    break
                if key == ord(" ") and session.is_paused:
                    session.skip_pause()
                if key in (ord("r"), ord("R")):
                    session.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    run(TrackerConfig())


if __name__ == "__main__":
    main()