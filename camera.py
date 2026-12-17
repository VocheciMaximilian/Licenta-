from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class ResolutionMode:
    width: int
    height: int
    target_fps: int


@dataclass(frozen=True)
class CaptureStats:
    fps: float
    brightness: float

@dataclass(frozen=True)
class CameraInfo:
    width: int
    height: int
    measured_fps: float
    brightness: float
    manual_exposure: bool

    @property
    def warning(self) -> str | None:
        if self.measured_fps < 25.0:
            return f"FPS scazut ({self.measured_fps:.0f}) - imbunatateste lumina"
        if self.brightness < 60.0:
            return "Imagine prea intunecata - porneste o lumina"
        return None


CANDIDATE_MODES: tuple[ResolutionMode, ...] = (
    ResolutionMode(1280, 720, 60),
    ResolutionMode(640, 480, 60),
    ResolutionMode(1280, 720, 30),
    ResolutionMode(640, 480, 30),
)

MIN_BRIGHTNESS = 85.0
MAX_BRIGHTNESS = 165.0
MIN_FPS_RATIO = 0.85

DSHOW_MANUAL_EXPOSURE = 0.25
DSHOW_AUTO_EXPOSURE = 0.75
EXPOSURE_STEPS = (-10, -9, -8, -7, -6, -5, -4)


def open_tuned_camera(
    camera_index: int = 0,
    tune_exposure: bool = True,
) -> tuple[cv2.VideoCapture, CameraInfo]:
    cap = _open_capture(camera_index)
    mode, stats = _pick_best_mode(cap)

    manual_exposure = False
    if tune_exposure:
        manual_exposure, stats = _tune_exposure(cap, mode.target_fps)

    info = CameraInfo(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        measured_fps=stats.fps,
        brightness=stats.brightness,
        manual_exposure=manual_exposure,
    )
    _print_camera_summary(info)
    return cap, info


def _open_capture(camera_index: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {camera_index}.")
    return cap


def _apply_mode(cap: cv2.VideoCapture, mode: ResolutionMode) -> None:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, mode.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, mode.height)
    cap.set(cv2.CAP_PROP_FPS, mode.target_fps)


def _measure_capture(
    cap: cv2.VideoCapture,
    warmup_frames: int = 4,
    sample_frames: int = 12,
) -> CaptureStats:
    for _ in range(warmup_frames):
        cap.read()

    brightness_total = 0.0
    frames_read = 0
    start_time = time.monotonic()

    for _ in range(sample_frames):
        ok, frame = cap.read()
        if not ok:
            break
        brightness_total += float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        frames_read += 1

    elapsed = max(time.monotonic() - start_time, 1e-6)
    if frames_read == 0:
        return CaptureStats(fps=0.0, brightness=0.0)

    return CaptureStats(
        fps=frames_read / elapsed,
        brightness=brightness_total / frames_read,
    )


def _pick_best_mode(cap: cv2.VideoCapture) -> tuple[ResolutionMode, CaptureStats]:
    best_mode = CANDIDATE_MODES[0]
    best_stats = CaptureStats(fps=0.0, brightness=0.0)

    for mode in CANDIDATE_MODES:
        _apply_mode(cap, mode)
        stats = _measure_capture(cap)

        if stats.fps > best_stats.fps:
            best_mode = mode
            best_stats = stats

        if stats.fps >= MIN_FPS_RATIO * mode.target_fps:
            return mode, stats

    _apply_mode(cap, best_mode)
    return best_mode, best_stats


def _tune_exposure(cap: cv2.VideoCapture, target_fps: int) -> tuple[bool, CaptureStats]:
    if sys.platform != "win32":
        return False, _measure_capture(cap, warmup_frames=2, sample_frames=8)

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, DSHOW_MANUAL_EXPOSURE)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    for exposure in EXPOSURE_STEPS:
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        stats = _measure_capture(cap, warmup_frames=3, sample_frames=8)

        fps_dropped = stats.fps < MIN_FPS_RATIO * target_fps
        too_bright = stats.brightness > MAX_BRIGHTNESS
        if fps_dropped or too_bright:
            break

        if MIN_BRIGHTNESS <= stats.brightness <= MAX_BRIGHTNESS:
            return True, stats

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, DSHOW_AUTO_EXPOSURE)
    return False, _measure_capture(cap, warmup_frames=4, sample_frames=10)


def _print_camera_summary(info: CameraInfo) -> None:
    exposure_mode = "manual" if info.manual_exposure else "auto"
    print(
        f"Camera ready: {info.width}x{info.height} @ {info.measured_fps:.1f} FPS | "
        f"brightness={info.brightness:.0f} | exposure={exposure_mode}"
    )
    if info.warning:
        print(f"[WARNING] {info.warning}")
