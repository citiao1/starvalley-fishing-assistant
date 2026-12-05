from __future__ import annotations

import json
from datetime import datetime
import logging
import ctypes
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, SimpleQueue
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QImage

from .config import AppPaths, AppSettings
from .display_color import DisplayColor, query_display_color
from .advanced_reel import AdvancedReelRuntime
from .feed_detector import FeedZeroDetector
from .feed_region import pixel_region
from .feed_state import FeedStateMachine
from .input_control import TargetWindowInfo, WindowsInputController
from .onnx_detector import OnnxBiteDetector
from .patrol import PatrolRuntime


@dataclass
class DetectionResult:
    boxes: list[tuple[int, int, int, int, float]]
    bite_confidence: float
    feed_label: str
    zero_score: float
    nonzero_score: float
    inference_ms: float
    captured_at: float
    timing: dict[str, float]


GAME_ACTIVE = "GAME_ACTIVE"
GAME_INACTIVE = "GAME_INACTIVE"
GAME_MINIMIZED = "GAME_MINIMIZED"
WINDOW_INVALID = "WINDOW_INVALID"


def _needs_frame_processing(settings: AppSettings) -> bool:
    """Return whether the current settings require capture or inference."""
    return bool(
        settings.bite_detection_enabled
        or settings.auto_feed_enabled
        or settings.auto_patrol_enabled
        or settings.preview_enabled
        or (settings.auto_reel_enabled and settings.advanced_reel_enabled)
    )


def _capture_rate(settings: AppSettings) -> float:
    # Advanced line transitions need fresh frames; patrol needs >=15 FPS for smooth steering.
    if settings.auto_reel_enabled and settings.advanced_reel_enabled:
        return max(settings.capture_fps, 30.0)
    if settings.auto_patrol_enabled:
        return max(settings.capture_fps, 15.0)
    return settings.capture_fps


def _capture_options(settings: AppSettings) -> dict:
    # Desktop duplication includes covering windows. A live preview must stay
    # bound to the game's HWND, including when this assistant owns focus.
    return {
        "capture_source": "game_window" if settings.preview_enabled else settings.capture_source,
        "capture_backend": "wgc" if settings.preview_enabled else settings.capture_backend,
        "capture_fps": _capture_rate(settings),
        "capture_buffer": settings.capture_buffer,
        "capture_device_index": settings.capture_device_index,
        "capture_color_mode": settings.capture_color_mode,
        "hdr_brightness": settings.hdr_brightness,
    }


def _pause_for_activity(settings: AppSettings, state: str) -> bool:
    if state in {WINDOW_INVALID, GAME_MINIMIZED}:
        return True
    return state == GAME_INACTIVE and settings.pause_when_inactive and not settings.preview_enabled


class BiteDetector:
    def __init__(
        self,
        model_path: Path,
        confidence: float,
        image_size: int,
        use_cuda: bool,
    ) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.image_size = image_size
        self.use_cuda = use_cuda
        self.model: Any = None
        self.device = "cpu"
        self.last_timing: dict[str, float] = {}

    def load(self) -> str:
        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))
        self._refresh_device()
        return f"模型已加载: {self.model_path.name} / device={self.device}"

    def _refresh_device(self) -> None:
        try:
            import torch

            self.device = "0" if self.use_cuda and torch.cuda.is_available() else "cpu"
        except Exception:
            self.device = "cpu"

    def configure(self, confidence: float, use_cuda: bool, image_size: int) -> bool:
        previous = (self.device, self.image_size)
        self.confidence = confidence
        self.use_cuda = use_cuda
        self.image_size = int(image_size)
        self._refresh_device()
        return (self.device, self.image_size) != previous

    def detect(self, frame: np.ndarray) -> tuple[list[tuple[int, int, int, int, float]], float]:
        if self.model is None:
            return [], 0.0
        started = time.perf_counter()
        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            device=self.device,
            half=self.device != "cpu",
            max_det=5,
            verbose=False,
        )
        self.last_timing = {
            "session_ms": (time.perf_counter() - started) * 1000,
            "total_ms": (time.perf_counter() - started) * 1000,
        }
        detections: list[tuple[int, int, int, int, float]] = []
        best_confidence = 0.0
        if not results:
            return detections, best_confidence
        result = results[0]
        if result.boxes is None:
            return detections, best_confidence
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            # Class 0 is the bite icon in the project dataset. Keep the
            # numeric id authoritative so a harmless names-map variation
            # cannot silently disable auto-reel detection.
            if class_id != 0:
                continue
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            detections.append((x1, y1, x2, y2, confidence))
            best_confidence = max(best_confidence, confidence)
        return detections, best_confidence

    @staticmethod
    def resize_for_inference(
        frame: np.ndarray,
        max_width: int = 960,
    ) -> tuple[np.ndarray, float, float]:
        height, width = frame.shape[:2]
        if width <= max_width:
            return frame, 1.0, 1.0
        target_width = max_width
        target_height = max(1, round(height * target_width / width))
        resized = cv2.resize(
            frame,
            (target_width, target_height),
            interpolation=cv2.INTER_LINEAR,
        )
        return resized, width / target_width, height / target_height


class ScreenCapture:
    def __init__(
        self,
        monitor_index: int,
        input_controller: WindowsInputController,
        capture_source: str = "game_window",
        capture_fps: float = 30.0,
        capture_buffer: int = 2,
        capture_device_index: int = 0,
        capture_backend: str = "auto",
        capture_color_mode: str = "auto",
        hdr_brightness: int = 100,
    ) -> None:
        self.monitor_index = monitor_index
        self.input_controller = input_controller
        self.capture_source = (
            capture_source if capture_source in {"game_window", "monitor"} else "game_window"
        )
        self.capture_fps = max(5, min(60, round(capture_fps)))
        self.capture_buffer = max(1, min(8, int(capture_buffer)))
        self.capture_device_index = max(0, int(capture_device_index))
        self.capture_backend = capture_backend
        self.capture_color_mode = capture_color_mode
        self.hdr_brightness = hdr_brightness
        self._color_info = DisplayColor()
        self._hdr_active = False
        self._next_color_probe_at = 0.
        self._last_color_hwnd = None
        self._color_generation = 0
        self._preferred_monitor_index = monitor_index
        self.actual_backend = ""
        self.actual_device = None
        self.actual_output = None
        self.captured_at = 0.0
        self._wgc = None
        self._mss = None
        self._dxcam = None
        self._monitors: list[dict[str, int]] = []
        self.monitor: dict[str, int] | None = None
        self._mss_region: dict[str, int] | None = None
        self._screen_region: tuple[int, int, int, int] | None = None
        self._region_key: tuple[object, ...] | None = None
        self._region_kind = "monitor"
        self._window_hwnd = 0
        self._primary_monitor_index = 1
        self._started = False
        self.backend_name = "未打开"
        self.backend_error = ""

    def prepare(self) -> None:
        import mss

        if self._mss is not None:
            return
        self._mss = mss.MSS()
        self._monitors = list(self._mss.monitors)
        self._primary_monitor_index = next(
            (
                index
                for index, monitor in enumerate(self._monitors)
                if index > 0 and monitor.get("is_primary")
            ),
            1,
        )
        if self.monitor_index <= 0:
            self.monitor_index = self._primary_monitor_index
        elif len(self._monitors) <= self.monitor_index:
            self.monitor_index = self._primary_monitor_index
        if self.capture_source == "monitor":
            self._apply_monitor_region(self.monitor_index, restart=False)
        else:
            self.backend_name = "等待游戏窗口"
        self._preferred_monitor_index = self.monitor_index

    def resolve_target_region(self, info: TargetWindowInfo) -> bool:
        self._refresh_color(info.hwnd)
        if self.capture_source != "game_window" and not getattr(self, "_hdr_active", False):
            if self._region_kind == "game_window":
                return self._apply_monitor_region(self._preferred_monitor_index, restart=self._started)
            return self._screen_region is not None
        rect = info.client_rect
        if (
            not info.valid
            or info.is_minimized
            or rect is None
            or rect[2] - rect[0] < 16
            or rect[3] - rect[1] < 16
        ):
            self._clear_target_region()
            return False
        selected = self._monitor_for_rect(rect)
        if selected is None:
            self._clear_target_region()
            return False
        monitor_index, _ = selected
        self._set_region(
            "game_window",
            rect,
            monitor_index,
            info.hwnd,
            restart=self._started,
        )
        return True

    def start(self) -> bool:
        if self._mss is None:
            self.prepare()
        if self._screen_region is None or self.monitor is None:
            self.backend_name = "等待游戏窗口"
            return False
        if self._started:
            return True
        self._start_backend()
        self._started = True
        return True

    def suspend_delivery(self, paused: bool) -> None:
        if self._wgc is not None:
            self._wgc.set_paused(paused)

    def pause(self) -> None:
        if not self._started:
            return
        self._stop_dxcam()
        self._started = False
        self.backend_name = f"已暂停 ({self._region_kind})"

    def open(self) -> None:
        """Compatibility wrapper for callers that still use the old lifecycle."""
        self.prepare()
        if self.capture_source == "game_window":
            self.resolve_target_region(
                self.input_controller.refresh_target(force=True),
            )
        self.start()

    def _dxgi_output(self):
        import dxcam

        factory = getattr(dxcam, "__factory")
        monitor = self.monitor
        expected = (monitor["left"], monitor["top"], monitor["width"], monitor["height"])
        device_ids = sorted(range(len(factory.outputs)), key=lambda i: i != self.capture_device_index)
        for device in device_ids:
            for index, output in enumerate(factory.outputs[device]):
                output.update_desc()
                bounds = output.desc.DesktopCoordinates
                if output.attached_to_desktop and (bounds.left, bounds.top, *output.resolution) == expected:
                    return device, index
        raise ValueError(f"DXGI 没有与显示器 {expected} 匹配的输出")

    def _apply_monitor_region(self, monitor_index: int, restart: bool) -> bool:
        if not self._monitors or not (0 < monitor_index < len(self._monitors)):
            return False
        monitor = self._monitors[monitor_index]
        left = int(monitor["left"])
        top = int(monitor["top"])
        right = left + int(monitor["width"])
        bottom = top + int(monitor["height"])
        self.monitor_index = monitor_index
        self.monitor = monitor
        self._set_region(
            "monitor",
            (left, top, right, bottom),
            monitor_index,
            0,
            restart=restart,
        )
        return True

    def _set_region(
        self,
        kind: str,
        screen_region: tuple[int, int, int, int],
        monitor_index: int,
        hwnd: int,
        restart: bool,
    ) -> bool:
        left, top, right, bottom = screen_region
        if right - left < 16 or bottom - top < 16:
            return False
        key = (kind, hwnd, monitor_index, left, top, right, bottom, getattr(self, "_color_generation", 0))
        changed = key != self._region_key
        self._region_key = key
        self._region_kind = kind
        self._window_hwnd = hwnd
        self.monitor_index = monitor_index
        self.monitor = self._monitors[monitor_index]
        self._screen_region = screen_region
        self._mss_region = {
            "left": left,
            "top": top,
            "width": right - left,
            "height": bottom - top,
        }
        if changed and restart and self._started:
            self.pause()
        return changed

    def _clear_target_region(self) -> None:
        if self.capture_source != "game_window" and not getattr(self, "_hdr_active", False):
            return
        self._stop_dxcam()
        self._started = False
        self._region_key = None
        self._region_kind = "game_window"
        self._window_hwnd = 0
        self._screen_region = None
        self._mss_region = None
        self.backend_name = "等待游戏窗口"

    def _refresh_color(self, hwnd):
        # Legacy lightweight capture fixtures have no color pipeline configured.
        if not hasattr(self, "capture_color_mode"):
            return
        now = time.monotonic()
        if now < self._next_color_probe_at and hwnd == self._last_color_hwnd:
            return
        self._next_color_probe_at, self._last_color_hwnd = now + 1., hwnd
        info = query_display_color(hwnd)
        active = self.capture_color_mode == "hdr" or (self.capture_color_mode == "auto" and info.hdr_enabled)
        signature = (active, info.white_nits if active else None)
        previous = (self._hdr_active, self._color_info.white_nits if self._hdr_active else None)
        self._color_info, self._hdr_active = info, active
        if signature != previous:
            self._color_generation += 1
            self.pause()

    def _start_backend(self) -> None:
        from .window_capture import WindowCapture

        self.backend_error = ""
        self.actual_device = self.actual_output = None
        requested = "wgc" if self._hdr_active else self.capture_backend
        if requested == "auto":
            choices = ["wgc", "dxcam", "mss"] if self._window_hwnd else ["dxcam", "mss"]
        else:
            choices = [requested]
        errors = []
        for backend in choices:
            try:
                if backend == "wgc":
                    if not self._window_hwnd:
                        raise ValueError("WGC 需要游戏窗口客户区")
                    self._wgc = WindowCapture(self._window_hwnd, self._screen_region, self.capture_fps,
                        color_mode="hdr" if self._hdr_active else "sdr",
                        hdr_brightness=self.hdr_brightness, display_color=self._color_info)
                elif backend == "dxcam":
                    self._start_dxcam()
                self.actual_backend = backend
                self.backend_name = f"{backend} ({self._region_kind})"
                self.backend_error = " / ".join(errors)
                return
            except Exception as exc:
                self._stop_dxcam()
                errors.append(f"{backend}: {exc}")
        raise RuntimeError(" / ".join(errors))

    def _start_dxcam(self) -> None:
        import dxcam

        left, top, right, bottom = self._screen_region
        x, y = self.monitor["left"], self.monitor["top"]
        self.actual_device, self.actual_output = self._dxgi_output()
        self._dxcam = dxcam.create(
            device_idx=self.actual_device, output_idx=self.actual_output,
            region=(left - x, top - y, right - x, bottom - y),
            output_color="BGR", processor_backend="cv2", max_buffer_len=self.capture_buffer,
        )

    def _monitor_for_rect(
        self,
        rect: tuple[int, int, int, int],
    ) -> tuple[int, dict[str, int]] | None:
        if not self._monitors:
            return None
        center_x = (rect[0] + rect[2]) / 2
        center_y = (rect[1] + rect[3]) / 2
        candidates = list(enumerate(self._monitors[1:], start=1))
        def intersection_area(item: tuple[int, dict[str, int]]) -> int:
            _, monitor = item
            left = max(rect[0], int(monitor["left"]))
            top = max(rect[1], int(monitor["top"]))
            right = min(rect[2], int(monitor["left"]) + int(monitor["width"]))
            bottom = min(rect[3], int(monitor["top"]) + int(monitor["height"]))
            return max(0, right - left) * max(0, bottom - top)

        overlapping = [
            item for item in candidates if intersection_area(item) > 0
        ]
        if overlapping:
            return max(overlapping, key=intersection_area)

        def distance(item: tuple[int, dict[str, int]]) -> float:
            _, monitor = item
            mx = int(monitor["left"]) + int(monitor["width"]) / 2
            my = int(monitor["top"]) + int(monitor["height"]) / 2
            return (mx - center_x) ** 2 + (my - center_y) ** 2

        return min(candidates, key=distance) if candidates else None

    def update_window(self, info: TargetWindowInfo) -> bool:
        return self.resolve_target_region(info)

    def grab(self) -> np.ndarray | None:
        if not self._started or self._screen_region is None:
            raise RuntimeError("采集尚未开始")
        self.captured_at = time.monotonic()
        try:
            if self._wgc is not None:
                packet = self._wgc.take()
                if packet is None:
                    return None
                frame, self.captured_at = packet
                return frame
            if self._dxcam is not None:
                return self._dxcam.grab(copy=False)
        except Exception as exc:
            if self.capture_backend != "auto" or self._hdr_active:
                raise
            self._stop_dxcam()
            self.actual_backend = "mss"
            self.actual_device = self.actual_output = None
            self.backend_name = f"mss ({self._region_kind})"
            self.backend_error = f"采集失败，切换 MSS: {exc}"
        return np.asarray(self._mss.grab(self._mss_region), dtype=np.uint8)[:, :, :3]

    @property
    def color_description(self) -> str:
        if self._wgc is not None:
            return self._wgc.color_description
        return "SDR BGRA8"

    @property
    def size(self) -> tuple[int, int]:
        if self._screen_region is None:
            return 0, 0
        left, top, right, bottom = self._screen_region
        return right - left, bottom - top

    @property
    def region_name(self) -> str:
        return self._region_kind

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def capture_device(self) -> str:
        return f"{self.actual_backend or self.capture_backend} device={self.actual_device} output={self.actual_output}"

    def close(self) -> None:
        self._stop_dxcam()
        self._started = False
        self._screen_region = None
        self._mss_region = None
        self._region_key = None
        if self._dxcam is not None:
            self._dxcam = None
        if self._mss is not None:
            self._mss.close()
            self._mss = None

    def _stop_dxcam(self) -> None:
        if getattr(self, "_wgc", None) is not None:
            self._wgc.close()
            self._wgc = None
        if getattr(self, "_dxcam", None) is None:
            return
        try:
            self._dxcam.stop()
        except Exception:
            pass
        try:
            self._dxcam.release()
        except Exception:
            pass
        self._dxcam = None


class SessionLogger:
    def __init__(self, log_path: Path) -> None:
        self.logger = logging.getLogger("fishing_assistant")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        self.logger.addHandler(handler)

    def write(self, level: str, message: str) -> None:
        getattr(self.logger, level, self.logger.info)(message)


class DetectionWorker(QObject):
    frame_ready = Signal(QImage)
    metrics_ready = Signal(object)
    status_ready = Signal(str)
    log_ready = Signal(str, str)
    input_test_result = Signal(bool, str)
    finished = Signal()

    def __init__(self, paths: AppPaths, settings: AppSettings) -> None:
        super().__init__()
        self.paths = paths
        self.settings = replace(settings)
        self._running = False
        self._stop_event = threading.Event()
        self._capture: ScreenCapture | None = None
        self._bite: BiteDetector | None = None
        self._feed: FeedZeroDetector | None = None
        self._input = WindowsInputController()
        self._advanced = AdvancedReelRuntime(self._input, paths.resources / "templates")
        self._logger = SessionLogger(paths.log_file)
        self._bite_streak = 0
        self._patrol = PatrolRuntime(self._input)
        self._feed_state = FeedStateMachine(
            settings.feed_confirm_frames,
            settings.feed_min_interval_seconds,
            settings.feed_retry_interval_seconds,
            settings.feed_input_failure_limit,
        )
        self._next_reel_at = 0.0
        self._last_status = "等待启动"
        self._last_action = "暂无动作"
        self._last_log_at: dict[str, float] = {}
        self._settings_lock = threading.Lock()
        self.input_tests = SimpleQueue()
        self.preview_size = (960, 540)
        self._pending_settings: AppSettings | None = None
        self._emergency_requested = threading.Event()
        self._executor: ThreadPoolExecutor | None = None
        self._submitted_region = None
        self._inference_future: Future | None = None
        self._latest_boxes: list[tuple[int, int, int, int, float]] = []
        self._latest_feed_label = "not_found"
        self._latest_bite_confidence = 0.0
        self._latest_zero_score = 0.0
        self._latest_nonzero_score = 0.0
        self._bite_absent_streak = 0
        self._bite_event_handled = False
        self._capture_frames = 0
        self._inference_frames = 0
        self._inference_skipped = 0
        self._preview_started_at = 0.0
        self._last_metrics_at = 0.0
        self._last_inference_ms = 0.0
        self._last_capture_ms = 0.0
        self._last_resize_ms = 0.0
        self._last_feed_ms = 0.0
        self._last_preview_ms = 0.0
        self._last_qimage_ms = 0.0
        self._last_result_age_ms = 0.0
        self._stale_action_skips = 0
        self._capture_times: deque[float] = deque()
        self._inference_times: deque[float] = deque()
        self._preview_times: deque[float] = deque()
        self._timing_samples: dict[str, deque[float]] = {
            "result_age_ms": deque(maxlen=256),
            "capture_ms": deque(maxlen=256),
            "resize_ms": deque(maxlen=256),
            "feed_ms": deque(maxlen=256),
            "inference_ms": deque(maxlen=256),
            "letterbox_ms": deque(maxlen=256),
            "tensor_ms": deque(maxlen=256),
            "session_ms": deque(maxlen=256),
            "postprocess_ms": deque(maxlen=256),
            "preview_ms": deque(maxlen=256),
            "qimage_ms": deque(maxlen=256),
        }
        self._next_preview_at = 0.0
        self._activity_state = WINDOW_INVALID
        self._last_window_description = ""
        self._inference_priority_set = False

    @Slot(object)
    def apply_settings(self, settings: AppSettings) -> None:
        # The slot only records the latest request. The run loop applies it
        # after an in-flight inference future has completed.
        with self._settings_lock:
            self._pending_settings = replace(settings)
        self._advanced.suspend()
        self._patrol.suspend("等待游戏画面")
        self._patrol.suspend("设置更新")

    def _apply_pending_settings_if_idle(self) -> None:
        if self._inference_future is not None:
            return
        with self._settings_lock:
            settings = self._pending_settings
            self._pending_settings = None
        if settings is None:
            return
        if self._input.emergency_stopped:
            settings = replace(
                settings,
                master_enabled=False,
                auto_reel_enabled=False,
                auto_feed_enabled=False,
            )
        previous = self.settings
        self.settings = settings
        self._input.set_probe_interval(settings.window_probe_interval_seconds)
        if previous.opencv_threads != settings.opencv_threads:
            cv2.setNumThreads(max(1, int(settings.opencv_threads)))
        capture_changed = any(
            getattr(previous, name) != getattr(settings, name)
            for name in (
                "monitor_index",
                "capture_source",
                "capture_backend",
                "capture_fps",
                "capture_buffer",
                "capture_device_index",
                "auto_reel_enabled",
                "advanced_reel_enabled",
                "auto_patrol_enabled",
                "preview_enabled",
                "capture_color_mode",
                "hdr_brightness",
            )
        )
        if capture_changed and self._capture is not None:
            self._capture.close()
            self._capture = ScreenCapture(
                settings.monitor_index,
                self._input,
                **_capture_options(settings),
            )
            self._capture.prepare()
            self._log(
                "info",
                f"屏幕采集配置已更新: {self._capture.backend_name} / "
                f"source={self._capture.capture_source} / "
                f"target_fps={settings.capture_fps} / "
                f"buffer={settings.capture_buffer}",
                force=True,
            )
        self._feed_state.reconfigure(
            settings.feed_confirm_frames,
            settings.feed_min_interval_seconds,
            settings.feed_retry_interval_seconds,
            settings.feed_input_failure_limit,
        )
        if previous.feed_regions != settings.feed_regions:
            self._latest_feed_label = "not_found"
            self._feed_state.reset()
        elif not settings.auto_feed_enabled or not settings.master_enabled:
            self._feed_state.reset()
        inference_settings_changed = any(
            getattr(previous, name) != getattr(settings, name)
            for name in (
                "confidence",
                "use_cuda",
                "yolo_imgsz",
                "onnx_provider",
                "onnx_device_id",
            )
        )
        if self._bite is not None and inference_settings_changed:
            if isinstance(self._bite, OnnxBiteDetector):
                changed = self._bite.configure(
                    settings.confidence,
                    settings.use_cuda,
                    settings.yolo_imgsz,
                    settings.onnx_provider,
                    settings.onnx_device_id,
                )
            else:
                changed = self._bite.configure(
                    settings.confidence,
                    settings.use_cuda,
                    settings.yolo_imgsz,
                )
            if changed or previous.onnx_provider != settings.onnx_provider:
                self._log(
                    "info",
                    f"推理设备已切换为 {self._bite.device}",
                    force=True,
                )
            if isinstance(self._bite, OnnxBiteDetector) and self._bite.last_error:
                self._log(
                    "error",
                    f"推理 session 更新失败，继续使用旧 session：{self._bite.last_error}",
                    force=True,
                )

    @Slot()
    def _apply_emergency_stop(self) -> None:
        if not self._emergency_requested.is_set():
            return
        self._emergency_requested.clear()
        self._input.trigger_emergency_stop()
        self.settings = replace(
            self.settings,
            master_enabled=False,
            auto_reel_enabled=False,
            auto_feed_enabled=False,
            auto_patrol_enabled=False,
        )
        self._patrol.suspend("紧急停止")
        self._bite_streak = 0
        self._feed_state.reset()
        self._set_status("紧急停止：输入已锁定")
        self._log("warning", "用户触发紧急停止，所有自动输入已锁定", force=True)

    def service_controls(self) -> None:
        self._apply_emergency_stop()
        if self._pending_settings is not None and self._inference_future is not None and self._inference_future.done():
            self._inference_future = None
        self._apply_pending_settings_if_idle()
        if self._inference_future is not None:
            return
        try:
            action = self.input_tests.get_nowait()
        except Empty:
            return
        self.test_input(action)

    def _sync_advanced(self):
        self._advanced.configure(
            enabled=self.settings.advanced_reel_enabled and self.settings.auto_reel_enabled,
            allowed=(self.settings.master_enabled and not self.settings.preview_only
                     and self._activity_state == GAME_ACTIVE
                     and self._pending_settings is None and not self._stop_event.is_set()),
            interval_ms=self.settings.advanced_reel_click_interval_ms,
            target=self.settings.advanced_reel_target,
            color_policy=self.settings.advanced_reel_color_policy,
            method=self.settings.input_method,
        )
        self._drain_advanced_events()

    def _sync_patrol(self):
        self._patrol.configure(
            enabled=self.settings.auto_patrol_enabled,
            allowed=(self.settings.master_enabled and not self.settings.preview_only
                     and self._activity_state == GAME_ACTIVE
                     and self._pending_settings is None and not self._stop_event.is_set()),
            water_side=self.settings.patrol_water_side,
            sprint_enabled=self.settings.patrol_sprint_enabled,
            turn_sensitivity=self.settings.patrol_turn_sensitivity,
            stuck_timeout_seconds=self.settings.patrol_stuck_timeout_seconds,
            method=self.settings.input_method,
        )

    def _drain_advanced_events(self):
        events=self._advanced.drain_events()
        if isinstance(events,list):
            for level,message in events:self._log(level,message,force=True)

    def _wait_for_preview_capture(self, exc: Exception) -> None:
        # Never replace a failed HWND capture with a desktop screenshot: it
        # could contain the assistant or another app covering the game.
        self._advanced.suspend()
        self._patrol.suspend("等待游戏画面")
        self._patrol.suspend("设置更新")
        self._submitted_region = None
        self._capture.pause()
        self._set_status("实时监测等待游戏窗口画面（输入已暂停）")
        self._log("warning", f"窗口 WGC 采集暂不可用，稍后重试：{exc}")
        self._emit_metrics(None)
        self._stop_event.wait(.5)

    @Slot(str)
    def test_input(self, action: str) -> None:
        if self.settings.preview_only:
            self._input.last_result = "预览模式已禁止输入测试"
            self.input_test_result.emit(False, self._input.last_result)
            return
        if action == "z":
            ok = self._input.press_z(self.settings.input_method)
        elif action == "left_click":
            ok = self._input.left_click(self.settings.input_method)
        else:
            self._input.last_result = f"未知输入测试动作: {action}"
            ok = False
        self.input_test_result.emit(ok, self._input.last_result)

    def run(self) -> None:
        self._running = True
        self._preview_started_at = 0.0
        self._capture_frames = 0
        self._inference_frames = 0
        self._bite_streak = 0
        self._feed_state.reset()
        self._bite_event_handled = False
        self._inference_skipped = 0
        self._capture_times.clear()
        self._inference_times.clear()
        self._preview_times.clear()
        for samples in self._timing_samples.values():
            samples.clear()
        cv2.setNumThreads(max(1, int(self.settings.opencv_threads)))
        self._input.set_probe_interval(self.settings.window_probe_interval_seconds)
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="fishing-inference",
        )
        try:
            self._advanced.start()
            self._preview_started_at = time.perf_counter()
            self._last_metrics_at = 0.0
            self._next_preview_at = 0.0
            self._capture_frames = 0
            self._inference_frames = 0
            self._set_status("检测和预览均已关闭")
            while (
                not self._stop_event.is_set()
                and not _needs_frame_processing(self.settings)
            ):
                self.service_controls()
                self._emit_metrics(None)
                time.sleep(0.10)
            if self._stop_event.is_set():
                return

            startup_started = time.perf_counter()
            self._capture = ScreenCapture(
                self.settings.monitor_index,
                self._input,
                **_capture_options(self.settings),
            )
            self._capture.prepare()
            target_started = time.perf_counter()
            target_info = self._input.refresh_target(force=True)
            target_resolve_ms = (time.perf_counter() - target_started) * 1000
            target_ready = self._capture.resolve_target_region(target_info)
            self._log(
                "info",
                f"采集区域已准备: source={self._capture.capture_source} / "
                f"ready={target_ready} / size={self._capture.size} / "
                f"target_resolve_ms={target_resolve_ms:.1f}",
                force=True,
            )
            self._log(
                "info",
                f"屏幕采集后端: {self._capture.backend_name} / "
                f"source={self._capture.capture_source} / "
                f"target_fps={self.settings.capture_fps} / "
                f"buffer={self.settings.capture_buffer} / "
                f"device={self._capture.capture_device}",
                force=True,
            )

            model_started = time.perf_counter()
            if self.settings.inference_backend == "onnx":
                if not self.paths.selected_model(self.settings).exists():
                    raise FileNotFoundError(
                        f"找不到 ONNX 权重: {self.paths.selected_model(self.settings)}"
                    )
                torch_dll_dir = (
                    Path(sys.prefix)
                    / "Lib"
                    / "site-packages"
                    / "torch"
                    / "lib"
                )
                dll_search_paths = (
                    (torch_dll_dir,) if torch_dll_dir.exists() else ()
                )
                self._bite = OnnxBiteDetector(
                    self.paths.selected_model(self.settings),
                    self.settings.confidence,
                    self.settings.yolo_imgsz,
                    self.settings.use_cuda,
                    dll_search_paths=dll_search_paths,
                    execution_provider=self.settings.onnx_provider,
                    device_id=self.settings.onnx_device_id,
                )
                if all(self._capture.size):
                    self._bite.frame_size = self._capture.size
            else:
                if not self.paths.model_path.exists():
                    raise FileNotFoundError(
                        f"找不到 YOLO 权重: {self.paths.model_path}"
                    )
                self._bite = BiteDetector(
                    self.paths.model_path,
                    self.settings.confidence,
                    self.settings.yolo_imgsz,
                    self.settings.use_cuda,
                )
            self._log("info", self._bite.load(), force=True)
            onnx_load_ms = (time.perf_counter() - model_started) * 1000
            self._landmark_detector = None
            landmark_model_path = self.paths.patrol_landmark_model_path
            if self.settings.inference_backend == "onnx" and landmark_model_path.exists():
                try:
                    self._landmark_detector = OnnxBiteDetector(
                        landmark_model_path,
                        confidence=0.40,
                        image_size=512,
                        use_cuda=self.settings.use_cuda,
                        dll_search_paths=dll_search_paths,
                        execution_provider=self.settings.onnx_provider,
                        device_id=self.settings.onnx_device_id,
                    )
                    if all(self._capture.size):
                        self._landmark_detector.frame_size = self._capture.size
                    self._log("info", f"巡航地标模型: {self._landmark_detector.load()}", force=True)
                    self._patrol.set_landmark_detector(self._landmark_detector)
                except Exception as exc:
                    self._landmark_detector = None
                    self._patrol.set_landmark_detector(None)
                    self._log("warning", f"巡航地标模型加载失败，将仅使用海岸线视觉: {exc}", force=True)
            warmup_started = time.perf_counter()
            warmup = getattr(self._bite, "warmup", None)
            warmup_ms = float(warmup()) if callable(warmup) else 0.0
            if warmup_ms <= 0.0:
                warmup_ms = (time.perf_counter() - warmup_started) * 1000
            self._log(
                "info",
                f"推理初始化完成: load_ms={onnx_load_ms:.1f} / "
                f"warmup_ms={warmup_ms:.1f}",
                force=True,
            )
            if isinstance(self._bite, OnnxBiteDetector) and self._bite.last_error:
                self._log(
                    "warning",
                    f"ONNX 设备回退：{self._bite.last_error}，实际使用 {self._bite.device}",
                    force=True,
                )

            if not self.paths.zero_template_path.exists():
                raise FileNotFoundError(f"找不到红 0 模板: {self.paths.zero_template_path}")
            if not self.paths.nonzero_template_path.exists():
                raise FileNotFoundError(f"找不到红 2 模板: {self.paths.nonzero_template_path}")
            self._feed = FeedZeroDetector.from_images(
                self.paths.zero_template_path,
                self.paths.nonzero_template_path,
            )
            self._log("info", "OpenCV 红色数字检测器已加载", force=True)
            self._log(
                "info",
                f"屏幕采集准备完成: ready={target_ready} / "
                f"total_startup_ms={(time.perf_counter() - startup_started) * 1000:.1f}",
                force=True,
            )
            # Start the active FPS window after model/template initialization
            # so the startup delay does not depress the displayed rate.
            self._preview_started_at = time.perf_counter()
            self._last_metrics_at = 0.0
            self._next_preview_at = 0.0
            self._capture_frames = 0
            self._inference_frames = 0
            self._set_status("预览运行中")

            inactive_since = None
            next_inference_at = 0.0
            while not self._stop_event.is_set():
                loop_now = time.monotonic()
                self.service_controls()
                self._sync_advanced()
                self._sync_patrol()
                if not _needs_frame_processing(self.settings):
                    if self._capture.is_started:
                        self._capture.pause()
                    self._emit_metrics(None)
                    self._set_status("检测和预览均已关闭")
                    time.sleep(0.10)
                    continue
                target_info = self._input.refresh_target()
                self._update_activity_state(target_info)
                self._sync_advanced()
                self._sync_patrol()
                if target_info.description != self._last_window_description:
                    self._last_window_description = target_info.description
                    if target_info.valid:
                        self._log(
                            "info",
                            f"已绑定目标窗口：{target_info.description}",
                            force=True,
                        )
                self._capture.update_window(target_info)
                if _pause_for_activity(self.settings, self._activity_state):
                    if self._activity_state == GAME_INACTIVE:
                        self._set_status("游戏失焦且预览已关闭：采集已暂停")
                    self._capture.suspend_delivery(True)
                    self._submitted_region = None
                    if inactive_since is None:
                        inactive_since = loop_now
                    if self._activity_state != GAME_INACTIVE or loop_now - inactive_since >= 1.5:
                        self._capture.pause()
                    self._emit_metrics(None)
                    time.sleep(
                        0.20
                        if self._activity_state == WINDOW_INVALID
                        else 0.05
                    )
                    continue
                if inactive_since is not None:
                    self._capture.suspend_delivery(False)
                inactive_since = None
                capture_was_started = self._capture.is_started
                capture_started = time.perf_counter()
                try:
                    capture_ready = self._capture.start()
                except Exception as exc:
                    if not self.settings.preview_enabled and not self._capture._hdr_active:
                        raise
                    self._wait_for_preview_capture(exc)
                    continue
                if not capture_ready:
                    self._emit_metrics(None)
                    time.sleep(0.10)
                    continue
                if not capture_was_started:
                    self._log(
                        "info",
                        f"屏幕采集启动完成: start_ms="
                        f"{(time.perf_counter() - capture_started) * 1000:.1f} / "
                        f"backend={self._capture.backend_name}",
                        force=True,
                    )
                    if self._capture.backend_error:
                        self._log(
                            "warning",
                            self._capture.backend_error,
                            force=True,
                        )
                started = time.perf_counter()
                capture_started = time.perf_counter()
                previous_backend = self._capture.actual_backend
                try:
                    frame = self._capture.grab()
                except Exception as exc:
                    if not self.settings.preview_enabled and not self._capture._hdr_active:
                        raise
                    self._wait_for_preview_capture(exc)
                    continue
                if previous_backend != self._capture.actual_backend:
                    self._log("warning", self._capture.backend_error, force=True)
                capture_ms = (time.perf_counter() - capture_started) * 1000
                acquired_at = self._capture.captured_at
                now = time.monotonic()
                if (
                    self._inference_future is not None
                    and self._inference_future.done()
                ):
                    try:
                        result = self._inference_future.result()
                        self._last_inference_ms = result.inference_ms
                        self._timing_samples["inference_ms"].append(
                            self._last_inference_ms
                        )
                        self._inference_frames += 1
                        self._inference_times.append(now)
                        if (self._pending_settings is None and not self._stop_event.is_set()
                                and self._submitted_region == self._capture._region_key):
                            self._apply_detection_result(result, now)
                    except Exception as exc:
                        self._log(
                            "error",
                            f"推理线程错误: {type(exc).__name__}: {exc}",
                            force=True,
                        )
                    finally:
                        self._inference_future = None
                    if self._pending_settings is not None:
                        continue

                if frame is None:
                    self._emit_metrics(None)
                    time.sleep(1.0 / _capture_rate(self.settings))
                    continue
                if self._capture_frames == 0:
                    self._log(
                        "info",
                        f"首帧已采集: first_frame_ms="
                        f"{(time.perf_counter() - capture_started) * 1000:.1f}",
                        force=True,
                    )
                self._last_capture_ms = capture_ms
                self._timing_samples["capture_ms"].append(self._last_capture_ms)
                self._capture_frames += 1
                self._capture_times.append(time.monotonic())
                self._advanced.submit(frame, acquired_at)
                if self.settings.auto_patrol_enabled:
                    yield_reason = ""
                    if self._advanced.busy:
                        yield_reason = "高级收杆中"
                    elif self._latest_boxes or self._bite_streak > 0:
                        yield_reason = "检测到上钩"
                    elif now < self._next_reel_at:
                        yield_reason = "收杆冷却中"
                    elif self.settings.auto_feed_enabled and (
                        self._latest_feed_label == "zero"
                        or self._feed_state.state in {"SENDING", "WAIT_RECOVER"}
                    ):
                        yield_reason = "自动喂食中"
                    self._patrol.update(frame, now, yield_reason=yield_reason)

                inference_interval = 1.0 / max(1.0, self.settings.inference_fps)
                preview_interval = 1.0 / max(
                    5.0,
                    min(60.0, self.settings.preview_fps),
                )
                if self._inference_future is None and now >= next_inference_at:
                    settings_snapshot = replace(self.settings)
                    needs_inference = bool(
                        settings_snapshot.bite_detection_enabled
                        or settings_snapshot.auto_feed_enabled
                        or settings_snapshot.preview_enabled
                    )
                    if needs_inference:
                        resize_started = time.perf_counter()
                        inference_frame, scale_x, scale_y = (
                            self._bite.resize_for_inference(
                                frame,
                                max_width=settings_snapshot.yolo_imgsz,
                            )
                            if (
                                self._bite is not None
                                and settings_snapshot.bite_detection_enabled
                            )
                            else (frame, 1.0, 1.0)
                        )
                        self._last_resize_ms = (
                            time.perf_counter() - resize_started
                        ) * 1000
                        self._timing_samples["resize_ms"].append(
                            self._last_resize_ms
                        )
                        feed_x1, feed_y1, feed_x2, feed_y2 = (
                            pixel_region(frame.shape[1], frame.shape[0], settings_snapshot.feed_regions)
                        )
                        feed_frame = (
                            frame[feed_y1:feed_y2, feed_x1:feed_x2].copy()
                            if (
                                settings_snapshot.auto_feed_enabled
                                or settings_snapshot.preview_enabled
                            )
                            else frame[0:0, 0:0].copy()
                        )
                        # DXcam may reuse its one-shot buffer on the next grab.
                        if settings_snapshot.bite_detection_enabled and np.shares_memory(inference_frame, frame):
                            inference_frame = inference_frame.copy()
                        elif not settings_snapshot.bite_detection_enabled:
                            inference_frame = feed_frame
                        self._submitted_region = self._capture._region_key
                        self._inference_future = self._executor.submit(
                            self._detect_frame,
                            inference_frame,
                            feed_frame,
                            scale_x,
                            scale_y,
                            settings_snapshot,
                            acquired_at,
                        )
                        next_inference_at = now + inference_interval
                elif self._inference_future is not None and now >= next_inference_at:
                    self._inference_skipped += 1
                    next_inference_at = now + inference_interval

                if self.settings.preview_enabled and now >= self._next_preview_at:
                    preview_started = time.perf_counter()
                    annotated = self._annotate(
                        frame,
                        self._latest_boxes,
                        self._latest_feed_label,
                    )
                    self._last_preview_ms = (time.perf_counter() - preview_started) * 1000
                    qimage_started = time.perf_counter()
                    image = self._to_qimage(annotated)
                    self._last_qimage_ms = (time.perf_counter() - qimage_started) * 1000
                    self._timing_samples["preview_ms"].append(self._last_preview_ms)
                    self._timing_samples["qimage_ms"].append(self._last_qimage_ms)
                    image.setText("game_size", f"{frame.shape[1]}x{frame.shape[0]}")
                    self.frame_ready.emit(image)
                    self._preview_times.append(now)
                    self._next_preview_at = now + preview_interval
                self._emit_metrics(frame)
                del frame
                elapsed = time.perf_counter() - started
                time.sleep(max(0.0, 1.0 / _capture_rate(self.settings) - elapsed))
        except Exception as exc:
            self._set_status("运行错误")
            self._log("error", f"{type(exc).__name__}: {exc}", force=True)
        finally:
            self._advanced.close()
            self._patrol.set_landmark_detector(None)
            self._patrol.close()
            self._landmark_detector = None
            self._drain_advanced_events()
            if self._capture is not None:
                self._capture.close()
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
            self._inference_future = None
            try:
                self._write_session_report()
            except OSError as exc:
                self._log("warning", f"性能报告写入失败: {exc}", force=True)
            self._running = False
            self._log("info", "检测线程已停止", force=True)
            self.finished.emit()

    def _write_session_report(self):
        capture = self._capture
        detector = self._bite
        report = {
            "capture_backend": capture.actual_backend if capture else None,
            "capture_device": capture.actual_device if capture else None,
            "capture_output": capture.actual_output if capture else None,
            "onnx_provider": getattr(detector, "device", None),
            "onnx_device_id": getattr(detector, "device_id", None),
            "onnx_input_shape": getattr(detector, "last_input_shape", None),
            "capture_frames": self._capture_frames,
            "inference_frames": self._inference_frames,
            "inference_skipped": self._inference_skipped,
            "stale_action_skips": self._stale_action_skips,
            "stage_window_samples": 256,
            "stages_ms": {k: self._timing_stats(k) for k, v in self._timing_samples.items() if v},
            "result_age_p95_ms": self._timing_stats("result_age_ms")["p95"] if self._timing_samples["result_age_ms"] else None,
        }
        path = self.paths.log_dir / f"session_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def request_stop(self) -> None:
        self._stop_event.set()
        self._advanced.suspend()
        self._patrol.suspend("已请求停止")

    def request_emergency_stop(self) -> None:
        self._emergency_requested.set()
        self._input.trigger_emergency_stop()

    def _detect_frame(
        self,
        inference_frame: np.ndarray,
        feed_roi: np.ndarray,
        box_scale_x: float,
        box_scale_y: float,
        settings: AppSettings,
        captured_at: float,
    ) -> DetectionResult:
        if not self._inference_priority_set:
            self._set_inference_thread_priority()
        started = time.perf_counter()
        bite_boxes: list[tuple[int, int, int, int, float]] = []
        bite_confidence = 0.0
        feed_label, zero_score, nonzero_score = "not_found", 0.0, 0.0
        timing: dict[str, float] = {}

        if settings.bite_detection_enabled and self._bite is not None:
            detected_boxes, bite_confidence = self._bite.detect(inference_frame)
            bite_boxes = [
                (
                    round(x1 * box_scale_x),
                    round(y1 * box_scale_y),
                    round(x2 * box_scale_x),
                    round(y2 * box_scale_y),
                    confidence,
                )
                for x1, y1, x2, y2, confidence in detected_boxes
            ]
            timing.update(getattr(self._bite, "last_timing", {}))
        if (
            self._feed is not None
            and (settings.auto_feed_enabled or settings.preview_enabled)
        ):
            feed_started = time.perf_counter()
            feed_label, zero_score, nonzero_score = self._feed.classify_roi(feed_roi)
            timing["feed_ms"] = (time.perf_counter() - feed_started) * 1000
        elapsed_ms = (time.perf_counter() - started) * 1000
        timing["total_ms"] = elapsed_ms
        return DetectionResult(
            boxes=bite_boxes,
            bite_confidence=bite_confidence,
            feed_label=feed_label,
            zero_score=zero_score,
            nonzero_score=nonzero_score,
            inference_ms=elapsed_ms,
            captured_at=captured_at,
            timing=timing,
        )

    def _set_inference_thread_priority(self) -> None:
        self._inference_priority_set = True
        if sys.platform != "win32":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentThread.restype = ctypes.c_void_p
            kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
            kernel32.SetThreadPriority.restype = ctypes.c_bool
            # THREAD_PRIORITY_BELOW_NORMAL
            kernel32.SetThreadPriority(kernel32.GetCurrentThread(), -1)
        except Exception:
            self._log("debug", "无法降低推理线程优先级")

    def _update_activity_state(self, info: TargetWindowInfo) -> None:
        if not info.valid:
            state = WINDOW_INVALID
        elif info.is_minimized or info.client_rect is None:
            state = GAME_MINIMIZED
        elif not info.is_foreground:
            state = GAME_INACTIVE
        else:
            state = GAME_ACTIVE
        if state == self._activity_state:
            return
        self._activity_state = state
        # Do not act on an inference submitted under the previous focus state.
        self._submitted_region = None
        self._bite_streak = 0
        self._feed_state.zero_streak = 0
        if state != GAME_ACTIVE:
            self._advanced.suspend()
        self._patrol.suspend("等待游戏画面")
        self._patrol.suspend("设置更新")
        messages = {
            GAME_ACTIVE: "游戏窗口已在前台，继续采集和识别",
            GAME_INACTIVE: ("游戏失焦：继续实时监测，自动输入已暂停"
                            if not _pause_for_activity(self.settings, state)
                            else "游戏窗口不在前台，暂停采集和推理"),
            GAME_MINIMIZED: "游戏窗口已最小化，暂停采集和推理",
            WINDOW_INVALID: "未找到有效的 PetitPlanet.exe 窗口，暂停采集和推理",
        }
        self._set_status(messages[state])
        self._log("info", f"{state}: {messages[state]}", force=True)

    def _apply_detection_result(
        self,
        result: DetectionResult,
        now: float,
    ) -> None:
        bite_boxes = result.boxes
        bite_confidence = result.bite_confidence
        feed_label = result.feed_label
        zero_score = result.zero_score
        nonzero_score = result.nonzero_score
        self._last_result_age_ms = max(0.0, now - result.captured_at) * 1000
        self._timing_samples["result_age_ms"].append(self._last_result_age_ms)
        self._last_feed_ms = result.timing.get("feed_ms", 0.0)
        self._timing_samples["feed_ms"].append(self._last_feed_ms)
        for timing_name in (
            "letterbox_ms",
            "tensor_ms",
            "session_ms",
            "postprocess_ms",
        ):
            if timing_name in result.timing:
                self._timing_samples[timing_name].append(result.timing[timing_name])
        self._latest_boxes = bite_boxes
        self._latest_feed_label = feed_label
        self._latest_bite_confidence = bite_confidence
        self._latest_zero_score = zero_score
        self._latest_nonzero_score = nonzero_score

        if self._last_result_age_ms > self.settings.inference_result_max_age_seconds * 1000:
            self._stale_action_skips += 1
            self._set_status(f"结果过期，跳过动作 ({self._last_result_age_ms:.0f} ms)")
            return

        if self._advanced.busy:
            # The minigame owns mouse input; suppress ordinary clicks and feeding.
            self._bite_event_handled = True
            self._bite_streak = 0
            self._feed_state.reset()
            state = self._advanced.snapshot()
            colors = {"white": "白", "yellow": "黄", "safe": "白/黄", "red": "红", "unknown": "未知"}
            if state.get("color_policy")=="red_only":colors["safe"]="未确认红"
            mode = {"hold": "长按", "tap": "连点", "confirm_hold": "确认长按", "idle": "已松开",
                    "confirm_entry": "确认高级收杆", "lift": "起竿长按 · 1.2 秒"}
            prefix = "后台监测（输入暂停） · " if self._activity_state == GAME_INACTIVE else ""
            self._set_status(prefix + f"高级收杆：{colors.get(state.get('color'), '未知')}线 / "
                             + mode.get(state.get('state'), "等待状态更新"))
            return

        if bite_boxes:
            self._bite_streak += 1
            self._bite_absent_streak = 0
        else:
            self._bite_streak = 0
            self._bite_absent_streak += 1
            if self._bite_absent_streak >= 3:
                self._bite_event_handled = False

        feed_decision = self._feed_state.observe(
            feed_label,
            now,
            enabled=self.settings.master_enabled and self.settings.auto_feed_enabled,
        )
        if feed_decision.transitioned:
            self._log(
                "info",
                f"检测到体力状态变化，当前={feed_label} "
                f"zero={zero_score:.3f} nonzero={nonzero_score:.3f}",
                force=True,
            )

        action_status = "等待"
        if bite_boxes:
            action_status = "检测到上钩"
        elif feed_label == "zero":
            action_status = "检测到红 0"
        reel_considered = False
        if (
            self.settings.master_enabled
            and self._activity_state == GAME_ACTIVE
            and not self.settings.preview_only
        ):
            if (
                self.settings.auto_reel_enabled
                and self._bite_streak >= self.settings.bite_confirm_frames
                and bite_confidence >= self.settings.bite_action_confidence
                and not self._bite_event_handled
                and now >= self._next_reel_at
            ):
                reel_considered = True
                if self._input.left_click(self.settings.input_method):
                    self._advanced.note_normal_reel()
                    self._next_reel_at = now + self.settings.reel_cooldown_seconds
                    self._last_action = f"{time.strftime('%H:%M:%S')} 左键收杆"
                    action_status = "已收杆，进入冷却"
                    self._bite_event_handled = True
                    self._log(
                        "info",
                        f"执行左键收杆，置信度={bite_confidence:.3f}，"
                        f"输入={self._input.last_result}",
                        force=True,
                    )
                    self._bite_streak = 0
                else:
                    self._next_reel_at = now + 0.5
                    self._log(
                        "error",
                        f"左键收杆发送失败：{self._input.last_result}",
                        force=True,
                    )
            if (
                not reel_considered
                and self.settings.auto_feed_enabled
                and feed_decision.should_send
            ):
                # 喂食只插入 Z，不读取、释放或恢复用户正在按住的移动键。
                # 这样不会为了抢占 Z 改变 W/A/S/D 等按键状态。
                sent = self._input.press_z(self.settings.input_method)
                self._feed_state.mark_send(now, sent)
                self._last_action = (
                    f"{time.strftime('%H:%M:%S')} "
                    + ("Z 已发送，等待体力恢复" if sent else "Z 发送失败")
                )
                action_status = (
                    "已发送 Z，等待体力恢复" if sent else "Z 发送失败，等待重试"
                )
                if sent:
                    self._log(
                        "info",
                        f"发送 Z，等待体力恢复确认，zero={zero_score:.3f}, "
                        f"nonzero={nonzero_score:.3f}，"
                        f"输入={self._input.last_result}",
                        force=True,
                    )
                else:
                    self._log(
                        "error",
                        f"Z 喂食发送失败：{self._input.last_result}",
                        force=False,
                    )
                if self._feed_state.state == "PAUSED":
                    action_status = "喂食已暂停：连续输入失败"
                    self._log(
                        "error",
                        "自动喂食因连续输入失败已暂停，请检查前台窗口和权限",
                        force=True,
                    )
        elif self.settings.preview_only:
            action_status = f"预览模式：{action_status}"
        elif not self.settings.master_enabled:
            action_status = "总开关关闭"

        if self._activity_state == GAME_INACTIVE:
            action_status = f"后台监测（输入暂停）：{action_status}"
        self._set_status(action_status)

    def _emit_metrics(self, frame: np.ndarray | None) -> None:
        now_perf = time.perf_counter()
        if now_perf - self._last_metrics_at < (1.0 if self._activity_state == GAME_ACTIVE else 0.2):
            return
        self._last_metrics_at = now_perf
        now = time.monotonic()
        for timestamps in (
            self._capture_times,
            self._inference_times,
            self._preview_times,
        ):
            while timestamps and timestamps[0] < now - 2.0:
                timestamps.popleft()
        self.metrics_ready.emit(
            {
                "resolution": (
                    f"{frame.shape[1]} × {frame.shape[0]}"
                    if frame is not None
                    else (
                        f"{self._capture.size[0]} × {self._capture.size[1]}"
                        if self._capture is not None
                        else "0 × 0"
                    )
                ),
                "actual_monitor": self._capture.monitor_index if self._capture else None,
                "actual_capture_adapter": self._capture.actual_device if self._capture else None,
                "capture_backend": self._capture.backend_name if self._capture else "未知",
                "capture_color": self._capture.color_description if self._capture else "等待采集",
                "capture_source": (
                    self._capture.region_name if self._capture else "未知"
                ),
                "capture_device": (
                    self._capture.capture_device if self._capture else "未知"
                ),
                "activity_state": self._activity_state,
                "preview_fps": self._recent_fps(self._preview_times, now),
                "capture_fps": self._recent_fps(self._capture_times, now),
                "inference_fps": self._recent_fps(self._inference_times, now),
                "capture_ms": self._last_capture_ms,
                "inference_ms": self._last_inference_ms,
                "capture_stats": self._timing_stats("capture_ms"),
                "resize_stats": self._timing_stats("resize_ms"),
                "feed_stats": self._timing_stats("feed_ms"),
                "inference_stats": self._timing_stats("inference_ms"),
                "letterbox_stats": self._timing_stats("letterbox_ms"),
                "tensor_stats": self._timing_stats("tensor_ms"),
                "session_stats": self._timing_stats("session_ms"),
                "postprocess_stats": self._timing_stats("postprocess_ms"),
                "preview_stats": self._timing_stats("preview_ms"),
                "qimage_stats": self._timing_stats("qimage_ms"),
                "result_age_ms": self._last_result_age_ms,
                "inference_skipped": self._inference_skipped,
                "stale_action_skips": self._stale_action_skips,
                "bite_confidence": self._latest_bite_confidence,
                "bite_streak": self._bite_streak,
                "feed_label": self._latest_feed_label,
                "zero_score": self._latest_zero_score,
                "nonzero_score": self._latest_nonzero_score,
                "status": self._last_status,
                "last_action": self._last_action_text(),
                "preview_only": self.settings.preview_only,
                "target_window": self._input.target_description,
                "target_privilege": self._input.target_privilege,
                "target_foreground": self._input.target_is_foreground,
                "input_result": self._input.last_result,
                "feed_state": self._feed_state.state,
                "advanced_reel": self._advanced.snapshot(),
                "patrol": self._patrol.snapshot(),
                "onnx_input": getattr(self._bite, "input_shape", ()),
                "onnx_device": getattr(self._bite, "device", "未知"),
                "onnx_device_id": getattr(self._bite, "device_id", 0),
            }
        )

    @staticmethod
    def _recent_fps(timestamps: deque[float], now: float) -> float:
        if len(timestamps) < 2:
            return float(len(timestamps))
        elapsed = max(0.001, now - timestamps[0])
        return min(999.0, len(timestamps) / elapsed)

    def _timing_stats(self, name: str) -> dict[str, float]:
        values = sorted(self._timing_samples[name])
        if not values:
            return {"last": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0}
        return {
            "last": self._timing_samples[name][-1],
            "avg": sum(values) / len(values),
            "p50": values[(len(values) - 1) * 50 // 100],
            "p95": values[(len(values) - 1) * 95 // 100],
        }

    def _annotate(
        self,
        frame: np.ndarray,
        boxes: list[tuple[int, int, int, int, float]],
        feed_label: str,
    ) -> np.ndarray:
        width, height = self.preview_size
        scale = min(width / frame.shape[1], height / frame.shape[0])
        size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
        annotated = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR) if size != (frame.shape[1], frame.shape[0]) else frame.copy()

        advanced = self._advanced.snapshot()
        if advanced["active"]:
            sx,sy=annotated.shape[1]/1280,annotated.shape[0]/720
            if advanced.get("line_region"):
                x1,y1,x2,y2=advanced["line_region"]
                corner=(round(x1*sx),round(y1*sy))
                cv2.rectangle(annotated,corner,(round(x2*sx),round(y2*sy)),(255,200,60),1)
                cv2.putText(annotated,"LINE LOCK",(corner[0]+4,corner[1]+15),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,200,60),1)
            if advanced.get("tip"):
                x,y=advanced["tip"];cv2.circle(annotated,(round(x*sx),round(y*sy)),4,(200,70,255),2)
            if advanced.get("secondary_line") and advanced["secondary_line"] != advanced["line"]:
                x1, y1, x2, y2 = advanced["secondary_line"]
                sx, sy = annotated.shape[1] / 1280, annotated.shape[0] / 720
                cv2.line(annotated, (round(x1*sx), round(y1*sy)),
                         (round(x2*sx), round(y2*sy)), (255, 180, 70), 1)
            if advanced.get("region"):
                x1, y1, x2, y2 = advanced["region"]
                sx, sy = annotated.shape[1] / 1280, annotated.shape[0] / 720
                cv2.rectangle(annotated, (round(x1*sx), round(y1*sy)),
                              (round(x2*sx), round(y2*sy)), (0, 220, 255), 2)
            if advanced["line"]:
                x1, y1, x2, y2 = advanced.get("display_line") or advanced["line"]
                sx, sy = annotated.shape[1] / 1280, annotated.shape[0] / 720
                cv2.line(annotated, (round(x1*sx), round(y1*sy)),
                         (round(x2*sx), round(y2*sy)), (0, 255, 0), 2)
            cv2.putText(annotated, f"ADV {advanced['source']} {advanced['color']} / {advanced['state']} / "
                        f"{advanced['interval_ms']}ms", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)

        scale_x = annotated.shape[1] / frame.shape[1]
        scale_y = annotated.shape[0] / frame.shape[0]
        for x1, y1, x2, y2, confidence in boxes:
            preview_box = (
                round(x1 * scale_x),
                round(y1 * scale_y),
                round(x2 * scale_x),
                round(y2 * scale_y),
            )
            cv2.rectangle(
                annotated,
                preview_box[:2],
                preview_box[2:],
                (55, 220, 130),
                2,
            )
            cv2.putText(
                annotated,
                f"bite_icon {confidence:.2f}",
                (preview_box[0], max(24, preview_box[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (55, 220, 130),
                1,
                cv2.LINE_AA,
            )
        left, top, right, bottom = pixel_region(frame.shape[1], frame.shape[0], self.settings.feed_regions)
        x1, x2 = round(left * scale_x), round(right * scale_x)
        y1, y2 = round(top * scale_y), round(bottom * scale_y)
        roi_color = (70, 190, 255) if feed_label == "zero" else (160, 160, 160)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), roi_color, 2)
        cv2.putText(
            annotated,
            f"stamina: {feed_label}",
            (max(10, x1 - 155), max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            roi_color,
            1,
            cv2.LINE_AA,
        )
        patrol = (
            self._patrol.snapshot()
            if getattr(self, "_patrol", None) is not None
            else {}
        )
        if patrol.get("enabled"):
            h_img, w_img = annotated.shape[:2]
            for lm in patrol.get("landmarks", ()) or ():
                box = lm.get("box")
                if not box or len(box) != 4:
                    continue
                lx1 = max(0, min(w_img - 1, round(float(box[0]) * scale_x)))
                ly1 = max(0, min(h_img - 1, round(float(box[1]) * scale_y)))
                lx2 = max(0, min(w_img - 1, round(float(box[2]) * scale_x)))
                ly2 = max(0, min(h_img - 1, round(float(box[3]) * scale_y)))
                lm_label = str(lm.get("label", "landmark"))
                lm_conf = float(lm.get("confidence", 0.0))
                lm_color = (30, 165, 255) if lm_label == "pier" else (60, 60, 255)
                cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), lm_color, 2)
                cv2.putText(
                    annotated,
                    f"{lm_label} {lm_conf:.2f}",
                    (lx1, max(20, ly1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    lm_color,
                    1,
                    cv2.LINE_AA,
                )
            shore_top_x = patrol.get("shore_top_x")
            shore_bot_x = patrol.get("shore_bot_x")
            target_x = patrol.get("target_x")
            shore_x = patrol.get("shore_x")
            if isinstance(shore_top_x, (int, float)) and isinstance(shore_bot_x, (int, float)):
                cv2.line(
                    annotated,
                    (max(0, min(w_img - 1, round(float(shore_top_x) * w_img))), round(h_img * 0.31)),
                    (max(0, min(w_img - 1, round(float(shore_bot_x) * w_img))), round(h_img * 0.66)),
                    (255, 220, 60),
                    2,
                )
            elif isinstance(shore_x, (int, float)):
                sx_px = max(0, min(w_img - 1, round(float(shore_x) * w_img)))
                cv2.line(annotated, (sx_px, round(h_img * 0.22)), (sx_px, round(h_img * 0.68)), (255, 220, 60), 2)
            if isinstance(target_x, (int, float)):
                tx_px = max(0, min(w_img - 1, round(float(target_x) * w_img)))
                cv2.circle(annotated, (tx_px, round(h_img * 0.455)), 6, (80, 255, 120), -1)
            yaw_dx = int(patrol.get("yaw_dx") or 0)
            cx_bot, cy_bot = w_img // 2, round(h_img * 0.88)
            tip_x = max(20, min(w_img - 20, cx_bot + yaw_dx * 3))
            tip_y = cy_bot - (24 if "W" in str(patrol.get("keys", "")) else 0)
            arrow_color = (80, 240, 140) if patrol.get("state") == "patrol" else (80, 190, 255)
            cv2.arrowedLine(annotated, (cx_bot, cy_bot), (tip_x, tip_y), arrow_color, 2, tipLength=0.3)
            label_text = (
                f"PATROL [{patrol.get('resolved_side', '?')}] {patrol.get('state')} "
                f"L={float(patrol.get('left_water', 0.0)):.2f} "
                f"C={float(patrol.get('center_water', 0.0)):.2f} "
                f"R={float(patrol.get('right_water', 0.0)):.2f} "
                f"keys={patrol.get('keys', '-')} yaw={yaw_dx:+d} mot={float(patrol.get('motion_px', 0.0)):.1f}"
            )
            cv2.putText(
                annotated,
                label_text,
                (12, h_img - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                arrow_color,
                1,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def _to_qimage(frame: np.ndarray) -> QImage:
        return QImage(
            frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
            QImage.Format.Format_BGR888,
        ).copy()

    def _set_status(self, status: str) -> None:
        if status != self._last_status:
            self._last_status = status
            self.status_ready.emit(status)

    def _log(self, level: str, message: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_log_at.get(message, 0.0) < 2.0:
            return
        self._last_log_at[message] = now
        self._logger.write(level, message)
        self.log_ready.emit(level, message)

    def _last_action_text(self) -> str:
        cooldown = ""
        if self._next_reel_at > time.monotonic():
            cooldown = " / 收杆冷却中"
        return self._last_action + cooldown


class WorkerController(QObject):
    def __init__(self, paths: AppPaths, settings: AppSettings) -> None:
        super().__init__()
        self.worker = DetectionWorker(paths, settings)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

    def start(self) -> None:
        if not self.thread.isRunning():
            self.thread.start()

    def stop(self) -> None:
        self.worker.request_stop()

    def emergency_stop(self) -> None:
        self.worker.request_emergency_stop()

    def test_input(self, action: str) -> None:
        self.worker.input_tests.put(action)

    def update_settings(self, settings: AppSettings) -> None:
        self.worker.apply_settings(settings)
