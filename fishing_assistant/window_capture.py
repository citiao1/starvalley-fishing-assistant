"""Window-scoped WGC. Native callback buffers expire when the callback returns."""
import ctypes
from ctypes import wintypes
import sys
import threading
import time

import cv2


def client_slice(hwnd, rect, width, height):
    left, top, right, bottom = rect
    cw, ch = right - left, bottom - top
    if (width, height) == (cw, ch):
        return slice(0, ch), slice(0, cw)
    bounds = wintypes.RECT()
    window = wintypes.HWND(hwnd)
    api = ctypes.windll
    extended = api.dwmapi.DwmGetWindowAttribute(window, 9, ctypes.byref(bounds), ctypes.sizeof(bounds))
    for use_extended in (True, False):
        if use_extended and extended != 0:
            continue
        if not use_extended and not api.user32.GetWindowRect(window, ctypes.byref(bounds)):
            continue
        x, y = left - bounds.left, top - bounds.top
        if (bounds.right - bounds.left, bounds.bottom - bounds.top) == (width, height):
            if 0 <= x <= width - cw and 0 <= y <= height - ch:
                return slice(y, y + ch), slice(x, x + cw)
    raise ValueError("WGC 帧边界与游戏客户区不匹配")


class WindowCapture:
    def __init__(self, hwnd, rect, fps, color_mode="auto", hdr_brightness=100, display_color=None):
        from .display_color import query_display_color
        self._hdr = None
        info = display_color if display_color is not None else query_display_color(hwnd)
        if color_mode == "hdr" or (color_mode == "auto" and info.hdr_enabled):
            from .hdr_capture import HdrWindowCapture
            self._hdr = HdrWindowCapture(hwnd, rect, fps, info.white_nits, hdr_brightness)
            self.color_description = self._hdr.color_description
            return
        self.color_description = "SDR BGRA8"
        from windows_capture import WindowsCapture

        self.latest = None
        self.error = ""
        self.lock = threading.Lock()
        self.closed = False
        self.started = time.monotonic()
        self.accept_after = self.started
        self.received = False
        self._next_at = 0.0
        self._interval = 1.0 / fps
        interval_ms = round(1000 / fps) if sys.getwindowsversion().build >= 26100 else None
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, minimum_update_interval=interval_ms,
                                 draw_border=False if sys.getwindowsversion().build >= 20348 else None)

        @capture.event
        def on_frame_arrived(frame, control):
            now = time.monotonic()
            if self.closed or now < self.accept_after or now < self._next_at:
                return
            self._next_at = now + self._interval
            try:
                rows, cols = client_slice(hwnd, rect, frame.width, frame.height)
                owned = cv2.cvtColor(frame.frame_buffer[rows, cols], cv2.COLOR_BGRA2BGR)
                with self.lock:
                    # SystemRelativeTime uses QPC; Python 3.12 monotonic uses GetTickCount64.
                    age = max(0.0, time.perf_counter() - frame.timespan / 10_000_000)
                    captured_at = time.monotonic() - age
                    if captured_at >= self.accept_after:
                        self.latest = owned, captured_at
                        self.received = True
            except Exception as exc:
                self.error = str(exc)

        @capture.event
        def on_closed():
            self.closed = True

        self.control = capture.start_free_threaded()

    def set_paused(self, paused):
        if self._hdr is not None:
            self._hdr.set_paused(paused)
            return
        with self.lock:
            if paused:
                self.accept_after = float("inf")
                self.latest = None
            elif self.accept_after == float("inf"):
                self.accept_after = self.started = time.monotonic()
                self.received = False

    def take(self):
        if self._hdr is not None:
            return self._hdr.take()
        if self.error or self.closed or self.control.is_finished():
            raise RuntimeError(self.error or "WGC 会话已关闭")
        if not self.received and time.monotonic() - self.started > 2.0:
            raise RuntimeError("WGC 等待首帧超时")
        with self.lock:
            value, self.latest = self.latest, None
        return value

    def close(self):
        if self._hdr is not None:
            self._hdr.close()
            return
        self.closed = True
        if not self.control.is_finished():
            self.control.stop()
