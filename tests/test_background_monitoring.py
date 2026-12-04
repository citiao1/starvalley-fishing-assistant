import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np

from fishing_assistant.config import AppPaths, AppSettings
from fishing_assistant.engine import (
    DetectionResult, DetectionWorker, ScreenCapture,
    GAME_ACTIVE, GAME_INACTIVE, GAME_MINIMIZED, WINDOW_INVALID,
    _capture_options, _pause_for_activity,
)
from fishing_assistant.input_control import TargetWindowInfo


ROOT = Path(__file__).resolve().parents[1]


class BackgroundMonitoringTests(TestCase):
    def test_preview_overrides_focus_pause_but_minimized_or_invalid_still_pause(self):
        settings = AppSettings(preview_enabled=True, pause_when_inactive=True)
        self.assertFalse(_pause_for_activity(settings, GAME_INACTIVE))
        self.assertFalse(_pause_for_activity(settings, GAME_ACTIVE))
        for state in (GAME_MINIMIZED, WINDOW_INVALID):
            self.assertTrue(_pause_for_activity(settings, state))
        self.assertTrue(_pause_for_activity(replace(settings, preview_enabled=False), GAME_INACTIVE))
        self.assertFalse(_pause_for_activity(replace(settings, preview_enabled=False, pause_when_inactive=False), GAME_INACTIVE))

    def test_preview_uses_window_capture_without_mutating_saved_desktop_preferences(self):
        settings = AppSettings(preview_enabled=True, capture_source="monitor", capture_backend="dxcam")
        options = _capture_options(settings)
        self.assertEqual((options["capture_source"], options["capture_backend"]), ("game_window", "wgc"))
        self.assertEqual((settings.capture_source, settings.capture_backend), ("monitor", "dxcam"))
        off = _capture_options(replace(settings, preview_enabled=False))
        self.assertEqual((off["capture_source"], off["capture_backend"]), ("monitor", "dxcam"))

    def test_wgc_start_or_delivery_failure_never_substitutes_a_desktop_frame(self):
        cap = ScreenCapture(0, None, **_capture_options(AppSettings(preview_enabled=True)))
        cap._window_hwnd = 123
        cap._screen_region = (0,0,80,60)
        cap._mss = mock.Mock()
        with mock.patch("fishing_assistant.window_capture.WindowCapture", side_effect=RuntimeError("unavailable")), \
             mock.patch.object(cap, "_start_dxcam") as desktop:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                cap._start_backend()
            desktop.assert_not_called()
        cap._started = True
        cap._wgc = mock.Mock()
        cap._wgc.take.side_effect = RuntimeError("stopped")
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            cap.grab()
        cap._mss.grab.assert_not_called()

    def worker(self, settings):
        with mock.patch("fishing_assistant.engine.SessionLogger"):
            return DetectionWorker(NS(log_file="unused", resources=ROOT), settings)

    def test_focus_transition_discards_pending_actions_without_clearing_failure_lock(self):
        worker = self.worker(AppSettings(preview_enabled=True))
        worker._activity_state = GAME_ACTIVE
        worker._advanced = mock.Mock()
        worker._submitted_region = (1,2)
        worker._bite_streak = 4
        worker._feed_state.zero_streak = 3
        worker._feed_state.state = "PAUSED"
        worker._feed_state.input_failures = 3
        info = TargetWindowInfo(hwnd=1,valid=True,is_foreground=False,client_rect=(0,0,768,432))
        worker._update_activity_state(info)
        self.assertIsNone(worker._submitted_region)
        self.assertEqual((worker._bite_streak, worker._feed_state.zero_streak), (0,0))
        self.assertEqual((worker._feed_state.state, worker._feed_state.input_failures), ("PAUSED",3))
        worker._advanced.suspend.assert_called_once()
        self.assertIn("继续实时监测", worker._last_status)

    def test_background_detection_updates_values_but_sends_neither_reel_nor_feed(self):
        worker = self.worker(AppSettings(preview_enabled=True, preview_only=False,
            master_enabled=True, auto_reel_enabled=True, auto_feed_enabled=True, feed_confirm_frames=1))
        worker._activity_state = GAME_INACTIVE
        worker._input = mock.Mock()
        now = time.monotonic()
        result = DetectionResult([(0,0,10,10,.99)], .99, "zero", 1., 0., 1., now, {})
        worker._apply_detection_result(result, now)
        self.assertEqual(worker._latest_bite_confidence, .99)
        self.assertEqual(worker._latest_feed_label, "zero")
        worker._input.left_click.assert_not_called()
        worker._input.press_z.assert_not_called()
        self.assertIn("后台监测", worker._last_status)

    def test_background_run_loop_retries_capture_and_emits_preview_without_input(self):
        paths = AppPaths()
        with tempfile.TemporaryDirectory() as tmp:
            paths.log_dir = Path(tmp)
            paths.log_file = paths.log_dir/"session.log"
            settings = AppSettings(preview_enabled=True, pause_when_inactive=True,
                preview_only=False, master_enabled=True, auto_reel_enabled=True,
                auto_feed_enabled=True, onnx_provider="cpu", static_onnx=True,
                capture_source="monitor", capture_backend="dxcam")
            with mock.patch("fishing_assistant.engine.ScreenCapture") as create, \
                 mock.patch("fishing_assistant.engine.SessionLogger"):
                worker = DetectionWorker(paths, settings)
                worker._input = mock.Mock()
                worker._input.emergency_stopped = False
                worker._input.target_is_foreground = False
                worker._input.left_button_held = False
                worker._advanced.input = worker._input
                worker._input.refresh_target.return_value = TargetWindowInfo(
                    hwnd=1,pid=2,valid=True,is_foreground=False,client_rect=(0,0,768,432))
                cap = create.return_value
                cap.size = (768,432)
                cap.capture_source = cap.region_name = "game_window"
                cap.actual_backend = cap.backend_name = "fixture-wgc"
                cap.actual_device = cap.actual_output = None
                cap.backend_error = ""
                cap._region_key = (1,2)
                attempts = []
                def start():
                    attempts.append(1)
                    if len(attempts) == 1:
                        raise RuntimeError("temporary WGC startup failure")
                    return True
                cap.start.side_effect = start
                image = np.zeros((432,768,3),np.uint8)
                def grab():
                    if cap.grab.call_count == 3:
                        raise RuntimeError("temporary WGC delivery failure")
                    cap.captured_at = time.monotonic()
                    if worker._capture_frames == 7:
                        worker.request_stop()
                    return image
                cap.grab.side_effect = grab
                frames = []
                worker.frame_ready.connect(frames.append)
                worker.run()
                options = create.call_args.kwargs
                self.assertEqual((options["capture_source"], options["capture_backend"]), ("game_window","wgc"))
                self.assertEqual(worker._capture_frames, 8)
                self.assertGreater(worker._inference_frames, 0)
                self.assertGreater(len(frames), 0)
                self.assertEqual(cap.pause.call_count, 2)  # failures, never focus loss
                self.assertNotIn(mock.call(True), cap.suspend_delivery.call_args_list)
                worker._input.left_down.assert_not_called()
                worker._input.left_click.assert_not_called()
                worker._input.press_z.assert_not_called()
