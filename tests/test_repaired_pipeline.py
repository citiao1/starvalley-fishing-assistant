import json
import os
import tempfile
import time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np
from PySide6.QtWidgets import QApplication

from fishing_assistant.config import AppSettings, AppPaths
from fishing_assistant.engine import GAME_ACTIVE, DetectionResult, DetectionWorker, ScreenCapture
from fishing_assistant.feed_detector import FeedZeroDetector
from fishing_assistant.input_control import TargetWindowInfo, WindowsInputController
from fishing_assistant.onnx_detector import OnnxBiteDetector
from fishing_assistant import ui


class CaptureTests(TestCase):
    def test_dxgi_matches_desktop_rect_across_adapters(self):
        def output(x, width):
            return NS(update_desc=lambda: None, attached_to_desktop=True, resolution=(width, 1440),
                      desc=NS(DesktopCoordinates=NS(left=x, top=0)))
        cap = ScreenCapture(1, None)
        cap.monitor = dict(left=-2160, top=0, width=2160, height=1440)
        factory = NS(outputs=[[output(0, 2560)], [output(-2160, 2160)]])
        with mock.patch.dict("sys.modules", dxcam=NS(**{"__factory": factory})):
            self.assertEqual(cap._dxgi_output(), (1, 0))

    def test_no_new_dxgi_frame_does_not_use_mss(self):
        cap = ScreenCapture(0, None, capture_backend="dxcam")
        cap._started = True
        cap._screen_region = (0, 0, 16, 16)
        cap._dxcam = mock.Mock()
        cap._dxcam.grab.return_value = None
        self.assertIsNone(cap.grab())
        cap._dxcam.grab.assert_called_once_with(copy=False)

    def test_window_fallback_and_explicit_error(self):
        for requested in ("auto", "wgc"):
            cap = ScreenCapture(0, None, capture_backend=requested)
            cap._window_hwnd = 123
            cap._screen_region = (0, 0, 80, 60)
            with mock.patch("fishing_assistant.window_capture.WindowCapture", side_effect=RuntimeError("closed")), mock.patch.object(cap, "_start_dxcam", side_effect=ValueError("missing")):
                if requested == "auto":
                    cap._start_backend()
                    self.assertEqual(cap.actual_backend, "mss")
                else:
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        cap._start_backend()

    def test_runtime_capture_settings_do_not_start_capture(self):
        settings = AppSettings()
        with mock.patch("fishing_assistant.engine.SessionLogger"):
            worker = DetectionWorker(NS(log_file="unused", resources=Path(__file__).resolve().parents[1]), settings)
        worker._capture = mock.Mock()
        with mock.patch("fishing_assistant.engine.ScreenCapture") as factory:
            worker.apply_settings(replace(settings, capture_fps=15))
            worker.service_controls()
            factory.return_value.prepare.assert_called_once()
            factory.return_value.start.assert_not_called()
            factory.return_value.open.assert_not_called()


class DetectionTests(TestCase):
    def test_empty_roi(self):
        self.assertEqual(FeedZeroDetector.classify_roi(None, np.zeros((1,0,3), np.uint8)), ("not_found",0.0,0.0))

    def test_dynamic_warmup_uses_real_aspect_and_new_imgsz(self):
        detector = OnnxBiteDetector(Path("unused"), .05, 768, True, execution_provider="cpu")
        detector.input_shape = ("batch", 3, "height", "width")
        detector.input_name = "image"
        detector.session = mock.Mock()
        detector.warmup()
        self.assertEqual(detector.session.run.call_args.args[1]["image"].shape, (1,3,448,768))
        detector.configure(.05, True, 640, "cpu", 0)
        self.assertEqual(detector.session.run.call_args.args[1]["image"].shape, (1,3,384,640))

    def test_use_cuda_change_rebuilds_explicit_cuda(self):
        d = OnnxBiteDetector(Path("unused"), .05, 768, True, execution_provider="cuda")
        d.session = mock.Mock()
        with mock.patch.object(d, "_open_session") as rebuild:
            d.configure(.05, False, 768, "cuda", 0)
            rebuild.assert_called_once()

    def test_stale_detection_does_not_advance_actions_and_reel_wins_tie(self):
        settings = AppSettings(master_enabled=True, auto_reel_enabled=True, auto_feed_enabled=True,
                               preview_only=False, feed_confirm_frames=1)
        with mock.patch("fishing_assistant.engine.SessionLogger"):
            worker = DetectionWorker(NS(log_file="unused", resources=Path(__file__).resolve().parents[1]), settings)
        worker._input = mock.Mock()
        worker._activity_state = GAME_ACTIVE
        result = DetectionResult([(0,0,4,4,0.9)], 0.9, "zero", 1.0, 0.0, 5, 1.0, {})
        worker._apply_detection_result(result, 2.0)
        worker._input.left_click.assert_not_called()
        self.assertEqual(worker._bite_streak, 0)
        worker._apply_detection_result(result, 1.05)
        worker._input.left_click.assert_called_once()
        worker._input.press_z.assert_not_called()

    def test_emergency_and_preview_block_both_inputs(self):
        input_controller = WindowsInputController()
        input_controller.trigger_emergency_stop()
        with mock.patch.object(input_controller, "_resolve_target", side_effect=AssertionError):
            self.assertFalse(input_controller.left_click())
            self.assertFalse(input_controller.press_z())
        with mock.patch("fishing_assistant.engine.SessionLogger"):
            worker = DetectionWorker(NS(log_file="unused", resources=Path(__file__).resolve().parents[1]), AppSettings(preview_only=True))
        worker._input = mock.Mock()
        for action in ("z", "left_click"):
            worker.test_input(action)
        worker._input.left_click.assert_not_called()
        worker._input.press_z.assert_not_called()


class WorkerIntegrationTests(TestCase):
    def test_offline_worker_runs_real_onnx_and_preview_with_synthetic_capture(self):
        paths = AppPaths()
        with tempfile.TemporaryDirectory() as tmp:
            paths.log_dir = Path(tmp)
            paths.log_file = paths.log_dir / "session.log"
            settings = AppSettings(preview_enabled=True, preview_only=True, onnx_provider="cpu", static_onnx=True)
            with mock.patch("fishing_assistant.engine.ScreenCapture") as create, mock.patch("fishing_assistant.engine.SessionLogger"):
                worker = DetectionWorker(paths, settings)
                worker._input = mock.Mock()
                worker._input.emergency_stopped = False
                worker._input.refresh_target.return_value = TargetWindowInfo(hwnd=1, pid=2, valid=True, is_foreground=True, client_rect=(0,0,768,432))
                cap = create.return_value
                cap.size = (768, 432)
                cap.actual_backend = "fixture"
                cap.actual_device = cap.actual_output = None
                cap.backend_error = ""
                cap._region_key = (1,2)
                image = np.zeros((432,768,3),np.uint8)
                def grab():
                    cap.captured_at = time.monotonic()
                    if cap.grab.call_count == 12:
                        worker.request_stop()
                    return image
                cap.grab.side_effect = grab
                worker.run()
                report = json.loads(next(paths.log_dir.glob("session_*.json")).read_text())
                self.assertEqual(report["capture_frames"], 12)
                self.assertGreater(report["inference_frames"], 0)
                self.assertIn("preview_ms", report["stages_ms"])
                self.assertEqual(report["onnx_input_shape"], [1,3,448,768])
                worker._input.left_click.assert_not_called()
                worker._input.press_z.assert_not_called()


class SettingsTests(TestCase):
    def test_source_alone_saves_and_footer_follows_model(self):
        app = QApplication.instance() or QApplication([])
        paths = mock.Mock()
        paths.icon_path.exists.return_value = False
        paths.selected_model.side_effect = lambda s: "static.onnx" if s.static_onnx else "dynamic.onnx"
        with mock.patch.object(ui, "AppPaths", return_value=paths), mock.patch.object(ui, "load_settings", return_value=AppSettings()), mock.patch.object(ui, "save_settings") as save, mock.patch.object(ui.MainWindow, "_start_hotkey_watcher"):
            w = ui.MainWindow()
            w.hotkey_registered = False
            try:
                save.reset_mock()
                self.assertEqual(w.advanced_click_interval.value(), 100)
                self.assertEqual(w.advanced_target.currentData(), "hybrid")
                self.assertEqual(w.advanced_target.count(), 2)
                self.assertEqual(w.advanced_target.findData("rod_tail"), -1)
                self.assertEqual(w.advanced_color_policy.currentData(), "three_color")
                self.assertEqual(w.confidence.value(), .3)
                self.assertEqual(w.bite_action_confidence.value(), .3)
                self.assertFalse(hasattr(w,"advanced_mask"))
                w.advanced_target.setCurrentIndex(w.advanced_target.findData("line"))
                self.assertEqual(save.call_args.args[1].advanced_reel_target, "line")
                w.advanced_click_interval.setValue(250)
                self.assertEqual(save.call_args.args[1].advanced_reel_click_interval_ms, 250)
                w.advanced_reel.setChecked(False)
                self.assertFalse(save.call_args.args[1].advanced_reel_enabled)
                w.capture_source.setCurrentIndex(w.capture_source.findData("monitor"))
                self.assertEqual(save.call_args.args[1].capture_source, "monitor")
                w.static_onnx.setChecked(True)
                self.assertIn("static.onnx", w.footer.text())
            finally:
                w.close()
                w.deleteLater()
                app.processEvents()
