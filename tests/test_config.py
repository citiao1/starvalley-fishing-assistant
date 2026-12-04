from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fishing_assistant.config import AppSettings, load_settings


class SettingsMigrationTests(unittest.TestCase):
    def make_paths(self, directory: str):
        return SimpleNamespace(settings_file=Path(directory) / "settings.json")

    def test_missing_new_fields_use_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make_paths(directory)
            paths.settings_file.write_text(
                json.dumps(
                    {
                        "preview_only": True,
                        "inference_fps": 25,
                        "onnx_provider": "directml",
                    }
                ),
                encoding="utf-8",
            )

            settings = load_settings(paths)

        self.assertIsInstance(settings, AppSettings)
        self.assertFalse(settings.preview_enabled)
        self.assertTrue(settings.pause_when_inactive)
        self.assertEqual(settings.capture_source, "game_window")
        self.assertEqual(settings.capture_buffer, 2)
        self.assertEqual(settings.opencv_threads, 1)
        self.assertEqual(settings.onnx_device_id, 1)

    def test_invalid_runtime_values_are_clamped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make_paths(directory)
            paths.settings_file.write_text(
                json.dumps(
                    {
                        "capture_source": "invalid",
                        "capture_fps": 999,
                        "capture_buffer": -5,
                        "window_probe_interval_seconds": 0,
                        "opencv_threads": "bad",
                        "monitor_index": -1,
                        "onnx_device_id": 99,
                    }
                ),
                encoding="utf-8",
            )

            settings = load_settings(paths)

        self.assertEqual(settings.capture_source, "game_window")
        self.assertEqual(settings.capture_fps, 60.0)
        self.assertEqual(settings.capture_buffer, 1)
        self.assertEqual(settings.window_probe_interval_seconds, 0.25)
        self.assertEqual(settings.opencv_threads, 1)
        self.assertEqual(settings.monitor_index, 0)
        self.assertEqual(settings.onnx_device_id, 16)

    def test_retry_value_is_preserved_below_minimum_interval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make_paths(directory)
            paths.settings_file.write_text(
                json.dumps({"feed_min_interval_seconds": 0.80, "feed_retry_interval_seconds": 0.75}),
                encoding="utf-8",
            )
            settings = load_settings(paths)
        self.assertEqual(settings.feed_min_interval_seconds, 0.80)
        self.assertEqual(settings.feed_retry_interval_seconds, 0.75)

    def test_legacy_performance_defaults_are_migrated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make_paths(directory)
            paths.settings_file.write_text(
                json.dumps(
                    {
                        "inference_fps": 30,
                        "yolo_imgsz": 1280,
                        "monitor_index": 0,
                    }
                ),
                encoding="utf-8",
            )

            settings = load_settings(paths)

        self.assertEqual(settings.inference_fps, 10.0)
        self.assertEqual(settings.yolo_imgsz, 768)
        self.assertEqual(settings.capture_fps, 10.0)
        self.assertEqual(settings.onnx_provider, "auto")


if __name__ == "__main__":
    unittest.main()
