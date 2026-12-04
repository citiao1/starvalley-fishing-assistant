import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fishing_assistant.config import AppSettings, load_settings, save_settings
from fishing_assistant.feed_calibration import CalibrationDialog
from fishing_assistant.feed_detector import FeedZeroDetector, largest_component, read_image, red_mask, template_roi
from fishing_assistant.feed_region import REFERENCE_BOX, pixel_region, profile_key, valid_profiles


class FeedRegionTests(TestCase):
    def test_defaults_and_per_aspect_persistence(self):
        self.assertEqual(pixel_region(2560, 1440, {}), REFERENCE_BOX)
        profiles = {"8:5": [.5, .4, .55, .45]}
        with TemporaryDirectory() as directory:
            paths = SimpleNamespace(settings_file=Path(directory) / "settings.json")
            paths.settings_file.write_text("{}", encoding="utf-8")
            self.assertEqual(load_settings(paths).feed_regions, {})
            save_settings(paths, AppSettings(feed_regions=profiles))
            profiles = load_settings(paths).feed_regions
        self.assertEqual(pixel_region(1920, 1200, profiles), (960, 480, 1056, 540))
        self.assertEqual(pixel_region(2560, 1600, profiles), (1280, 640, 1408, 720))
        self.assertEqual(profile_key(1919, 1200, profiles), "8:5")
        self.assertEqual(pixel_region(2560, 1440, profiles), REFERENCE_BOX)
        self.assertEqual(valid_profiles({"16:0": [0, 0, 1, 1], "4:3": [0, 1, 1, 0]}), {})

    def test_preview_box_matches_inference_crop(self):
        from fishing_assistant.engine import DetectionWorker
        profiles = {"8:5": [.5, .4, .55, .45]}
        worker = SimpleNamespace(preview_size=(321, 240), settings=AppSettings(feed_regions=profiles))
        worker._advanced = SimpleNamespace(snapshot=lambda: {"active": False})
        frame = np.zeros((1200, 1920, 3), np.uint8)
        image = DetectionWorker._annotate(worker, frame, [], "zero")
        left, top, right, _ = pixel_region(1920, 1200, profiles)
        center_x = round((left + right) / 2 * image.shape[1] / 1920)
        y = round(top * image.shape[0] / 1200)
        self.assertEqual(image[y, center_x].tolist(), [70, 190, 255])

    def test_off_center_digits_on_wide_and_tall_frames(self):
        root = Path(__file__).resolve().parents[1] / "templates"
        templates = [root / f"feed_red_{n}.png" for n in (0, 2)]
        detector = FeedZeroDetector.from_images(*templates)
        for path, expected in zip(templates, ("zero", "nonzero")):
            ref = read_image(path)
            l, t, r, b = template_roi(ref.shape[1], ref.shape[0])
            digit = ref[t:b, l:r]
            dh, dw = digit.shape[:2]
            for w, h in ((1920, 1200), (3440, 1440), (1440, 1080)):
                frame = np.zeros((h, w, 3), np.uint8)
                frame[600:600+dh, 900:900+dw] = digit
                box = [900/w, 600/h, (900+dw)/w, (600+dh)/h]
                x, y, right, bottom = pixel_region(w, h, {profile_key(w, h, {}): box})
                self.assertEqual(detector.classify_roi(frame[y:bottom, x:right])[0], expected)
                self.assertEqual(detector.classify(frame)[0], "not_found")


    def test_current_hud_default_preserves_reference_templates(self):
        root = Path(__file__).resolve().parents[1] / "templates"
        paths = [root / f"feed_red_{n}.png" for n in (0, 2)]
        detector = FeedZeroDetector.from_images(*paths)
        self.assertEqual(pixel_region(2560, 1440, {}), (2035, 1108, 2080, 1175))
        self.assertEqual(template_roi(2560, 1440), (2078, 1168, 2140, 1230))
        for path, expected in zip(paths, ("zero", "nonzero")):
            ref = read_image(path)
            l, t, r, b = template_roi(ref.shape[1], ref.shape[0])
            glyph = largest_component(red_mask(ref[t:b, l:r]))
            self.assertIsNotNone(glyph)
            for width, height in ((2560, 1440), (1920, 1080)):
                frame = np.zeros((height, width, 3), np.uint8)
                left, top, right, bottom = pixel_region(width, height, {})
                scale = min((right-left-6)/glyph.shape[1], (bottom-top-6)/glyph.shape[0])
                digit = cv2.resize(glyph, (round(glyph.shape[1]*scale), round(glyph.shape[0]*scale)),
                                   interpolation=cv2.INTER_NEAREST)
                y = top + (bottom-top-digit.shape[0])//2
                x = left + (right-left-digit.shape[1])//2
                frame[y:y+digit.shape[0], x:x+digit.shape[1], 2] = digit
                self.assertEqual(detector.classify(frame)[0], expected)


class CalibrationDialogTests(TestCase):
    def test_preview_drag_import_reset_and_cancel(self):
        app = QApplication.instance() or QApplication([])
        frame = QImage(320, 200, QImage.Format.Format_RGB32)
        frame.fill(Qt.GlobalColor.black)
        frame.setText("game_size", "2560x1600")
        original = {"4:3": [0.1, 0.1, 0.2, 0.2]}
        dialog = CalibrationDialog(original, frame)
        dialog.show()
        self.addCleanup(dialog.close)
        app.processEvents()
        self.assertEqual(dialog.canvas.source_size, (2560, 1600))
        target = dialog.canvas.target()
        def point(x, y):
            return QPoint(round(target.x() + target.width()*x), round(target.y() + target.height()*y))
        QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, pos=point(.8, .8))
        QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, pos=point(.6, .5))
        for actual, expected in zip(dialog.profiles["8:5"], (.6, .5, .8, .8)):
            self.assertAlmostEqual(actual, expected, delta=.005)
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "客户区.png")
            img = QImage(400, 300, QImage.Format.Format_RGB32)
            img.fill(Qt.GlobalColor.black)
            self.assertTrue(img.save(path))
            with mock.patch("fishing_assistant.feed_calibration.QFileDialog.getOpenFileName", return_value=(path, "")):
                dialog.open_image()
        self.assertEqual(dialog.key, "4:3")
        dialog.reset_button.click()
        self.assertNotIn("4:3", dialog.profiles)
        self.assertIn("8:5", dialog.profiles)
        dialog.reject()
        self.assertEqual(original, {"4:3": [0.1, 0.1, 0.2, 0.2]})
