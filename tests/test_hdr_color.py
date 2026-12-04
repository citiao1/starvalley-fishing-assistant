import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import cv2
import numpy as np

from fishing_assistant.config import AppSettings, load_settings
from fishing_assistant.display_color import DisplayColor
from fishing_assistant.engine import ScreenCapture, _capture_options
from fishing_assistant.hdr_color import ScRgbToSdr
from fishing_assistant.input_control import TargetWindowInfo
from fishing_assistant.window_capture import WindowCapture


class HdrColorTests(TestCase):
    def test_hdr_highlights_keep_separation_before_8bit_quantization(self):
        hdr = np.array([[[2,2,2,1],[3,3,3,1],[6,6,6,1]]], np.float16)
        corrected = ScRgbToSdr(240).convert(hdr)
        clipped = (np.clip(hdr[...,:3],0,1)*255).astype(np.uint8)
        self.assertEqual(clipped[0,:,0].tolist(), [255,255,255])
        self.assertGreater(int(corrected[0,1,0])-int(corrected[0,0,0]), 10)
        self.assertGreater(int(corrected[0,2,0]), int(corrected[0,1,0]))
        self.assertEqual(corrected.dtype, np.uint8)
        self.assertEqual(hdr[0,1,0], 3)

    def test_rgb_to_bgr_preserves_red_yellow_and_white_recognition_ranges(self):
        hdr = np.array([[[3,.3,.3,1],[3,2.9,.2,1],[3,3,3,1]]],np.float16)
        out = ScRgbToSdr(240).convert(hdr)
        hsv = cv2.cvtColor(out,cv2.COLOR_BGR2HSV)[0]
        self.assertTrue(hsv[0,0] <= 15 or hsv[0,0] >= 170)
        self.assertGreater(hsv[0,1],105)
        self.assertGreater(hsv[0,2],175)
        self.assertTrue(16 <= hsv[1,0] <= 43)
        self.assertLess(hsv[2,1],10)
        self.assertGreater(hsv[2,2],205)

    def test_nonfinite_negative_values_and_invalid_layout_are_handled(self):
        hdr = np.array([[[np.nan,-1,np.inf,1],[-np.inf,0,0,1]]],np.float16)
        out = ScRgbToSdr().convert(hdr)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(out[0,0,1],0)
        self.assertEqual(out[0,1].tolist(),[0,0,0])
        with self.assertRaises(ValueError):
            ScRgbToSdr().convert(np.zeros((3,4,4),np.uint8))

    def test_white_level_compensation_and_brightness_are_deterministic(self):
        raw = np.array([[[.3,.6,1,1]]],np.float16)
        a = ScRgbToSdr(80).convert(raw)
        b = ScRgbToSdr(240).convert(raw*3)
        self.assertLessEqual(np.abs(a.astype(int)-b.astype(int)).max(),1)
        self.assertLess(ScRgbToSdr(240,75).convert(raw)[0,0,0],ScRgbToSdr(240,100).convert(raw)[0,0,0])

    def test_sdr_native_callback_keeps_exact_bgr_pixels(self):
        handlers = {}
        native = mock.Mock()
        native.event.side_effect = lambda f: handlers.setdefault(f.__name__,f)
        native.start_free_threaded.return_value.is_finished.return_value = False
        with mock.patch("windows_capture.WindowsCapture",return_value=native), \
             mock.patch("fishing_assistant.hdr_capture.HdrWindowCapture") as hdr:
            capture = WindowCapture(1,(0,0,32,24),30,display_color=DisplayColor(False,80,"test",True))
            capture.accept_after = 0
            pixels = np.full((24,32,4),[17,93,201,255],np.uint8)
            handlers['on_frame_arrived'](NS(frame_buffer=pixels,width=32,height=24,timespan=time.perf_counter()*1e7),None)
            image,_ = capture.take()
            self.assertTrue(np.array_equal(image,pixels[...,:3]))
            self.assertFalse(np.shares_memory(image,pixels))
            hdr.assert_not_called()
            capture.close()

    def test_hdr_factory_never_initializes_the_clipping_8bit_path(self):
        with mock.patch("windows_capture.WindowsCapture") as native, \
             mock.patch("fishing_assistant.hdr_capture.HdrWindowCapture") as hdr:
            capture = WindowCapture(1,(0,0,32,24),30,hdr_brightness=95,
                display_color=DisplayColor(True,240,"test",True))
            hdr.assert_called_once_with(1,(0,0,32,24),30,240,95)
            capture.take();capture.set_paused(True);capture.close()
            native.assert_not_called()
            hdr.return_value.take.assert_called_once()

    def test_settings_default_and_invalid_hdr_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=NS(settings_file=Path(tmp)/'settings.json')
            settings=load_settings(paths)
            self.assertEqual((settings.capture_color_mode,settings.hdr_brightness),('auto',100))
            paths.settings_file.write_text(json.dumps({'capture_color_mode':'invalid','hdr_brightness':'bad'}))
            settings=load_settings(paths)
            self.assertEqual((settings.capture_color_mode,settings.hdr_brightness),('auto',100))


class HdrCapturePolicyTests(TestCase):
    def test_color_mode_changes_invalidate_capture_generation_and_restart(self):
        capture=ScreenCapture(0,None)
        with mock.patch("fishing_assistant.engine.query_display_color",return_value=DisplayColor(True,240)), \
             mock.patch.object(capture,'pause') as pause:
            capture._refresh_color(1)
            self.assertTrue(capture._hdr_active)
            self.assertEqual(capture._color_generation,1)
            pause.assert_called_once()
            capture._refresh_color(1)
            self.assertEqual(capture._color_generation,1)
        capture._next_color_probe_at=0
        with mock.patch("fishing_assistant.engine.query_display_color",return_value=DisplayColor(False,80)):
            capture._refresh_color(1)
        self.assertFalse(capture._hdr_active)
        self.assertEqual(capture._color_generation,2)

    def test_hdr_forces_float_window_capture_and_never_falls_back_to_desktop(self):
        capture=ScreenCapture(0,None,capture_backend='auto')
        capture._hdr_active=True
        capture._window_hwnd=1
        capture._screen_region=(0,0,32,24)
        with mock.patch('fishing_assistant.window_capture.WindowCapture',side_effect=RuntimeError('HDR failed')), \
             mock.patch.object(capture,'_start_dxcam') as desktop:
            with self.assertRaisesRegex(RuntimeError,'HDR failed'):
                capture._start_backend()
            desktop.assert_not_called()

    def test_monitor_preference_is_restored_after_hdr_is_disabled(self):
        capture=ScreenCapture(1,None,capture_source='monitor')
        capture._monitors=[{},dict(left=0,top=0,width=1920,height=1080)]
        capture._apply_monitor_region(1,False)
        info=TargetWindowInfo(hwnd=1,valid=True,client_rect=(100,100,1700,1000))
        with mock.patch('fishing_assistant.engine.query_display_color',return_value=DisplayColor(True,240)):
            self.assertTrue(capture.resolve_target_region(info))
        self.assertEqual(capture.region_name,'game_window')
        capture._next_color_probe_at=0
        with mock.patch('fishing_assistant.engine.query_display_color',return_value=DisplayColor(False,80)):
            self.assertTrue(capture.resolve_target_region(info))
        self.assertEqual(capture.region_name,'monitor')
        self.assertEqual(capture.size,(1920,1080))
        self.assertEqual(capture.capture_source,'monitor')

    def test_color_settings_are_passed_through_preview_options(self):
        options=_capture_options(AppSettings(preview_enabled=True,capture_color_mode='hdr',hdr_brightness=90))
        self.assertEqual((options['capture_color_mode'],options['hdr_brightness']),('hdr',90))
