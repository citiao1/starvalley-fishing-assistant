import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np

from fishing_assistant.advanced_reel import AdvancedReelRuntime, Observation, VirtualReelController
from fishing_assistant.config import AppSettings, load_settings, save_settings
from fishing_assistant.engine import DetectionWorker, DetectionResult, GAME_ACTIVE, _capture_rate
from fishing_assistant.input_control import WindowsInputController

ROOT = Path(__file__).resolve().parents[1]


class FakeInput:
    emergency_stopped = False
    target_is_foreground = True
    left_button_held = False
    last_result = 'fake'

    def __init__(self):
        self.events = []
        self.fail_down = self.fail_up = False

    def left_down(self, method):
        if self.fail_down:
            return False
        self.left_button_held = True
        self.events.append('down')
        return True

    def left_up(self):
        if self.fail_up:
            return False
        if self.left_button_held:
            self.events.append('up')
        self.left_button_held = False
        return True


class AdvancedRuntimeTests(TestCase):
    def runtime(self, startup=False):
        inp = FakeInput()
        r = AdvancedReelRuntime(inp, ROOT / 'templates')
        r.configure(enabled=True, allowed=True, interval_ms=100, method='sendinput_scan', now=1.)
        if not startup:
            r._controller=VirtualReelController()
        return r, inp

    def observe(self, runtime, color, now):
        runtime._observation = Observation(True, color, .95)
        runtime._captured_at = now
        runtime._observation_id += 1
        runtime._heartbeat = now
        runtime.tick(now)

    def held(self):
        r, inp = self.runtime()
        self.observe(r, 'white', 1.)
        self.observe(r, 'yellow', 1.04)
        self.assertEqual(inp.events, ['down'])
        return r, inp

    def test_timer_ticks_do_not_count_as_new_hold_confirmation(self):
        r, inp = self.runtime()
        self.observe(r, 'white', 1.)
        for t in (1.01, 1.02, 1.03):
            r.tick(t)
        self.assertEqual(inp.events, [])
        self.observe(r, 'yellow', 1.04)
        self.assertEqual(inp.events, ['down'])

    def test_startup_confirms_two_distinct_icons_then_holds_unknown_for_1_2_seconds(self):
        r,inp=self.runtime(startup=True)
        self.observe(r,'unknown',1.)
        for now in (1.005,1.01,1.02):r.tick(now)
        self.assertEqual(inp.events,[])
        self.observe(r,'unknown',1.04)
        self.assertEqual((r._controller.state,inp.events),('lift',['down']))
        for i in range(1,240):
            now=1.04+i*.005
            self.observe(r,'unknown',now)
            self.assertTrue(inp.left_button_held)
        self.observe(r,'unknown',2.241)
        self.assertEqual(inp.events,['down','up'])
        self.assertTrue(r._controller.entry_seen)
        for i in range(20):self.observe(r,'unknown',2.25+i*.03)
        self.assertEqual(inp.events,['down','up'])

    def test_startup_releases_on_focus_emergency_stale_or_icon_loss(self):
        for reason in ('focus','emergency','stale','icon'):
            with self.subTest(reason=reason):
                r,inp=self.runtime(startup=True)
                self.observe(r,'unknown',1.);self.observe(r,'unknown',1.04)
                if reason=='focus':inp.target_is_foreground=False
                elif reason=='emergency':inp.emergency_stopped=True
                elif reason=='icon':r._observation=Observation()
                now=1.25 if reason=='stale' else 1.05
                r.tick(now)
                self.assertEqual(inp.events,['down','up'])

    def test_startup_latch_survives_interval_changes_and_brief_icon_flicker(self):
        r,inp=self.runtime(startup=True)
        self.observe(r,'unknown',1.);self.observe(r,'unknown',1.04)
        r.configure(enabled=True,allowed=True,interval_ms=200,method='sendinput_scan',now=1.05)
        for i in range(12):self.observe(r,'unknown',1.06+i*.03)
        self.assertEqual(inp.events,['down','up'])
        r._observation=Observation();r._observation_id+=1;r._captured_at=1.45;r._heartbeat=1.45;r.tick(1.45)
        self.observe(r,'unknown',1.48);self.observe(r,'unknown',1.51)
        self.assertEqual(inp.events,['down','up'])

    def test_next_round_rearms_only_after_fresh_icon_absence_for_half_second(self):
        c=VirtualReelController(startup_hold_seconds=.5)
        c.step(Observation(True),0);c.step(Observation(True),.03)
        c.step(Observation(),.06)
        for i in range(1,20):c.step(Observation(),.06+i*.03)
        self.assertFalse(c.entry_seen)
        self.assertEqual(c.step(Observation(True),.66),[])
        self.assertEqual(c.step(Observation(True),.69),['left_down'])

    def test_after_startup_red_switches_to_normal_click_cadence(self):
        c=VirtualReelController(startup_hold_seconds=.5)
        c.step(Observation(True,'red'),0)
        self.assertEqual(c.step(Observation(True,'red'),.03),['left_down'])
        for i in range(1,10):c.step(Observation(True,'red'),.03+i*.05)
        self.assertEqual(c.step(Observation(True,'red'),.531),['left_up'])
        self.assertEqual(c.step(Observation(True,'red'),.54),[])
        self.assertEqual(c.step(Observation(True,'red'),.60),['left_down'])

    def test_background_observation_never_starts_startup_hold(self):
        r,inp=self.runtime(startup=True)
        inp.target_is_foreground=False
        for i in range(20):self.observe(r,'unknown',1.+i*.03)
        self.assertEqual(inp.events,[])
        self.assertFalse(r._controller.entry_seen)

    def test_stale_frame_or_main_loop_watchdog_releases_without_new_frame(self):
        for stale in ('frame', 'main'):
            with self.subTest(stale=stale):
                r, inp = self.held()
                if stale == 'frame':
                    r._heartbeat = 1.24
                else:
                    r._captured_at = 1.24
                r.tick(1.25)
                self.assertEqual(inp.events, ['down', 'up'])

    def test_focus_emergency_unknown_and_lost_icon_release(self):
        for reason in ('focus', 'emergency', 'unknown', 'icon'):
            with self.subTest(reason=reason):
                r, inp = self.held()
                if reason == 'focus': inp.target_is_foreground = False
                elif reason == 'emergency': inp.emergency_stopped = True
                elif reason == 'unknown': r._observation = Observation(True, 'unknown')
                else: r._observation = Observation()
                r.tick(1.05)
                self.assertEqual(inp.events, ['down', 'up'])

    def test_disable_method_or_interval_change_releases_and_requires_new_frames(self):
        for change in ({'enabled': False}, {'allowed': False}, {'interval_ms': 250}, {'method': 'postmessage'}):
            r, inp = self.held()
            opts = dict(enabled=True, allowed=True, interval_ms=100, method='sendinput_scan', now=1.05)
            opts.update(change)
            r.configure(**opts)
            r.tick(1.06)
            self.assertEqual(inp.events, ['down', 'up'])

    def test_failed_up_retries_and_failed_down_never_assumes_a_hold(self):
        r, inp = self.held()
        inp.fail_up = True
        r._observation = Observation()
        r.tick(1.05)
        self.assertTrue(inp.left_button_held)
        inp.fail_up = False
        r.tick(1.06)
        self.assertFalse(inp.left_button_held)
        self.assertIn('输入失败', r.error)
        r, inp = self.runtime()
        inp.fail_down = True
        self.observe(r, 'white', 1.)
        self.observe(r, 'white', 1.04)
        self.assertFalse(r._controller.held)
        self.assertFalse(inp.left_button_held)

    def test_default_100ms_and_custom_250ms_tap_spacing(self):
        for interval in (.1, .25):
            c = VirtualReelController(tap_interval=interval)
            downs, ups = [], []
            for i in range(201):
                now = i / 200
                events = c.step(Observation(True, 'red'), now)
                if 'left_down' in events: downs.append(now)
                if 'left_up' in events: ups.append(now)
            self.assertGreaterEqual(len(downs), 4)
            for a, b in zip(downs, downs[1:]):
                self.assertAlmostEqual(b-a, interval, delta=.006)
            for a, b in zip(downs, ups):
                self.assertAlmostEqual(b-a, .03, delta=.006)
        self.assertEqual(VirtualReelController().tap_interval, .1)

    def test_only_recognition_cannot_send_input_but_vision_runs_and_stops(self):
        r, inp = self.runtime()
        r.configure(enabled=True, allowed=False, interval_ms=100, method='sendinput_scan')
        r.start()
        try:
            r.submit(np.zeros((720, 1280, 3), np.uint8), time.monotonic())
            deadline = time.monotonic() + 2
            while r._observation_id == 0 and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertGreater(r._observation_id, 0)
            self.assertEqual(inp.events, [])
        finally:
            r.close()
        self.assertTrue(all(not t.is_alive() for t in r._threads))

    def test_advanced_icon_blocks_ordinary_reel_and_feed(self):
        with mock.patch('fishing_assistant.engine.SessionLogger'):
            worker = DetectionWorker(NS(log_file='unused', resources=ROOT), AppSettings(
                master_enabled=True, auto_reel_enabled=True, auto_feed_enabled=True, preview_only=False))
        worker._input = mock.Mock()
        worker._activity_state = GAME_ACTIVE
        worker._advanced._enabled = True
        now = time.monotonic()
        worker._advanced._last_icon_at = now
        result = DetectionResult([(0,0,1,1,.99)], .99, 'zero', 1., 0., 1., now, {})
        worker._apply_detection_result(result, now)
        worker._input.left_click.assert_not_called()
        worker._input.press_z.assert_not_called()

    def test_setting_defaults_save_reload_invalid_fallback_and_capture_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = NS(settings_file=Path(tmp)/'settings.json')
            s = load_settings(paths)
            self.assertEqual(s.advanced_reel_click_interval_ms, 100)
            s.advanced_reel_click_interval_ms = 250
            save_settings(paths, s)
            self.assertEqual(load_settings(paths).advanced_reel_click_interval_ms, 250)
            paths.settings_file.write_text(json.dumps({'advanced_reel_click_interval_ms': 'bad'}))
            self.assertEqual(load_settings(paths).advanced_reel_click_interval_ms, 100)
        self.assertEqual(_capture_rate(AppSettings(auto_reel_enabled=True)), 30)
        self.assertEqual(_capture_rate(AppSettings(auto_reel_enabled=True, advanced_reel_enabled=False)), 10)


class OwnedMouseTests(TestCase):
    def test_sendinput_up_after_focus_loss_emergency_and_retry(self):
        c = WindowsInputController()
        c._target_hwnd = 101
        fake = mock.Mock()
        fake.IsIconic.return_value = False
        with mock.patch.object(c, '_user32', return_value=fake), \
             mock.patch.object(type(c), 'target_is_foreground', new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(c, '_send_mouse_flag', side_effect=[True, False, True]) as send:
            self.assertTrue(c.left_down())
            c.trigger_emergency_stop()  # first release fails, retains ownership
            self.assertTrue(c.left_button_held)
            self.assertTrue(c.left_up())  # bypasses foreground/emergency checks
            self.assertFalse(c.left_button_held)
            self.assertEqual([a.args[0] for a in send.call_args_list], [2,4,4])
            self.assertFalse(c.left_down())

    def test_postmessage_release_uses_original_window(self):
        c = WindowsInputController()
        c._target_hwnd = 101
        fake = mock.Mock()
        fake.IsIconic.return_value = False
        fake.GetCursorPos.return_value = False
        with mock.patch.object(c, '_user32', return_value=fake), \
             mock.patch.object(type(c), 'target_is_foreground', new_callable=mock.PropertyMock, return_value=True):
            self.assertTrue(c.left_down('postmessage'))
            c._target_hwnd = 202
            self.assertTrue(c.left_up())
            self.assertEqual(fake.PostMessageW.call_args.args[:3], (101, c.WM_LBUTTONUP, 0))

    def test_foreground_guard_refuses_down(self):
        c = WindowsInputController()
        with mock.patch.object(type(c), 'target_is_foreground', new_callable=mock.PropertyMock, return_value=False), \
             mock.patch.object(c, '_send_mouse_flag') as send:
            self.assertFalse(c.left_down())
            send.assert_not_called()
