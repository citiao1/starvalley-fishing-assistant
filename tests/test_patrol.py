from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from fishing_assistant import ui
from fishing_assistant.config import AppSettings, load_settings
from fishing_assistant.input_control import WindowsInputController
from fishing_assistant.onnx_detector import OnnxBiteDetector
from fishing_assistant.patrol import (
    CoastlineObservation,
    CoastlinePatrolPlanner,
    LandmarkDetection,
    MotionTracker,
    PatrolRuntime,
    analyze_coastline,
)


def _synthetic_shore_frame(water_side: str) -> np.ndarray:
    """Create a 320x180 synthetic BGR frame with deep ocean and sandy beach."""
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    # Warm sandy beach BGR ~(95, 115, 145) -> outside deep_water_mask
    land_bgr = (95, 115, 145)
    # Deep blue ocean BGR ~(160, 115, 20) -> H~97, S~223, V=160, B-G=+45
    water_bgr = (160, 115, 20)

    if water_side == "left":
        frame[:, :170] = water_bgr
        frame[:, 170:] = land_bgr
    elif water_side == "right":
        frame[:, :150] = land_bgr
        frame[:, 150:] = water_bgr
    elif water_side == "all":
        frame[:, :] = water_bgr
    else:
        frame[:, :] = land_bgr
    return frame


class CoastlineVisionTests(unittest.TestCase):
    def test_left_and_right_water_detection(self) -> None:
        left_res = analyze_coastline(_synthetic_shore_frame("left"))
        self.assertGreater(left_res["left_water"], 0.85)
        self.assertLess(left_res["right_water"], 0.05)
        self.assertIsNotNone(left_res["shore_x"])

        right_res = analyze_coastline(_synthetic_shore_frame("right"))
        self.assertLess(right_res["left_water"], 0.05)
        self.assertGreater(right_res["right_water"], 0.85)
        self.assertIsNotNone(right_res["shore_x"])

    def test_all_land_and_all_water(self) -> None:
        land = analyze_coastline(_synthetic_shore_frame("none"))
        self.assertEqual(land["total_water"], 0.0)
        self.assertIsNone(land["shore_x"])

        water = analyze_coastline(_synthetic_shore_frame("all"))
        self.assertGreater(water["total_water"], 0.95)
        self.assertIsNone(water["shore_x"])

    def test_inland_dark_grass_and_green_shoal_excluded(self) -> None:
        # Inland dark blue-green grass (B~=G) and bright green shallow shoal (G>=B)
        grass_frame = np.full((180, 320, 3), (96, 95, 20), dtype=np.uint8)
        shoal_frame = np.full((180, 320, 3), (151, 153, 33), dtype=np.uint8)
        day_grass = np.full((180, 320, 3), (95, 145, 95), dtype=np.uint8)
        self.assertEqual(analyze_coastline(grass_frame)["total_water"], 0.0)
        self.assertEqual(analyze_coastline(shoal_frame)["total_water"], 0.0)
        self.assertEqual(analyze_coastline(day_grass)["total_water"], 0.0)

    def test_daytime_turquoise_ocean_detected(self) -> None:
        # Daytime turquoise ocean BGR (142, 133, 45) -> H~93, S~175, V=142, B-G=+9, B-R=+97
        day_sea = np.full((180, 320, 3), (142, 133, 45), dtype=np.uint8)
        res = analyze_coastline(day_sea)
        self.assertGreater(res["total_water"], 0.85)


class PatrolPlannerTests(unittest.TestCase):
    def test_auto_side_lock_and_hug_deep_ocean(self) -> None:
        planner = CoastlinePatrolPlanner()
        # Pure-Pursuit: perspective-aligned left shoreline (slope ~ +0.22) -> yaw_dx == 0
        obs_aligned = CoastlineObservation(
            "auto", 0.65, 0.15, 0.02, 0.35,
            shore_top_x=0.52, shore_bot_x=0.30, target_x=0.50, motion_px=4.0,
        )
        cmd = planner.step(obs_aligned, now=1.0, configured_side="auto")
        self.assertEqual(cmd.state, "patrol")
        self.assertEqual(cmd.keys, frozenset({WindowsInputController.VK_W}))
        self.assertEqual(cmd.yaw_dx, 0)

        # Diagonal shoreline leaning top-left (Screenshot 1) -> turn strongly left (yaw_dx < -30)
        planner_r = CoastlinePatrolPlanner()
        obs_diag_left = CoastlineObservation(
            "right", 0.03, 0.29, 0.61, 0.31,
            shore_top_x=0.28, shore_bot_x=0.48, target_x=0.30, motion_px=4.0,
        )
        cmd_left = planner_r.step(obs_diag_left, now=1.0, configured_side="right")
        self.assertEqual(cmd_left.state, "patrol")
        self.assertLess(cmd_left.yaw_dx, -30)

        # Rocky edge with shrinking right water -> steers seaward (yaw_dx > 30) and never scrapes with VK_D
        obs_rock_edge = CoastlineObservation(
            "right", 0.00, 0.02, 0.40, 0.15,
            shore_top_x=0.48, shore_bot_x=0.74, target_x=0.56, motion_px=4.0,
        )
        cmd_rock = planner_r.step(obs_rock_edge, now=1.05, configured_side="right")
        self.assertEqual(cmd_rock.state, "patrol")
        self.assertEqual(cmd_rock.keys, frozenset({WindowsInputController.VK_W}))
        self.assertGreater(cmd_rock.yaw_dx, 30)

        # Small visible ocean corner (TOT=0.04, Screenshot 2) -> stays in patrol, does NOT stop
        obs_corner = CoastlineObservation(
            "right", 0.00, 0.00, 0.10, 0.04,
            shore_top_x=0.68, shore_bot_x=0.62, target_x=0.57, motion_px=4.0,
        )
        cmd_corner = planner_r.step(obs_corner, now=1.1, configured_side="right")
        self.assertEqual(cmd_corner.state, "patrol")
        self.assertIn(WindowsInputController.VK_W, cmd_corner.keys)

    def test_lost_ocean_stops_forward_and_sweeps(self) -> None:
        planner = CoastlinePatrolPlanner()
        cmd_lost = planner.step(
            CoastlineObservation("left", 0.01, 0.0, 0.0, 0.01, motion_px=0.1),
            now=1.0,
            configured_side="left",
        )
        self.assertEqual(cmd_lost.state, "search_shore")
        self.assertEqual(cmd_lost.keys, frozenset())
        self.assertLessEqual(cmd_lost.yaw_dx, -24)

    def test_avoid_water_and_wave_immune_detour_then_uturn(self) -> None:
        planner = CoastlinePatrolPlanner()
        cmd_avoid = planner.step(
            CoastlineObservation("left", 0.95, 0.92, 0.85, 0.91, motion_px=2.0),
            now=2.0,
            configured_side="left",
        )
        self.assertEqual(cmd_avoid.state, "avoid_water")
        self.assertIn(WindowsInputController.VK_D, cmd_avoid.keys)
        self.assertGreater(cmd_avoid.yaw_dx, 0)

        # Stuck #1: 1 isolated high-motion wave spike must NOT reset stuck timer
        obs_stuck = CoastlineObservation("auto", 0.70, 0.28, 0.05, 0.35, motion_px=0.20)
        obs_spike = CoastlineObservation("auto", 0.70, 0.28, 0.05, 0.35, motion_px=3.50)
        planner2 = CoastlinePatrolPlanner()
        planner2.step(obs_stuck, now=0.0, configured_side="auto", stuck_timeout_seconds=1.5)
        planner2.step(obs_spike, now=0.8, configured_side="auto", stuck_timeout_seconds=1.5)
        cmd_detour = planner2.step(obs_stuck, now=1.6, configured_side="auto", stuck_timeout_seconds=1.5)
        self.assertEqual(cmd_detour.state, "recover")
        self.assertEqual(planner2._recover_mode, "detour")
        self.assertIn(WindowsInputController.VK_S, cmd_detour.keys)
        self.assertIn(WindowsInputController.VK_D, cmd_detour.keys)

        # Detour Phase B: walk inland around pier
        cmd_detour_b = planner2.step(obs_stuck, now=2.5, configured_side="auto", stuck_timeout_seconds=1.5)
        self.assertEqual(cmd_detour_b.state, "recover")
        self.assertIn(WindowsInputController.VK_W, cmd_detour_b.keys)

        # Stuck #2 within 14s without sustained running -> triggers 180-deg u_turn
        planner2.step(obs_stuck, now=5.0, configured_side="auto", stuck_timeout_seconds=1.5)
        cmd_uturn = planner2.step(obs_stuck, now=6.6, configured_side="auto", stuck_timeout_seconds=1.5)
        self.assertEqual(cmd_uturn.state, "recover")
        self.assertEqual(planner2._recover_mode, "u_turn")
        self.assertEqual(planner2._locked_side, "right")
        cmd_uturn_spin = planner2.step(obs_stuck, now=7.4, configured_side="auto", stuck_timeout_seconds=1.5)
        self.assertEqual(cmd_uturn_spin.keys, frozenset())
        self.assertGreaterEqual(abs(cmd_uturn_spin.yaw_dx), 35)

    def test_sustained_running_clears_detour_history(self) -> None:
        planner = CoastlinePatrolPlanner()
        obs_stuck = CoastlineObservation("left", 0.70, 0.28, 0.05, 0.35, motion_px=0.20)
        obs_run = CoastlineObservation("left", 0.70, 0.28, 0.05, 0.35, motion_px=3.00)
        planner.step(obs_stuck, now=0.0, configured_side="left", stuck_timeout_seconds=1.5)
        planner.step(obs_stuck, now=1.6, configured_side="left", stuck_timeout_seconds=1.5)
        self.assertEqual(planner._recover_mode, "detour")
        # Sustained forward running for >= 2.5s clears prior detour history
        for t in (4.5, 5.5, 6.5, 7.2):
            planner.step(obs_run, now=t, configured_side="left", stuck_timeout_seconds=1.5)
        self.assertEqual(len(planner._recent_recoveries), 0)
        # Next stuck triggers detour again, NOT u_turn
        planner.step(obs_stuck, now=8.0, configured_side="left", stuck_timeout_seconds=1.5)
        cmd_next = planner.step(obs_stuck, now=9.6, configured_side="left", stuck_timeout_seconds=1.5)
        self.assertEqual(cmd_next.state, "recover")
        self.assertEqual(planner._recover_mode, "detour")


class MotionTrackerTests(unittest.TestCase):
    def test_sliding_window_distinguishes_running_from_static(self) -> None:
        rng = np.random.default_rng(42)
        base_tex = rng.integers(70, 150, (180, 360), dtype=np.uint8)
        tracker = MotionTracker()

        def make_frame(offset_x: int) -> np.ndarray:
            patch = base_tex[:, offset_x:offset_x + 320]
            return np.stack([patch, patch, patch], axis=2)

        # Warm-up returns >= 1.5
        self.assertGreaterEqual(tracker.update(make_frame(0), now=0.0), 1.5)
        # Translating 10px over 0.5s -> high motion
        mot_run = tracker.update(make_frame(10), now=0.5)
        self.assertGreater(mot_run, 3.0)

        # Yaw active damps pure horizontal shift
        tracker.reset()
        tracker.update(make_frame(0), now=0.0)
        mot_yaw = tracker.update(make_frame(10), now=0.5, yaw_active=True)
        self.assertLess(mot_yaw, 2.5)

        # Oscillating back-and-forth jitter cancels out over 1.5s window (< 2.0)
        tracker.reset()
        tracker.update(make_frame(10), now=0.0)
        tracker.update(make_frame(16), now=0.5)
        tracker.update(make_frame(10), now=1.0)
        mot_osc = tracker.update(make_frame(16), now=1.5)
        self.assertLess(mot_osc, 2.2)

        tracker.reset()
        static_frame = make_frame(0)
        tracker.update(static_frame, now=0.0)
        mot_still = tracker.update(static_frame, now=0.5)
        self.assertLess(mot_still, 0.5)


class PatrolRuntimeSafetyTests(unittest.TestCase):
    def test_preview_only_and_yield_never_send_movement(self) -> None:
        fake_input = mock.Mock(spec=WindowsInputController)
        runtime = PatrolRuntime(fake_input)
        frame = _synthetic_shore_frame("left")

        runtime.configure(enabled=True, allowed=False)
        snap = runtime.update(frame, now=1.0)
        self.assertEqual(snap["state"], "paused")
        fake_input.set_held_keys.assert_not_called()
        fake_input.move_mouse_relative.assert_not_called()
        fake_input.release_movement_inputs.assert_called()

        fake_input.reset_mock()
        runtime.configure(enabled=True, allowed=True)
        snap_yield = runtime.update(frame, now=1.1, yield_reason="检测到上钩")
        self.assertEqual(snap_yield["state"], "paused")
        self.assertEqual(snap_yield["reason"], "检测到上钩")
        fake_input.release_movement_inputs.assert_called()
        fake_input.set_held_keys.assert_not_called()

        fake_input.reset_mock()
        runtime.suspend("失焦")
        runtime.close()
        self.assertGreaterEqual(fake_input.release_movement_inputs.call_count, 2)

    def test_sprint_taps_shift_once_per_run_and_resets_on_yield(self) -> None:
        fake_input = mock.Mock(spec=WindowsInputController)
        fake_input.tap_key.return_value = True
        runtime = PatrolRuntime(fake_input)
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, :] = (95, 115, 145)
        for y in range(180):
            shore_col = max(40, round(185 - 0.65 * y))
            frame[y, :shore_col] = (160, 115, 20)
        runtime.configure(enabled=True, allowed=True, water_side="left", sprint_enabled=True)

        # t=0.0 starts W run (under 0.25s threshold, no Shift tap yet)
        runtime.update(frame, now=0.0)
        fake_input.tap_key.assert_not_called()
        # t=0.30 triggers exactly one VK_SHIFT tap
        runtime.update(frame, now=0.30)
        fake_input.tap_key.assert_called_once_with(
            WindowsInputController.VK_SHIFT, method="sendinput_scan"
        )
        # Continuing at t=0.60 does not re-tap Shift
        runtime.update(frame, now=0.60)
        self.assertEqual(fake_input.tap_key.call_count, 1)

        # Yield resets sprint latch; next run taps Shift again after 0.25s
        runtime.update(frame, now=0.80, yield_reason="检测到上钩")
        runtime.update(frame, now=1.00)
        runtime.update(frame, now=1.30)
        self.assertEqual(fake_input.tap_key.call_count, 2)


class InputControlMovementTests(unittest.TestCase):
    def _make_foreground_controller(self) -> tuple[WindowsInputController, mock.Mock]:
        ctrl = WindowsInputController()
        ctrl._target_hwnd = 12345
        ctrl._target_info = SimpleNamespace(valid=True, hwnd=12345, is_foreground=True)
        fake_user32 = mock.Mock()
        fake_user32.GetForegroundWindow.return_value = 12345
        fake_user32.IsWindow.return_value = 1
        fake_user32.IsIconic.return_value = 0
        fake_user32.MapVirtualKeyW.side_effect = lambda vk, _: vk
        return ctrl, fake_user32

    def test_movement_keys_sprint_yaw_and_emergency_stop(self) -> None:
        ctrl, fake_user32 = self._make_foreground_controller()
        with mock.patch.object(WindowsInputController, "_user32", return_value=fake_user32), \
             mock.patch.object(WindowsInputController, "_send_inputs", return_value=1) as send_mock:
            self.assertTrue(ctrl.set_held_keys({ctrl.VK_W, ctrl.VK_D}, method="sendinput_scan"))
            self.assertEqual(ctrl.held_movement_keys, frozenset({ctrl.VK_W, ctrl.VK_D}))
            self.assertTrue(ctrl.right_down(method="sendinput_scan"))
            self.assertTrue(ctrl.right_button_held)
            self.assertTrue(ctrl.move_mouse_relative(12, 0))
            self.assertGreaterEqual(send_mock.call_count, 4)

            fake_user32.GetForegroundWindow.return_value = 99999
            ctrl.trigger_emergency_stop()
            self.assertTrue(ctrl.emergency_stopped)
            self.assertEqual(ctrl.held_movement_keys, frozenset())
            self.assertFalse(ctrl.right_button_held)

            self.assertFalse(ctrl.key_down(ctrl.VK_W))
            self.assertFalse(ctrl.move_mouse_relative(10, 0))
            self.assertFalse(ctrl.tap_key(ctrl.VK_SHIFT))

    def test_move_mouse_relative_splits_large_yaw_and_tap_key_sends_down_up(self) -> None:
        ctrl, fake_user32 = self._make_foreground_controller()
        sent_dx: list[int] = []
        sent_key_flags: list[tuple[int, int]] = []

        def fake_send(inputs):
            for idx in range(len(inputs)):
                ev = inputs[idx]
                if ev.type == ctrl.INPUT_MOUSE:
                    sent_dx.append(int(ev.mi.dx))
                elif ev.type == ctrl.INPUT_KEYBOARD:
                    sent_key_flags.append((int(ev.ki.wVk), int(ev.ki.dwFlags)))
            return len(inputs)

        with mock.patch.object(WindowsInputController, "_user32", return_value=fake_user32), \
             mock.patch.object(WindowsInputController, "_send_inputs", side_effect=fake_send):
            self.assertTrue(ctrl.move_mouse_relative(120, 0))
            self.assertGreater(len(sent_dx), 1)
            self.assertEqual(sum(sent_dx), 120)

            self.assertTrue(ctrl.tap_key(ctrl.VK_SHIFT, method="sendinput_scan", hold_seconds=0.0))
            self.assertEqual(len(sent_key_flags), 2)
            self.assertEqual(sent_key_flags[0], (ctrl.VK_SHIFT, 0))
            self.assertEqual(sent_key_flags[1], (ctrl.VK_SHIFT, ctrl.KEYEVENTF_KEYUP))


class PatrolConfigAndUiTests(unittest.TestCase):
    def test_patrol_config_defaults_and_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = SimpleNamespace(settings_file=Path(directory) / "settings.json")
            paths.settings_file.write_text(
                json.dumps(
                    {
                        "auto_patrol_enabled": "yes",
                        "patrol_water_side": "invalid_side",
                        "patrol_turn_sensitivity": 99.0,
                        "patrol_stuck_timeout_seconds": 0.1,
                    }
                ),
                encoding="utf-8",
            )
            settings = load_settings(paths)
        self.assertTrue(settings.auto_patrol_enabled)
        self.assertEqual(settings.patrol_water_side, "auto")
        self.assertEqual(settings.patrol_turn_sensitivity, 3.0)
        self.assertEqual(settings.patrol_stuck_timeout_seconds, 1.0)

    def test_ui_patrol_controls_persist_and_emergency_stop(self) -> None:
        app = QApplication.instance() or QApplication([])
        with mock.patch.object(ui, "load_settings", return_value=AppSettings()), \
             mock.patch.object(ui, "save_settings") as save_mock, \
             mock.patch.object(ui.MainWindow, "_start_hotkey_watcher"):
            win = ui.MainWindow()
            win.hotkey_registered = False
            win.show()
            app.processEvents()
            try:
                win.auto_patrol.click()
                self.assertTrue(win.settings.auto_patrol_enabled)
                self.assertTrue(save_mock.called)
                win.emergency_stop()
                self.assertFalse(win.auto_patrol.isChecked())
                self.assertFalse(win.settings.auto_patrol_enabled)
            finally:
                win.close()


class LandmarkAndAutoSideFlipTests(unittest.TestCase):
    def test_cliff_rock_two_frame_confirmation_triggers_uturn_and_cooldown(self) -> None:
        planner = CoastlinePatrolPlanner()
        cliff = LandmarkDetection("cliff_rock", 0.25, 0.08, 0.85, 0.45, 0.88)
        obs_cliff = CoastlineObservation(
            "auto", 0.65, 0.10, 0.02, 0.28,
            shore_top_x=0.45, shore_bot_x=0.32, target_x=0.44, motion_px=5.0,
            landmarks=(cliff,),
        )
        # Frame 1: still patrol (needs 2 consecutive frames)
        cmd1 = planner.step(obs_cliff, now=1.0, configured_side="auto")
        self.assertEqual(cmd1.state, "patrol")
        self.assertEqual(planner._locked_side, "left")

        # Frame 2: triggers cliff_uturn and flips side from left -> right
        cmd2 = planner.step(obs_cliff, now=1.2, configured_side="auto")
        self.assertEqual(cmd2.state, "recover")
        self.assertEqual(planner._recover_mode, "cliff_uturn")
        self.assertEqual(planner._locked_side, "right")
        self.assertIn(WindowsInputController.VK_S, cmd2.keys)

        # Mid-turn (elapsed=1.0s): 180-deg yaw spin
        cmd_spin = planner.step(obs_cliff, now=2.2, configured_side="auto")
        self.assertEqual(cmd_spin.keys, frozenset())
        self.assertGreaterEqual(abs(cmd_spin.yaw_dx), 150)

        # Exit phase (elapsed=2.1s): walk forward
        cmd_fwd = planner.step(obs_cliff, now=3.3, configured_side="auto")
        self.assertEqual(cmd_fwd.keys, frozenset({WindowsInputController.VK_W}))

        # Cooldown active right after finish (t=4.0 < 1.2 + 7.5), now sea is on right after 180° U-turn
        obs_after = CoastlineObservation(
            "auto", 0.02, 0.10, 0.65, 0.28,
            shore_top_x=0.55, shore_bot_x=0.68, target_x=0.56, motion_px=5.0,
            landmarks=(cliff,),
        )
        planner.step(obs_after, now=4.0, configured_side="auto")
        cmd_cd = planner.step(obs_after, now=4.2, configured_side="auto")
        self.assertEqual(cmd_cd.state, "patrol")

    def test_pier_two_frame_confirmation_triggers_bypass_and_keeps_side(self) -> None:
        planner = CoastlinePatrolPlanner()
        pier = LandmarkDetection("pier", 0.18, 0.02, 0.88, 0.48, 0.85)
        obs_pier = CoastlineObservation(
            "auto", 0.02, 0.12, 0.62, 0.25,
            shore_top_x=0.58, shore_bot_x=0.72, target_x=0.59, motion_px=5.0,
            landmarks=(pier,),
        )
        planner.step(obs_pier, now=1.0, configured_side="auto")
        cmd_start = planner.step(obs_pier, now=1.2, configured_side="auto", sprint_enabled=True)
        self.assertEqual(cmd_start.state, "recover")
        self.assertEqual(planner._recover_mode, "pier_bypass")
        self.assertEqual(planner._locked_side, "right")
        # Phase 1: pure inland sidestep (no VK_W) + negative yaw
        self.assertEqual(cmd_start.keys, frozenset({WindowsInputController.VK_A}))
        self.assertLess(cmd_start.yaw_dx, -30)

        # Phase 2 (elapsed=1.0s): diagonal W+A around ramp
        cmd_diag = planner.step(obs_pier, now=2.2, configured_side="auto", sprint_enabled=True)
        self.assertEqual(cmd_diag.keys, frozenset({WindowsInputController.VK_W, WindowsInputController.VK_A}))

        # Phase 3: straight pass along beach without sprint (elapsed=1.8s)
        cmd_mid = planner.step(obs_pier, now=3.0, configured_side="auto", sprint_enabled=True)
        self.assertEqual(cmd_mid.keys, frozenset({WindowsInputController.VK_W}))
        self.assertFalse(cmd_mid.sprint)

        # Phase 4: rejoin sea with W+D + seaward yaw when sea not yet re-acquired (elapsed=2.8s)
        obs_pier_rejoin = CoastlineObservation(
            "auto", 0.02, 0.05, 0.12, 0.08,
            shore_top_x=None, shore_bot_x=None, target_x=None, motion_px=5.0,
        )
        cmd_rejoin = planner.step(obs_pier_rejoin, now=4.0, configured_side="auto", sprint_enabled=True)
        self.assertEqual(cmd_rejoin.keys, frozenset({WindowsInputController.VK_W, WindowsInputController.VK_D}))
        self.assertGreater(cmd_rejoin.yaw_dx, 50)

        # Early exit: if sea is already re-acquired at elapsed>=2.45s, immediately resumes normal patrol
        cmd_early = planner.step(obs_pier, now=4.1, configured_side="auto", sprint_enabled=True)
        self.assertEqual(cmd_early.state, "patrol")

    def test_close_pier_triggers_backout_escape_even_during_normal_cooldown(self) -> None:
        planner = CoastlinePatrolPlanner()
        # Two split boxes like media_1796446384646_697f8d73.jpg (right box reaches y2=0.85)
        ramp_box = LandmarkDetection("pier", 0.01, 0.25, 0.49, 0.62, 0.80)
        deck_box = LandmarkDetection("pier", 0.50, 0.16, 0.99, 0.85, 0.72)
        obs_close = CoastlineObservation(
            "right", 0.14, 0.04, 0.07, 0.09,
            shore_top_x=0.22, shore_bot_x=0.63, target_x=0.35, motion_px=5.0,
            landmarks=(ramp_box, deck_box),
        )
        planner.step(obs_close, now=1.0, configured_side="right")
        cmd_esc = planner.step(obs_close, now=1.2, configured_side="right", sprint_enabled=True)
        self.assertEqual(cmd_esc.state, "recover")
        self.assertEqual(planner._recover_mode, "pier_escape")
        # Phase 1a (elapsed<0.65): back-out S+A
        self.assertEqual(cmd_esc.keys, frozenset({WindowsInputController.VK_S, WindowsInputController.VK_A}))
        # Phase 1b (elapsed=0.8s): still backing out S+A while turning inland away from ramp
        cmd_back_turn = planner.step(obs_close, now=2.0, configured_side="right", sprint_enabled=True)
        self.assertEqual(cmd_back_turn.keys, frozenset({WindowsInputController.VK_S, WindowsInputController.VK_A}))
        self.assertLess(cmd_back_turn.yaw_dx, -30)

        # Persistent close pier (y2 >= 0.62) re-triggers after recover_until + 0.50 (5.15 + 0.50 = 5.65)
        planner.step(obs_close, now=5.7, configured_side="right")
        cmd_retrigger = planner.step(obs_close, now=5.9, configured_side="right")
        self.assertEqual(cmd_retrigger.state, "recover")
        self.assertEqual(planner._recover_mode, "pier_escape")

    def test_concave_bay_corner_turns_away_from_water_proactively(self) -> None:
        planner = CoastlinePatrolPlanner()
        # Left-sea concave corner (Images 1 & 2): shoreline curves right (shore_top_x > 0.55)
        obs_corner = CoastlineObservation(
            "left", 0.62, 0.30, 0.00, 0.32,
            shore_top_x=0.60, shore_bot_x=0.14, target_x=0.48, motion_px=3.5,
        )
        cmd = planner.step(obs_corner, now=1.0, configured_side="left")
        self.assertEqual(cmd.state, "patrol")
        self.assertGreater(cmd.yaw_dx, 30)
        self.assertIn(WindowsInputController.VK_D, cmd.keys)

    def test_locked_side_never_flips_on_opposite_water_and_realigns_camera(self) -> None:
        planner = CoastlinePatrolPlanner()
        planner._locked_side = "right"
        obs_left_only = CoastlineObservation(
            "auto", 0.18, 0.0, 0.0, 0.08,
            shore_top_x=0.22, shore_bot_x=0.14, target_x=0.24, motion_px=5.0,
        )
        for i in range(5):
            cmd = planner.step(obs_left_only, now=1.0 + i * 0.1, configured_side="auto")
            self.assertEqual(planner._locked_side, "right")
            self.assertEqual(cmd.state, "realign_side")
            self.assertEqual(cmd.keys, frozenset())
            self.assertLess(cmd.yaw_dx, -100)

        # Once camera rotates sea back onto right side, exits realign_side into patrol
        obs_right_ok = CoastlineObservation(
            "auto", 0.02, 0.05, 0.35, 0.22,
            shore_top_x=0.58, shore_bot_x=0.78, target_x=0.58, motion_px=5.0,
        )
        cmd_ok = planner.step(obs_right_ok, now=2.0, configured_side="auto")
        self.assertEqual(planner._locked_side, "right")
        self.assertEqual(cmd_ok.state, "patrol")

    def test_search_shore_lifts_pitch_and_walks_forward_when_lost_inland(self) -> None:
        planner = CoastlinePatrolPlanner()
        planner._locked_side = "left"
        obs_lost = CoastlineObservation("auto", 0.0, 0.0, 0.0, 0.0, motion_px=2.0)

        # Initial search: lifts camera pitch up (pitch_dy < 0) and spins
        cmd0 = planner.step(obs_lost, now=1.0, configured_side="auto")
        self.assertEqual(cmd0.state, "search_shore")
        self.assertLess(cmd0.pitch_dy, 0)
        self.assertEqual(cmd0.keys, frozenset())

        # After 1.5s without finding sea: walks forward (VK_W) toward coastline
        cmd_walk = planner.step(obs_lost, now=2.6, configured_side="auto")
        self.assertEqual(cmd_walk.state, "search_shore")
        self.assertEqual(cmd_walk.keys, frozenset({WindowsInputController.VK_W}))

        # Once water is visible again, gently restores pitch downward (pitch_dy > 0)
        obs_found = CoastlineObservation(
            "auto", 0.50, 0.10, 0.02, 0.25,
            shore_top_x=0.52, shore_bot_x=0.30, target_x=0.50, motion_px=4.0,
        )
        cmd_restore = planner.step(obs_found, now=3.0, configured_side="auto")
        self.assertEqual(cmd_restore.state, "patrol")
        self.assertGreater(cmd_restore.pitch_dy, 0)

    def test_onnx_detect_multiclass_returns_all_classes(self) -> None:
        det = OnnxBiteDetector(Path("dummy.onnx"), confidence=0.40, image_size=512, use_cuda=False)
        det.input_name = "images"
        det.input_shape = (1, 3, 512, 512)
        # Prediction shape (1, 6, 10): 10 anchors, class 0 (pier) and class 1 (cliff_rock)
        pred = np.zeros((1, 6, 10), dtype=np.float32)
        pred[0, :, 0] = [256.0, 200.0, 120.0, 80.0, 0.85, 0.05]
        pred[0, :, 1] = [180.0, 160.0, 140.0, 90.0, 0.04, 0.90]
        fake_session = mock.Mock()
        fake_session.run.return_value = [pred]
        det.session = fake_session
        frame = np.zeros((512, 512, 3), dtype=np.uint8)
        results = det.detect_multiclass(frame)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0], 1)
        self.assertAlmostEqual(results[0][5], 0.90, places=2)
        self.assertEqual(results[1][0], 0)
        self.assertAlmostEqual(results[1][5], 0.85, places=2)


if __name__ == "__main__":
    unittest.main()
