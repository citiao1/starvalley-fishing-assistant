import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from unittest import TestCase, mock
from PySide6.QtWidgets import QApplication, QCheckBox
from fishing_assistant import ui
from fishing_assistant.config import AppSettings


class LauncherTests(TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        for target, kwargs in (("save_settings", {}), ("load_settings", {"return_value": AppSettings()})):
            patcher = mock.patch.object(ui, target, **kwargs)
            result = patcher.start()
            self.addCleanup(patcher.stop)
            if target == "save_settings":
                self.save = result
        with mock.patch.object(ui.MainWindow, "_start_hotkey_watcher"):
            self.window = ui.MainWindow()
        self.window.hotkey_registered = False
        self.window.show()
        self.app.processEvents()
        self.addCleanup(self.window.close)

    def test_home_shortcut_persists_once_and_reflects_monitor_change(self):
        home = self.window.pages.widget(0)
        shortcut = next(c for c in home.findChildren(QCheckBox) if c.text() == "显示实时预览")
        self.save.reset_mock()
        shortcut.click()
        self.assertTrue(self.window.preview_enabled.isChecked())
        self.assertTrue(self.window.settings.preview_enabled)
        self.save.assert_called_once()
        self.assertTrue(self.window.save_state.text().startswith("已保存"))
        self.window.nav_buttons[1].click()
        self.window.preview_enabled.click()
        self.assertFalse(shortcut.isChecked())

    def test_saving_other_settings_preserves_feed_interval_values(self):
        self.assertEqual(self.window.feed_min_interval.value(), 0.80)
        self.assertEqual(self.window.feed_retry_interval.value(), 0.75)
        self.window.preview_enabled.click()
        saved = self.save.call_args.args[1]
        self.assertEqual(saved.feed_min_interval_seconds, 0.80)
        self.assertEqual(saved.feed_retry_interval_seconds, 0.75)

    def test_navigation_and_small_settings_layout(self):
        self.window.resize(900, 600)
        self.window.nav_buttons[3].click()
        self.window.sections.button(2).click()
        self.app.processEvents()
        self.assertEqual(self.window.setting_stack.currentIndex(), 2)
        self.assertTrue(self.window.emergency_button.isVisible())
        self.assertFalse(self.window.settings_links.isVisible())
        self.assertTrue(self.window.test_z_button.isVisible())
        self.assertFalse(self.window.test_z_button.isEnabled())
        for i, name in enumerate(("首页", "实时监测", "诊断日志", "助手设置")):
            button = self.window.nav_buttons[i]
            self.assertEqual(button.accessibleName(), name)
            button.click()
            self.assertEqual(self.window.pages.currentIndex(), i)
            self.assertTrue(button.isChecked())

    def test_cpu_switch_and_missing_device_keep_saved_ordinal(self):
        self.window.devices.directml_aliases = {}
        self.window.devices.directml = {0: "集成显卡", 3: "独立显卡"}
        self.window.devices.available = {"DmlExecutionProvider", "CPUExecutionProvider"}
        self.window._populate_onnx(3)
        self.window._settings_changed()
        self.window.onnx_provider.setCurrentIndex(self.window.onnx_provider.findData("cpu"))
        self.assertFalse(self.window.onnx_device_id.isEnabled())
        self.assertEqual(self.window.settings.onnx_device_id, 3)
        self.window.onnx_provider.setCurrentIndex(self.window.onnx_provider.findData("directml"))
        self.assertEqual(self.window.onnx_device_id.currentText(), "独立显卡")
        self.window._populate_onnx(6)
        self.assertIn("未检测", self.window.onnx_device_id.currentText())
        self.assertEqual(self.window._read_settings().onnx_device_id, 6)

    def test_rail_reverses_and_pages_settle_after_repeated_clicks(self):
        from fishing_assistant.launcher_widgets import PressRipple
        with mock.patch.object(ui, "animations_enabled", return_value=True):
            self.window.menu_toggle.click()
            self.window.rail_motion.setCurrentTime(60)
            self.assertGreater(self.window.rail.width(), 72)
            self.assertLess(self.window.rail.width(), 166)
            self.window.menu_toggle.click()
            self.window.rail_motion.setCurrentTime(self.window.rail_motion.duration())
            self.assertEqual(self.window.rail.width(), 72)
        with mock.patch("fishing_assistant.launcher_widgets.animations_enabled", return_value=True):
            for index in (2, 1, 3):
                self.window.nav_buttons[index].click()
                slide = self.window.pages.slide
                slide.setCurrentTime(30)
            slide.setCurrentTime(slide.duration())
            self.assertEqual(self.window.pages.currentWidget().pos().x(), 0)
            glow = self.window.nav_buttons[3].findChild(PressRipple)
            self.assertTrue(glow.isVisible())
            glow.fade.setCurrentTime(glow.fade.duration())
            self.assertFalse(glow.isVisible())

    def test_frameless_window_controls(self):
        from PySide6.QtCore import Qt
        self.assertTrue(self.window.windowFlags() & Qt.WindowType.FramelessWindowHint)
        self.window.maximize_button.click()
        self.assertTrue(self.window.isMaximized())
        self.window.maximize_button.click()
        self.assertFalse(self.window.isMaximized())

    def test_pages_follow_navigation_axis(self):
        from PySide6.QtCore import QPoint
        with mock.patch("fishing_assistant.launcher_widgets.animations_enabled", return_value=True):
            for target, offset in ((3, 20), (0, -20), (3, 20)):
                self.window.nav_buttons[target].click()
                self.assertEqual(self.window.pages.slide.startValue(), QPoint(0, offset))
            self.window.sections.button(1).click()
            self.assertEqual(self.window.setting_stack.slide.startValue(), QPoint(20, 0))

    def test_indirect_display_aliases_and_two_physical_cards(self):
        from fishing_assistant.device_names import _directml_choices
        entries = [(0, "Intel", 10, False), (1, "NVIDIA", 20, False),
                   (2, "NVIDIA", 20, True), (3, "NVIDIA", 20, True)]
        aliases = {}
        self.assertEqual(_directml_choices(entries, aliases), {0: "Intel", 1: "NVIDIA"})
        self.assertEqual(aliases, {2: 1, 3: 1})
        entries.append((5, "NVIDIA", 20, False))
        aliases = {}
        self.assertEqual(set(_directml_choices(entries, aliases)), {0, 1, 5})
        self.assertFalse(aliases)

    def test_rounded_frame_restores_after_maximizing(self):
        from PySide6.QtCore import QPoint
        w = self.window
        self.assertFalse(w.mask().contains(QPoint(0, 0)))
        self.assertTrue(w.mask().contains(QPoint(20, 20)))
        w.showMaximized()
        self.app.processEvents()
        self.assertFalse(w.outline.isVisible())
        w.showNormal()
        self.app.processEvents()
        self.assertTrue(w.outline.isVisible())
        self.assertEqual(w.outline.size(), w.canvas.size())

    def test_existing_indirect_choice_selects_matching_hardware(self):
        w = self.window
        w.devices.directml = {1: "RTX 4060"}
        w.devices.directml_aliases = {2: 1, 3: 1}
        w.devices.available = {"DmlExecutionProvider"}
        w._populate_onnx(3)
        self.assertEqual(w.onnx_device_id.count(), 1)
        self.assertEqual(w.onnx_device_id.currentText(), "RTX 4060")
        self.assertEqual(w._read_settings().onnx_device_id, 1)

    def test_button_ripple_uses_pointer_and_keyboard_center(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from fishing_assistant.launcher_widgets import PressRipple
        button = self.window.nav_buttons[0]
        ripple = button.findChild(PressRipple)
        point = QPoint(8, 14)
        with mock.patch("fishing_assistant.launcher_widgets.animations_enabled", return_value=True):
            QTest.mousePress(button, Qt.LeftButton, pos=point)
            self.assertEqual(ripple.origin.toPoint(), point)
            ripple.expand.setCurrentTime(85)
            self.assertGreater(ripple.progress, 0)
            self.assertLess(ripple.progress, 1)
            QTest.mouseRelease(button, Qt.LeftButton, pos=point)
            ripple.fade.setCurrentTime(ripple.fade.duration())
            self.assertFalse(ripple.isVisible())
            QTest.keyPress(button, Qt.Key_Space)
            self.assertEqual(ripple.origin.toPoint(), button.rect().center())
            QTest.keyRelease(button, Qt.Key_Space)

    def test_numeric_arrows_step_once_and_clip_ripple_to_clicked_arrow(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QStyle, QStyleOptionSpinBox
        from fishing_assistant.launcher_widgets import PressRipple
        self.window._navigate(3)
        self.app.processEvents()
        for control in (self.window.capture_buffer, self.window.capture_fps):
            ripple = control.findChild(PressRipple)
            before = control.value()
            for part, expected in ((QStyle.SC_SpinBoxUp, before + control.singleStep()),
                                   (QStyle.SC_SpinBoxDown, before)):
                option = QStyleOptionSpinBox()
                control.initStyleOption(option)
                area = control.style().subControlRect(QStyle.CC_SpinBox, option, part, control)
                with mock.patch("fishing_assistant.launcher_widgets.animations_enabled", return_value=True):
                    QTest.mouseClick(control, Qt.LeftButton, pos=area.center())
                    self.assertEqual(control.value(), expected)
                    self.assertTrue(ripple.isVisible())
                    self.assertEqual(ripple.geometry(), area)
                    ripple.fade.setCurrentTime(ripple.fade.duration())
                    self.assertFalse(ripple.isVisible())

    def test_switch_animates_from_current_position_and_respects_reduced_motion(self):
        from fishing_assistant.launcher_theme import Switch
        switch = self.window.pages.widget(0).findChildren(Switch)[0]
        initial = switch.isChecked()
        with mock.patch("fishing_assistant.launcher_theme.animations_enabled", return_value=True):
            switch.click()
            self.assertEqual(switch.position, float(initial))
            switch.travel.setCurrentTime(55)
            middle = switch.position
            self.assertTrue(0 < middle < 1)
            switch.click()
            self.assertEqual(switch.travel.startValue(), middle)
            switch.travel.setCurrentTime(switch.travel.duration())
            self.assertEqual(switch.position, float(initial))
        with mock.patch("fishing_assistant.launcher_theme.animations_enabled", return_value=False):
            switch.click()
            self.assertEqual(switch.position, float(not initial))

    def test_native_corners_discard_old_fallback_mask(self):
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QRegion
        w = self.window
        w.setMask(QRegion(QRect(0, 0, 400, 250)))
        w.outline.native_rounding = True
        w.outline.sync()
        self.assertTrue(w.mask().isEmpty())
        w.showMaximized()
        self.app.processEvents()
        self.assertTrue(w.mask().isEmpty())
        self.assertFalse(w.outline.isVisible())
        w.showNormal()
        self.app.processEvents()
        self.assertTrue(w.mask().isEmpty())
        self.assertTrue(w.outline.isVisible())

    def test_dpi_font_policy_and_button_weight(self):
        from PySide6.QtGui import QFont
        font = ui.interface_font()
        self.assertTrue(font.styleStrategy() & QFont.StyleStrategy.PreferAntialias)
        button = next(b for b in self.window.findChildren(ui.QPushButton) if b.text() == "调整参数")
        self.assertEqual(button.font().weight(), QFont.Weight.Normal)
        self.assertEqual(button.font().pixelSize(), 15)

    def test_motion_clock_keeps_duration_on_restart_and_stops_when_idle(self):
        from PySide6.QtCore import QAbstractAnimation
        from fishing_assistant.launcher_widgets import play_animation, tween
        w = self.window
        observed = []
        animation = tween(w, 250, 0., 1., observed.append)
        finished = mock.Mock()
        animation.finished.connect(finished)
        with mock.patch("fishing_assistant.launcher_widgets.perf_counter_ns") as now:
            now.return_value = 1_000_000_000
            play_animation(animation, w)
            clock = w._motion_clock
            now.return_value += 80_000_000
            clock._tick()
            self.assertEqual(animation.currentTime(), 80)
            play_animation(animation, w)
            now.return_value += 5_000_000
            clock._tick()
            self.assertEqual(animation.currentTime(), 5)
            now.return_value += 300_000_000
            clock.timer.stop()  # A single-shot timer is inactive inside its timeout.
            clock._tick()
            self.assertEqual(animation.state(), QAbstractAnimation.State.Stopped)
            self.assertEqual(observed[-1], 1.)
            finished.assert_called_once()
            self.assertFalse(clock.active)
            self.assertFalse(clock.timer.isActive())

    def test_motion_clock_reads_current_screen_rate(self):
        from fishing_assistant.launcher_widgets import FrameClock
        clock = FrameClock(self.window)
        with mock.patch.object(self.window, "screen") as screen:
            for hz in (59.94, 144, 180, 240, 360):
                screen.return_value.refreshRate.return_value = hz
                self.assertEqual(clock._period(), round(1_000_000_000 / hz))
