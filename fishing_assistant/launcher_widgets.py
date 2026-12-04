"""Window chrome and short, interruptible transitions for the launcher."""
import ctypes
import math
from ctypes import wintypes
from time import perf_counter_ns

from shiboken6 import isValid

from PySide6.QtCore import QAbstractAnimation, QObject, QTimer, QEvent, QEasingCurve, QPoint, QPointF, QRectF, QPropertyAnimation, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QRegion
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QLabel, QPushButton,
                               QStackedWidget, QStyle, QStyleOptionSpinBox, QWidget)


def animations_enabled():
    enabled = wintypes.BOOL(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0)
    return bool(enabled.value)


class FrameClock(QObject):
    """Advance active GUI animations together on the host screen's frame cadence."""
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.active = {}
        self.deadline = 0
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)

    def _period(self):
        screen = self.window.screen()
        hz = screen.refreshRate() if screen is not None else 0
        return round(1_000_000_000 / (hz if hz > 0 else 60))

    def _arm(self):
        delay_ms = round((self.deadline - perf_counter_ns()) / 1_000_000)
        self.timer.start(max(1, delay_ms))

    def play(self, animation):
        animation.stop()
        animation.start()
        if animation.state() != QAbstractAnimation.State.Running:
            return
        # Keep Qt's interpolation, easing and finished signals, but detach from
        # its default animation timer. setCurrentTime() also works while paused.
        animation.pause()
        start = perf_counter_ns()
        self.active[animation] = start
        if not self.deadline:
            self.deadline = start + self._period()
            self._arm()

    def _tick(self):
        now = perf_counter_ns()
        for animation, start in tuple(self.active.items()):
            if self.active.get(animation) != start:
                continue
            if isValid(animation) and animation.state() == QAbstractAnimation.State.Paused:
                animation.setCurrentTime(min(animation.duration(), (now - start) // 1_000_000))
            if (not isValid(animation) or animation.state() != QAbstractAnimation.State.Paused):
                if self.active.get(animation) == start:
                    del self.active[animation]
        if not self.active:
            self.deadline = 0
            return
        # Keep fractional frame intervals across ticks and skip overdue frames.
        period = self._period()
        elapsed = max(0, perf_counter_ns() - self.deadline)
        self.deadline += (elapsed // period + 1) * period
        self._arm()


def play_animation(animation, owner):
    window = owner.window()
    clock = getattr(window, "_motion_clock", None)
    if clock is None:
        window._motion_clock = clock = FrameClock(window)
    clock.play(animation)


def tween(parent, duration, start, end, apply):
    animation = QVariantAnimation(parent)
    animation.setDuration(duration)
    animation.setEasingCurve(QEasingCurve.Type.OutCubic)
    animation.setStartValue(start)
    animation.setEndValue(end)
    animation.valueChanged.connect(apply)
    return animation


class NavButton(QPushButton):
    """Clip the caption at the rail edge; the icon stays put during expansion."""
    def __init__(self, symbol, caption, height):
        super().__init__()
        self.setObjectName("nav")
        self.setFixedHeight(height)
        mark = QLabel(self)
        mark.setPixmap(symbol.pixmap(22, 22))
        mark.setGeometry(16, (height - 22) // 2, 22, 22)
        title = QLabel(caption, self)
        title.setGeometry(56, 0, 90, height)
        for child in (mark, title):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


class PageStack(QStackedWidget):
    def __init__(self, orientation=Qt.Orientation.Horizontal):
        super().__init__()
        self.slide = None
        self.orientation = orientation

    def setCurrentIndex(self, index):
        previous = self.currentIndex()
        if index == previous:
            return
        if self.slide:
            old_page = self.slide.targetObject()
            self.slide.stop()
            if old_page:
                old_page.move(0, 0)
            self.slide.deleteLater()
            self.slide = None
        super().setCurrentIndex(index)
        if previous < 0 or not self.isVisible() or not animations_enabled():
            return
        page = self.currentWidget()
        self.slide = QPropertyAnimation(page, b"pos", self)
        self.slide.setDuration(250)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        offset = 20 if index > previous else -20
        start = QPoint(0, offset) if self.orientation == Qt.Orientation.Vertical else QPoint(offset, 0)
        self.slide.setStartValue(start)
        self.slide.setEndValue(QPoint(0, 0))
        play_animation(self.slide, self)


def rounded_region(rect, radius):
    path = QPainterPath()
    path.addRoundedRect(QRectF(rect), radius, radius)
    return QRegion(path.toFillPolygon().toPolygon())


class ComboBox(QComboBox):
    """Animate the native list while keeping Qt's selection and dismissal behavior."""
    def __init__(self):
        super().__init__()
        self.motion = None
        self.showing = False

    def showPopup(self):
        super().showPopup()
        popup = self.view().window()
        self.showing = popup.isVisible()
        if self.showing and popup is not self.window():
            popup.setMask(rounded_region(popup.rect(), 8))
        if not self.showing or not animations_enabled():
            return
        if self.motion:
            self.motion.stop()
            self.motion.deleteLater()
        self.motion = tween(self, 185, .6, 1., popup.setWindowOpacity)
        popup.setWindowOpacity(.6)
        play_animation(self.motion, self)

    def hidePopup(self):
        popup = self.view().window()
        if self.motion:
            self.motion.stop()
        if self.showing and popup.isVisible() and animations_enabled() and self.isVisible():
            ghost = QLabel(self.window(), Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint
                           | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
            ghost.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            ghost.setPixmap(popup.grab())
            ghost.setGeometry(popup.geometry())
            ghost.setMask(popup.mask())
            motion = tween(ghost, 125, popup.windowOpacity(), 0., ghost.setWindowOpacity)
            ghost.setWindowOpacity(popup.windowOpacity())
            ghost.show()
            motion.finished.connect(ghost.deleteLater)
            play_animation(motion, self)
        self.showing = False
        super().hidePopup()
        if popup is not self.window():
            popup.setWindowOpacity(1.)


class DeviceBox(ComboBox):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(90)
        self.setMinimumContentsLength(8)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.currentTextChanged.connect(self.setToolTip)

    def populate(self, names, selected, missing):
        blocked = self.blockSignals(True)
        self.clear()
        for ordinal, name in names.items():
            self.addItem(name, ordinal)
        if selected not in names:
            self.addItem(f"{missing}（原编号 {selected}）", selected)
        self.setCurrentIndex(self.findData(selected))
        self.setToolTip(self.currentText())
        self.blockSignals(blocked)

    def showPopup(self):
        self.view().setMinimumWidth(max(self.width(), self.view().sizeHintForColumn(0) + 40))
        super().showPopup()


class WindowOutline(QWidget):
    """Follow the actual window edge; maximized windows meet the work area flush."""
    radius = 8

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.native_rounding = None

    def enable_corners(self):
        self.native_rounding = False
        if QApplication.platformName() == "windows":
            preference = ctypes.c_int(2)  # DWMWCP_ROUND
            hwnd = wintypes.HWND(int(self.window().winId()))
            self.native_rounding = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 33, ctypes.byref(preference), ctypes.sizeof(preference)) == 0
        self.sync()

    def sync(self):
        window = self.window()
        self.setGeometry(self.parentWidget().rect())
        rounded = not (window.isMaximized() or window.isFullScreen())
        # Qt may send resize events before the HWND's DWM preference is known.
        # A region installed then would otherwise clip future maximized paints.
        if not rounded or self.native_rounding is True:
            if not window.mask().isEmpty():
                window.clearMask()
        elif self.native_rounding is False:
            window.setMask(rounded_region(window.rect(), self.radius))
        self.setVisible(rounded)
        self.raise_()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(148, 190, 211, 88), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), self.radius, self.radius)


class TitleBar(QWidget):
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().windowHandle().startSystemMove()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().toggle_maximized()
            event.accept()


def enable_native_resize(hwnd):
    # Qt removes WS_THICKFRAME from frameless windows. Hit testing alone then
    # changes the cursor, but DefWindowProc cannot enter a sizing loop.
    user = ctypes.windll.user32
    handle = wintypes.HWND(hwnd)
    style = user.GetWindowLongW(handle, -16)
    if style & 0x00040000:  # WS_THICKFRAME
        return
    user.SetWindowLongW(handle, -16, style | 0x00040000)
    user.SetWindowPos(handle, None, 0, 0, 0, 0, 0x0037)  # FRAMECHANGED, keep placement/activation


def resize_hit(msg):
    rect = wintypes.RECT()
    user = ctypes.windll.user32
    hwnd = wintypes.HWND(msg.hWnd)
    if not user.GetWindowRect(hwnd, ctypes.byref(rect)):
        return 0
    x = ctypes.c_short(msg.lParam & 0xffff).value
    y = ctypes.c_short((msg.lParam >> 16) & 0xffff).value
    dpi = user.GetDpiForWindow(hwnd) or 96
    border = round(dpi / 96 * 8)
    corner = round(dpi / 96 * 16)
    left, right = x < rect.left + border, x >= rect.right - border
    top, bottom = y < rect.top + border, y >= rect.bottom - border
    if (top or left) and x < rect.left + corner and y < rect.top + corner:
        return 13
    if (top or right) and x >= rect.right - corner and y < rect.top + corner:
        return 14
    if (bottom or left) and x < rect.left + corner and y >= rect.bottom - corner:
        return 16
    if (bottom or right) and x >= rect.right - corner and y >= rect.bottom - corner:
        return 17
    if top:
        return 12
    if bottom:
        return 15
    return 10 if left else 11 if right else 0


class PressRipple(QWidget):
    """A clipped ripple above the native control. Input stays with the control."""
    def __init__(self, control):
        super().__init__(control)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.origin = QPointF()
        self.pointer = None
        self.reach = 0.
        self.progress = 0.
        self.opacity = 1.
        self.expand = tween(self, 320, 0., 1., self._set_progress)
        self.fade = tween(self, 350, 1., 0., self._set_opacity)
        self.fade.setEasingCurve(QEasingCurve.Type.InQuad)
        self.fade.finished.connect(self.hide)
        self.hide()
        control.installEventFilter(self)
        if isinstance(control, QPushButton):
            control.pressed.connect(self._button_press)
            control.released.connect(self.release)

    def _set_progress(self, value):
        self.progress = value
        self.update()

    def _set_opacity(self, value):
        self.opacity = value
        self.update()

    def _begin(self, area, point):
        self.expand.stop()
        self.fade.stop()
        self.setGeometry(area)
        self.origin = QPointF(point - area.topLeft())
        self.reach = math.hypot(max(self.origin.x(), self.width() - self.origin.x()),
                                max(self.origin.y(), self.height() - self.origin.y()))
        self._set_opacity(1.)
        self._set_progress(0.)
        self.raise_()
        self.show()
        if animations_enabled():
            play_animation(self.expand, self)
        else:
            self._set_progress(1.)

    def _button_press(self):
        area = self.parentWidget().rect()
        self._begin(area, self.pointer if self.pointer is not None else area.center())
        self.pointer = None

    def release(self):
        if animations_enabled():
            play_animation(self.fade, self)
        else:
            self.hide()

    def eventFilter(self, control, event):
        kind = event.type()
        if kind in (QEvent.Type.Hide, QEvent.Type.UngrabMouse):
            self.pointer = None
            if kind == QEvent.Type.Hide:
                self.expand.stop()
                self.fade.stop()
                self.hide()
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            if event.button() == Qt.MouseButton.LeftButton and control.isEnabled():
                point = event.position().toPoint()
                if isinstance(control, QPushButton):
                    self.pointer = point
                elif isinstance(control, QAbstractSpinBox):
                    self._spin_press(control, point=point)
        elif isinstance(control, QAbstractSpinBox):
            if kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton and self.isVisible():
                self.release()
            elif kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                if kind == QEvent.Type.KeyPress:
                    self._spin_press(control, up=event.key() == Qt.Key.Key_Up)
                elif self.isVisible():
                    self.release()
        return False

    def _spin_press(self, control, point=None, up=True):
        option = QStyleOptionSpinBox()
        control.initStyleOption(option)
        style = control.style()
        cc = QStyle.ComplexControl.CC_SpinBox
        sc = QStyle.SubControl
        step = QAbstractSpinBox.StepEnabledFlag
        if point is None:
            part = sc.SC_SpinBoxUp if up else sc.SC_SpinBoxDown
        else:
            part = style.hitTestComplexControl(cc, option, point, control)
        if part not in (sc.SC_SpinBoxUp, sc.SC_SpinBoxDown):
            return
        enabled = step.StepUpEnabled if part == sc.SC_SpinBoxUp else step.StepDownEnabled
        if not option.stepEnabled & enabled:
            return
        area = style.subControlRect(cc, option, part, control)
        self._begin(area, area.center() if point is None else point)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        control = self.parentWidget()
        corner = 3 if isinstance(control, QAbstractSpinBox) else 7
        if control.objectName() == "primary":
            corner = 22
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), corner, corner)
        painter.setClipPath(path)
        painter.setOpacity(self.opacity)
        radius = 3. + self.progress * self.reach
        painter.setPen(QPen(QColor(186, 237, 251, 100), 1.2))
        painter.setBrush(QColor(158, 220, 242, 67))
        painter.drawEllipse(self.origin, radius, radius)
