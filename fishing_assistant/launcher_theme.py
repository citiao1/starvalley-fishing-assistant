"""Native artwork, line icons and surfaces for the Petit Planet console."""
from .launcher_widgets import animations_enabled, play_animation, tween

from PySide6.QtCore import Qt, QRect, QRectF, QSize
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget, QCheckBox

ICONS = {
    "menu": '<path d="M3 6h18M3 12h13M3 18h18"/>',
    "minimize": '<path d="M4 12h16"/>',
    "maximize": '<rect x="5" y="5" width="14" height="14" rx="1"/>',
    "restore": '<path d="M8 5V3h13v13h-2"/><rect x="3" y="8" width="13" height="13" rx="1"/>',
    "close": '<path d="m5 5 14 14M19 5 5 19"/>',
    "home": '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z"/>',
    "monitor": '<rect x="2.5" y="4" width="19" height="14" rx="2.5"/><path d="M8 21h8m-4-3v3M6 12h3l2-4 3 7 2-4h2"/>',
    "settings": '<path d="M3 6h6m4 0h8M3 12h11m4 0h3M3 18h3m4 0h11"/><circle cx="11" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="8" cy="18" r="2"/>',
    "log": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8m-8 4h8m-8 4h5"/>',
    "play": '<path d="M6 3.8 21 12 6 20.2z"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "shield": '<path d="m12 2 8 3v6c0 5-4 8-8 11-4-3-8-6-8-11V5z"/><path d="M12 7v6m0 3v.1"/>',
    "fish": '<path d="M3 12s4-6 9-6c4 0 7 4 7 6s-3 6-7 6c-5 0-9-6-9-6Zm16-1 3-3v8l-3-3"/><circle cx="8.5" cy="11" r=".75"/>',
    "spark": '<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5Z"/>',
    "target": '<path d="M3 8V4h5m8 0h5v4m0 8v4h-5m-8 0H3v-4"/><circle cx="12" cy="12" r="3"/>',
    "keys": '<rect x="2" y="5" width="20" height="14" rx="3"/><path d="M6 10h1m4 0h1m4 0h1M7 14h10"/>',
    "arrow": '<path d="M4 12h15m-6-6 6 6-6 6"/>',
    "orbit": '<circle cx="12" cy="12" r="6"/><ellipse cx="12" cy="12" rx="11" ry="3.5" transform="rotate(-30 12 12)"/>',
}


def icon(name, color="#eaf4ff"):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    renderer = QSvgRenderer(svg.encode())
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    return QIcon(pix)


class Landscape(QWidget):
    def __init__(self, path):
        super().__init__()
        self.art = QPixmap(str(path))
        self.wash = self.art.scaled(10, 6, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.home = True
        self.cache = None

    def paintEvent(self, event):
        ratio = self.devicePixelRatioF()
        pixels = QSize(round(self.width() * ratio), round(self.height() * ratio))
        if (self.cache is None or self.cache.size() != pixels
                or self.cache.devicePixelRatio() != ratio or self.cached_home != self.home):
            self.cached_home = self.home
            w, h = self.width(), self.height()
            self.cache = QPixmap(pixels)
            self.cache.setDevicePixelRatio(ratio)
            self.cache.fill(QColor("#101d34"))
            p = QPainter(self.cache)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if self.home and not self.art.isNull():
                # Leave navigation and the title in the quiet left side of the composition.
                target = QRectF(self.rect())
                sw = min(self.art.width(), self.art.height() * target.width() / h)
                sh = sw * h / target.width()
                source = QRectF((self.art.width()-sw)*.49,(self.art.height()-sh)*.5,sw,sh)
                p.drawPixmap(target, self.art, source)
                g = QLinearGradient(0,0,w,0)
                for pos, alpha in ((0,255),(.13,255),(.24,229),(.43,93),(.58,0),(1,0)):
                    g.setColorAt(pos,QColor(13,27,48,alpha))
                p.fillRect(self.rect(),g)
                g = QLinearGradient(0,0,0,h)
                for pos,alpha in ((0,50),(.28,0),(.60,0),(1,184)):
                    g.setColorAt(pos,QColor(11,22,38,alpha))
                p.fillRect(self.rect(),g)
            else:
                if not self.wash.isNull():
                    p.drawPixmap(self.rect(), self.wash)
                p.fillRect(self.rect(),QColor(27,33,37,155))
            p.end()
        painter=QPainter(self)
        painter.drawPixmap(0,0,self.cache)


class Switch(QCheckBox):
    """A keyboard-accessible native checkbox with a painted switch track."""
    def __init__(self, caption):
        super().__init__(caption)
        self.position = float(self.isChecked())
        self.travel = tween(self, 240, 0., 1., self._set_position)
        self.toggled.connect(self._slide)

    def _set_position(self, position):
        self.position = position
        self.update()

    def _slide(self, checked):
        self.travel.stop()
        target = float(checked)
        start = self.position
        distance = abs(target - start)
        if self.isVisible() and animations_enabled() and distance > .001:
            self.travel.setDuration(max(70, round(240 * distance)))
            self.travel.setStartValue(start)
            self.travel.setEndValue(target)
            play_animation(self.travel, self)
        else:
            self._set_position(target)

    def showEvent(self, event):
        super().showEvent(event)
        self.travel.stop()
        self._set_position(float(self.isChecked()))

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 57, 33)

    def hitButton(self, point):
        return self.rect().contains(point)

    def _color(self, off, on):
        return QColor.fromRgbF(*(a + (b - a) * self.position for a, b in
                                 zip(QColor(off).getRgbF()[:3], QColor(on).getRgbF()[:3])))

    def paintEvent(self, event):
        p = QPainter(self)
        if not self.isEnabled():
            p.setOpacity(.55)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        mid = self.height() // 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color("#566575", "#73d8e8"))
        p.drawRoundedRect(QRectF(2,mid-9,34,18),9,9)
        p.setBrush(self._color("#e6edf2", "#142f43"))
        p.drawEllipse(QRectF(5 + 16 * self.position,mid-6,12,12))
        p.setPen(QColor("#f4f6f8" if self.isEnabled() else "#99a9b9"))
        p.drawText(QRect(45,0,self.width()-45,self.height()), Qt.AlignmentFlag.AlignVCenter,self.text())
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QColor("#8de4ee"))
            p.drawRoundedRect(self.rect().adjusted(0,1,-1,-1),5,5)


STYLE = """
QWidget {color:#f2f4f6; font-family:'Microsoft YaHei UI','Segoe UI'; font-size:15px;}
QLabel, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {background:transparent;}
QFrame#rail {background:rgba(12,24,42,235);border:0;}
QFrame#glass {background:rgba(18,34,51,213);border:1px solid rgba(186,218,233,42);border-radius:14px;}
QLabel#brand {font-weight:700;font-size:15px;}
QLabel#eyebrow {font-family:'Segoe UI';font-size:13px;letter-spacing:3px;font-weight:700;color:#aedce0;}
QLabel#hero {font-size:60px;font-weight:800;color:#fff1d8;}
QLabel#game {font-size:28px;font-weight:700;color:#fff1d8;}
QLabel#heading {font-size:32px;font-weight:700;}
QLabel#cardTitle {font-size:18px;font-weight:700;}
QLabel#muted {color:#b8c9d4;font-size:13px;}
QLabel#key {color:#bdcdda;}
QLabel#statusValue {font-weight:400;}
QLabel#status {background:rgba(13,32,44,220);border-radius:12px;padding:5px 10px;color:#b3e5d6;font-size:12px;font-weight:700;}
QLabel#preview {background:#101c2b;border:1px dashed #4c6377;border-radius:10px;color:#b6c7d6;}
QPushButton {background:rgba(63,81,99,192);border:1px solid rgba(178,207,219,48);border-radius:7px;padding:7px 12px;font-weight:400;}
QPushButton:hover {background:#456078;} QPushButton:pressed {background:#243b52;}
QPushButton:focus, QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus {border:1px solid #89dce9;}
QPushButton:disabled,QCheckBox:disabled {color:#96a3ae;}
QPushButton#nav {border:1px solid transparent;background:transparent;padding:0;border-radius:9px;}
QPushButton#windowControl,QPushButton#closeWindow {background:rgba(14,29,44,112);border:0;border-radius:5px;padding:0;}
QPushButton#windowControl:hover {background:#405970;}
QPushButton#closeWindow:hover {background:#a6464f;}
QPushButton#nav:hover {background:#293e52;} QPushButton#nav:checked {background:#334b5e;border:1px solid #68869a;}
QPushButton#primary {font-size:17px;background:#20769c;border:1px solid #78c9e0;border-radius:23px;padding:9px 24px;}
QPushButton#primary:hover {background:#2787ad;} QPushButton#primary:pressed {background:#205b7a;}
QPushButton#linkTile {text-align:left; padding:13px 18px;background:rgba(84,98,106,130);border-radius:9px;}
QPushButton#linkTile:hover {background:#455e72;}
QPushButton#emergency {background:rgba(26,33,45,210);color:#ffdacd;border:1px solid rgba(240,181,156,100);}
QPushButton#segment {background:transparent;border:1px solid transparent;color:#c2ced9;padding:7px 16px;}
QPushButton#segment:checked {background:#304959;border-color:#6693a0;color:#dbfbff;}
QComboBox,QSpinBox,QDoubleSpinBox {background:#273b4c;border:1px solid #4c6273;border-radius:6px;min-height:27px;padding:1px 6px;}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    width:25px; background:#344c60; border-left:1px solid #596f81; }
QSpinBox::up-button,QDoubleSpinBox::up-button {subcontrol-origin:border;subcontrol-position:top right;border-top-right-radius:5px;}
QSpinBox::down-button,QDoubleSpinBox::down-button {subcontrol-origin:border;subcontrol-position:bottom right;border-bottom-right-radius:5px;}
QSpinBox::up-arrow,QDoubleSpinBox::up-arrow {image:url(launcherart:up.svg);width:12px;height:8px;}
QSpinBox::down-arrow,QDoubleSpinBox::down-arrow,QComboBox::down-arrow {image:url(launcherart:down.svg);width:12px;height:8px;}
QComboBox::drop-down {width:25px;border:0;}
QComboBox QAbstractItemView {background:#203649;color:white;selection-background-color:#305976;border:1px solid #526b7b;border-radius:8px;padding:3px;outline:0;}
QScrollArea {border:0;}
QScrollBar:vertical {width:8px;background:transparent;}
QScrollBar::handle:vertical {background:#617486;border-radius:3px;min-height:26px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QPlainTextEdit {background:rgba(10,21,32,185);color:#d3e2e7;border:1px solid #3a5062;border-radius:8px;padding:10px;font-family:'Consolas','Microsoft YaHei UI';font-size:13px;}
"""
