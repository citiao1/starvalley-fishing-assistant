"""Select the stamina digit on a frozen capture or a game-client screenshot."""
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from .feed_region import DEFAULT_REGION, profile_key


class RegionCanvas(QWidget):
    selection_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = QImage()
        self.source_size = (1, 1)
        self.selection = QRectF()
        self.view = QRectF(0, 0, 1, 1)
        self.anchor = None
        self.drag = QRectF()
        self.setMinimumSize(320, 200)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_frame(self, image, size, box):
        self.image = image
        self.source_size = size
        self.view = QRectF(0, 0, 1, 1)
        self.set_box(box)

    def set_box(self, box):
        left, top, right, bottom = box
        self.selection = QRectF(QPointF(left, top), QPointF(right, bottom))
        self.anchor = None
        self.update()

    def target(self):
        width, height = self.source_size
        scale = min(self.width() / (width * self.view.width()),
                    self.height() / (height * self.view.height()))
        w = width * self.view.width() * scale
        h = height * self.view.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def normalized_point(self, point):
        target = self.target()
        x = min(1., max(0., (point.x() - target.x()) / target.width()))
        y = min(1., max(0., (point.y() - target.y()) / target.height()))
        return QPointF(self.view.x() + x * self.view.width(),
                       self.view.y() + y * self.view.height())

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101d2a"))
        if self.image.isNull():
            p.setPen(QColor("#c2d5df"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开游戏客户区截图开始校准")
            return
        dest = self.target()
        v = self.view
        w, h = self.image.width(), self.image.height()
        p.drawImage(dest, self.image, QRectF(v.x()*w, v.y()*h, v.width()*w, v.height()*h))
        box = self.selection if self.anchor is None else self.drag
        sx, sy = dest.width() / v.width(), dest.height() / v.height()
        p.setClipRect(dest)
        p.setPen(QPen(QColor("#64f0ff"), 2))
        p.drawRect(QRectF(dest.x() + (box.x()-v.x())*sx, dest.y() + (box.y()-v.y())*sy,
                          box.width()*sx, box.height()*sy))

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and not self.image.isNull()
                and self.target().contains(event.position())):
            self.anchor = self.normalized_point(event.position())
            self.drag = QRectF(self.anchor, self.anchor)
            self.update()

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            self.drag = QRectF(self.anchor, self.normalized_point(event.position())).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.anchor is not None:
            box = QRectF(self.anchor, self.normalized_point(event.position())).normalized()
            self.anchor = None
            w, h = self.source_size
            if box.width()*w >= 4 and box.height()*h >= 4:
                self.selection = box
                self.selection_changed.emit()
            self.update()

    def wheelEvent(self, event):
        if self.image.isNull() or self.anchor is not None or not self.target().contains(event.position()):
            return
        pivot = self.normalized_point(event.position())
        v = self.view
        side = min(1., max(0.0625, v.width() * 1.25 ** (-event.angleDelta().y() / 120)))
        x = pivot.x() - (pivot.x() - v.x()) * side / v.width()
        y = pivot.y() - (pivot.y() - v.y()) * side / v.height()
        self.view = QRectF(min(1-side, max(0., x)), min(1-side, max(0., y)), side, side)
        self.update()
        event.accept()


class CalibrationDialog(QDialog):
    def __init__(self, profiles, frame=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("校准体力数字")
        self.resize(840, 560)
        self.setStyleSheet("QDialog { background: #192b3a; } QLabel { color: #d7e6ef; }")
        self.profiles = dict(profiles)
        self.key = None
        layout = QVBoxLayout(self)
        self.status = QLabel("选择与实际采集范围一致的游戏截图")
        layout.addWidget(self.status)
        self.canvas = RegionCanvas()
        layout.addWidget(self.canvas, 1)
        layout.addWidget(QLabel("滚轮放大数字，按住左键框住完整数字并留少量余边。"))
        actions = QHBoxLayout()
        layout.addLayout(actions)
        open_button = QPushButton("打开游戏截图…")
        open_button.clicked.connect(self.open_image)
        actions.addWidget(open_button)
        self.reset_button = QPushButton("恢复此比例默认")
        self.reset_button.clicked.connect(self.reset_region)
        actions.addWidget(self.reset_button)
        actions.addStretch()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        self.save_button = QPushButton("保存")
        self.save_button.clicked.connect(self.accept)
        actions.addWidget(self.save_button)
        self.save_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.canvas.selection_changed.connect(self.store_selection)
        if frame is not None and not frame.isNull():
            size = frame.text("game_size").split("x")
            size = tuple(map(int, size)) if len(size) == 2 and all(s.isdecimal() for s in size) else ()
            self.set_image(frame, size if size and min(size) > 0 else frame.size().toTuple(), "最近预览")

    def set_image(self, image, size, title):
        self.key = profile_key(*size, self.profiles)
        self.canvas.set_frame(image, size, self.profiles.get(self.key, DEFAULT_REGION))
        self.status.setText(f"{title}   {size[0]} × {size[1]}   ·   校准比例 {self.key}")
        self.reset_button.setEnabled(True)
        self.save_button.setEnabled(True)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开游戏客户区截图", "", "游戏截图 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            image = QImage(path)
            if image.isNull():
                self.status.setText("无法读取这张图片，请重新选择截图")
                return
            self.set_image(image, (image.width(), image.height()), "游戏截图")

    def store_selection(self):
        box = self.canvas.selection
        self.profiles[self.key] = [box.left(), box.top(), box.right(), box.bottom()]

    def reset_region(self):
        self.profiles.pop(self.key, None)
        self.canvas.set_box(DEFAULT_REGION)
