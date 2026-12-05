from __future__ import annotations

import ctypes
from ctypes import wintypes
import threading
import time
from dataclasses import replace

from PySide6.QtCore import QDir, QObject, QPropertyAnimation, QTimer, Qt, QSize, Signal, Slot
from PySide6.QtGui import QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
    QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QMainWindow, QPlainTextEdit, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QStackedWidget, QStyle, QVBoxLayout, QWidget,
)

from .config import AppPaths, AppSettings, load_settings, save_settings, resource_root
from .engine import WorkerController
from .feed_calibration import CalibrationDialog
from .device_names import DeviceNames, discover, displays
from .launcher_widgets import (ComboBox, DeviceBox, NavButton, PageStack, PressRipple, TitleBar, WindowOutline,
                               animations_enabled, enable_native_resize, play_animation, resize_hit, tween)
from .launcher_theme import Landscape, Switch, STYLE, icon


def label(text, role=""):
    field = QLabel(text)
    field.setObjectName(role)
    return field


def card(title, symbol):
    panel = QFrame()
    panel.setObjectName("glass")
    box = QVBoxLayout(panel)
    box.setContentsMargins(20,18,20,18)
    box.setSpacing(12)
    head = QHBoxLayout()
    mark = QLabel()
    mark.setPixmap(icon(symbol, "#a1dce5").pixmap(22,22))
    head.addWidget(mark)
    head.addWidget(label(title,"cardTitle"))
    head.addStretch()
    box.addLayout(head)
    return panel, box


def form_rows(box, items):
    form = QFormLayout()
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(14)
    form.setVerticalSpacing(12)
    for name, field in items:
        key = label(name,"key")
        key.setBuddy(field)
        field.setAccessibleName(name)
        form.addRow(key,field)
    box.addLayout(form)


def scrollable(content):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(content)
    area.viewport().setAutoFillBackground(False)
    content.setAutoFillBackground(False)
    return area


class StatusValue(QLabel):
    def __init__(self, value: str = "--") -> None:
        super().__init__(value)
        self.setObjectName("statusValue")
        self.setWordWrap(True)


class FrameMailbox(QObject):
    """Coalesce preview frames so a slow UI never consumes an old queue."""

    frame_available = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._latest = None
        self._notification_pending = False

    def push(self, image) -> None:
        with self._lock:
            self._latest = image
            if self._notification_pending:
                return
            self._notification_pending = True
        self.frame_available.emit()

    def take(self):
        with self._lock:
            image = self._latest
            self._latest = None
            self._notification_pending = False
            return image


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.paths = AppPaths()
        self.settings = load_settings(self.paths)
        self.controller: WorkerController | None = None
        self._session_started = False
        self._last_action_at = "--"
        self._display_frames = 0
        self._display_fps = 0.0
        self._display_fps_started = time.perf_counter()
        self._initializing = True
        self.frame_mailbox = FrameMailbox()
        self._calibration_frame = None

        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.devices = DeviceNames()
        if self.settings.onnx_provider in ("auto", "directml"):
            saved = self.settings.onnx_device_id
            physical = self.devices.directml_aliases.get(saved, saved)
            self.settings = replace(self.settings, onnx_device_id=physical)
        save_settings(self.paths, self.settings)
        self.setWindowTitle("星湾自动钓鱼助手 · 星布谷地")
        if self.paths.icon_path.exists():
            self.setWindowIcon(QIcon(str(self.paths.icon_path)))
        self.resize(1360, 800)
        self.setMinimumSize(900, 600)
        self._build_ui()
        self.outline = WindowOutline(self.canvas)
        self.frame_mailbox.frame_available.connect(self._on_frame)
        self._apply_settings_to_controls()
        self._refresh_summary()
        self._initializing = False
        self._start_hotkey_watcher()

    def _build_ui(self) -> None:
        QDir.addSearchPath("launcherart", str(resource_root() / "assets"))
        self.setStyleSheet(STYLE)
        self.canvas = Landscape(resource_root() / "assets" / "planet-background.webp")
        self.setCentralWidget(self.canvas)
        shell = QHBoxLayout(self.canvas)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.rail = rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(72)
        shell.addWidget(rail)
        nav = QVBoxLayout(rail)
        nav.setContentsMargins(9, 17, 9, 20)
        nav.setSpacing(10)
        self.menu_toggle = NavButton(icon("menu"), "收起菜单", 40)
        self.menu_toggle.setIconSize(QSize(22, 22))
        self.menu_toggle.setObjectName("nav")
        self.menu_toggle.setFixedHeight(40)
        self.menu_toggle.setCheckable(True)
        self.menu_toggle.setToolTip("展开导航菜单")
        self.menu_toggle.setAccessibleName("展开导航菜单")
        self.menu_toggle.toggled.connect(self._toggle_menu)
        self.rail_motion = None
        nav.addWidget(self.menu_toggle)
        nav.addSpacing(14)
        self.nav_buttons = []
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for idx, (symbol, name) in enumerate((("home","首页"),("monitor","实时监测"),("log","诊断日志"),("settings","助手设置"))):
            if idx == 3:
                nav.addStretch()
            b = NavButton(icon(symbol), name, 48)
            b.setIconSize(QSize(22,22))
            b.setFixedHeight(48)
            b.setCheckable(True)
            b.setObjectName("nav")
            b.setToolTip(name)
            b.setAccessibleName(name)
            b.clicked.connect(lambda checked=False, n=idx: self._navigate(n))
            self.nav_group.addButton(b, idx)
            self.nav_buttons.append(b)
            nav.addWidget(b)
        main = QVBoxLayout()
        main.setContentsMargins(24, 0, 18, 18)
        main.setSpacing(14)
        shell.addLayout(main, 1)
        self.titlebar = TitleBar()
        self.titlebar.setFixedHeight(49)
        header = QHBoxLayout(self.titlebar)
        header.setContentsMargins(4, 4, 0, 2)
        header.setSpacing(10)
        brand = QLabel()
        if self.paths.icon_path.exists():
            brand.setPixmap(self.windowIcon().pixmap(26,26))
        header.addWidget(brand)
        header.addWidget(label("星湾自动钓鱼助手", "brand"))
        self.breadcrumb = label(" /   工作台", "muted")
        header.addWidget(self.breadcrumb)
        header.addStretch()
        self.run_state = label("未启动", "status")
        header.addWidget(self.run_state)
        self.emergency_button = QPushButton(icon("shield","#ffdacd"), "急停  F12")
        self.emergency_button.setObjectName("emergency")
        self.emergency_button.setAccessibleName("紧急停止 F12")
        self.emergency_button.clicked.connect(self.emergency_stop)
        header.addWidget(self.emergency_button)
        header.addSpacing(6)
        for symbol, name, action in (("minimize", "最小化", self.showMinimized),
                                     ("maximize", "最大化", self.toggle_maximized),
                                     ("close", "关闭", self.close)):
            button = QPushButton(icon(symbol), "")
            button.setObjectName("closeWindow" if symbol == "close" else "windowControl")
            button.setFixedSize(36, 30)
            button.setIconSize(QSize(16, 16))
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.clicked.connect(action)
            header.addWidget(button)
            if symbol == "maximize":
                self.maximize_button = button
        main.addWidget(self.titlebar)
        self.pages = PageStack(Qt.Orientation.Vertical)
        main.addWidget(self.pages,1)
        self._make_controls()
        for page in (self._home_page(), self._monitor_page(), self._log_page(), self._settings_page()):
            self.pages.addWidget(page)
        actions = QHBoxLayout()
        self.mode_note = label("", "muted")
        actions.addWidget(self.mode_note)
        actions.addStretch()
        self.start_button = QPushButton(icon("play"), "开始检测")
        self.stop_button = QPushButton(icon("stop"), "停止检测")
        for btn, action in ((self.start_button,self.start_session), (self.stop_button,self.stop_session)):
            btn.setObjectName("primary")
            btn.setMinimumSize(172,48)
            btn.clicked.connect(action)
            actions.addWidget(btn)
        self.stop_button.hide()
        main.addLayout(actions)
        self._navigate(0)
        for control in self.findChildren(QPushButton) + self.findChildren(QAbstractSpinBox):
            PressRipple(control)

    def toggle_maximized(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == event.Type.WindowStateChange and hasattr(self, "maximize_button"):
            if hasattr(self, "outline"):
                self.outline.sync()
            maximized = self.isMaximized()
            name = "还原" if maximized else "最大化"
            self.maximize_button.setIcon(icon("restore" if maximized else "maximize"))
            self.maximize_button.setAccessibleName(name)
            self.maximize_button.setToolTip(name)

    def _toggle_menu(self, opened):
        if self.rail_motion:
            self.rail_motion.stop()
            self.rail_motion.deleteLater()
        target = 166 if opened else 72
        action = "收起导航菜单" if opened else "展开导航菜单"
        self.menu_toggle.setToolTip(action)
        self.menu_toggle.setAccessibleName(action)
        if animations_enabled():
            self.rail_motion = tween(self, 285 if opened else 195, self.rail.width(), target, self.rail.setFixedWidth)
            play_animation(self.rail_motion, self)
        else:
            self.rail.setFixedWidth(target)

    def showEvent(self, event):
        super().showEvent(event)
        if QApplication.platformName() == "windows":
            enable_native_resize(int(self.winId()))
        self.outline.enable_corners()
        if getattr(self, "_intro_shown", False):
            return
        self._intro_shown = True
        if QApplication.platformName() == "offscreen" or not animations_enabled():
            return
        effect = QGraphicsOpacityEffect(self.hero_title)
        self.hero_title.setGraphicsEffect(effect)
        intro = QPropertyAnimation(effect, b"opacity", effect)
        intro.setDuration(260)
        intro.setStartValue(0.7)
        intro.setEndValue(1.0)
        intro.finished.connect(lambda: QTimer.singleShot(0, lambda: self.hero_title.setGraphicsEffect(None)))
        play_animation(intro, self)

    def _navigate(self, index):
        if index == 3 and not self._initializing:
            self.devices.monitors = discover(displays)
            self._populate_monitors(self.settings.monitor_index)
        self.pages.setCurrentIndex(index)
        self.nav_buttons[index].setChecked(True)
        self.canvas.home = index == 0
        self.canvas.update()
        self.breadcrumb.setText(" /   " + ("工作台","实时监测","诊断日志","助手设置")[index])
        if index == 1:
            self._sync_preview_size()

    def _home_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.setSpacing(0)
        layout.addStretch(3)
        layout.addWidget(label("P E T I T   P L A N E T", "eyebrow"))
        layout.addSpacing(12)
        layout.addWidget(label("星布谷地", "game"))
        self.hero_title = label("星湾自动钓鱼助手", "hero")
        layout.addWidget(self.hero_title)
        layout.addStretch(4)
        bottom = QHBoxLayout()
        panel, box = card("会话配置", "target")
        panel.setFixedWidth(330)
        self.home_capture = label("")
        self.home_model = label("")
        for key, value in (("采集",self.home_capture),("推理",self.home_model)):
            line = QHBoxLayout()
            line.addWidget(label(key,"key"))
            line.addStretch()
            line.addWidget(value)
            box.addLayout(line)
        change = QPushButton(icon("settings"), "调整参数")
        change.clicked.connect(lambda: self._navigate(3))
        box.addWidget(change)
        bottom.addWidget(panel)
        bottom.addStretch()
        quick, quick_box = card("快捷开关", "settings")
        quick.setFixedWidth(218)
        for original in (self.bite_detection, self.preview_enabled, self.preview_only):
            mirror = Switch(original.text())
            mirror.setChecked(original.isChecked())
            original.toggled.connect(mirror.setChecked)
            mirror.toggled.connect(original.setChecked)
            quick_box.addWidget(mirror)
        bottom.addWidget(quick, 0, Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(bottom)
        return page

    def _monitor_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0,8,0,0)
        layout.addWidget(label("实时监测","heading"))
        row = QHBoxLayout()
        row.setSpacing(16)
        video, left = card("游戏画面","monitor")
        tools = QHBoxLayout()
        tools.addWidget(self.preview_enabled)
        self.preview_enabled.setToolTip("开启后使用游戏窗口 WGC，游戏失焦仍可监测；自动输入只在游戏前台执行。")
        tools.addStretch()
        calibrate = QPushButton("校准体力数字")
        calibrate.clicked.connect(self._calibrate_feed)
        tools.addWidget(calibrate)
        left.addLayout(tools)
        note = label("开启预览后，切回助手仍可监测游戏；最小化游戏时暂停。", "muted")
        note.setWordWrap(True)
        left.addWidget(note)
        self.preview = label("实时预览已关闭", "preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(240,160)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
        left.addWidget(self.preview,1)
        row.addWidget(video, 3)
        info, right = card("识别状态","target")
        self.resolution = StatusValue()
        self.bite_value = StatusValue()
        self.feed_value = StatusValue()
        self.status_value = StatusValue("等待启动")
        self.action_value = StatusValue()
        for title, value in (("当前状态",self.status_value),("采集分辨率",self.resolution),("上钩置信度",self.bite_value),("体力数字",self.feed_value),("最近动作",self.action_value)):
            right.addWidget(label(title,"key"))
            right.addWidget(value)
        right.addStretch()
        row.addWidget(scrollable(info), 2)
        layout.addLayout(row,1)
        return page

    def _log_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0,8,0,0)
        layout.setSpacing(10)
        layout.addWidget(label("诊断日志","heading"))
        summary, box = card("运行信息","monitor")
        self.performance_value = StatusValue("暂无性能采样")
        self.target_value = StatusValue("尚未绑定游戏窗口")
        box.addWidget(self.performance_value)
        box.addWidget(self.target_value)
        layout.addWidget(summary)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1000)
        self.log_view.setPlaceholderText("开始检测后，会话事件将显示在这里。")
        layout.addWidget(self.log_view,1)
        self.footer = label("","muted")
        self.footer.setWordWrap(True)
        self.footer.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.footer)
        return page

    def _settings_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(14)
        layout.addWidget(label("助手设置","heading"))
        tabs = QHBoxLayout()
        self.setting_stack = PageStack()
        self.sections = QButtonGroup(self)
        for idx, name in enumerate(("采集与预览","识别与模型","自动动作")):
            btn = QPushButton(name)
            btn.setObjectName("segment")
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            self.sections.addButton(btn,idx)
            btn.clicked.connect(lambda checked=False, i=idx: self.setting_stack.setCurrentIndex(i))
            tabs.addWidget(btn)
        tabs.addStretch()
        self.save_state = label("更改自动保存", "muted")
        tabs.addWidget(self.save_state)
        layout.addLayout(tabs)
        capture = (("采集来源",self.capture_source),("采集后端",self.capture_backend),
                   ("采集显示器",self.monitor_index),("DXcam 首选显卡",self.capture_device_index),
                   ("采集频率 · FPS",self.capture_fps),("采集缓冲 · 帧",self.capture_buffer))
        capture += (("HDR 兼容",self.capture_color_mode),("HDR 亮度 · %",self.hdr_brightness))
        model = (("推理后端",self.onnx_provider),("ONNX 首选设备",self.onnx_device_id),("输入尺寸 · px",self.yolo_imgsz),
                 ("推理频率 · FPS",self.inference_fps),("OpenCV 线程",self.opencv_threads),
                 ("ONNX 模型",self.static_onnx),("CUDA 加速",self.use_cuda))
        actions = (("收杆置信度",self.bite_action_confidence),("确认上钩 · 帧",self.bite_confirm),
                   ("高级连点间隔 · ms",self.advanced_click_interval),
                   ("高级检测位置",self.advanced_target),
                   ("高级颜色策略",self.advanced_color_policy),
                   ("收杆冷却 · 秒",self.reel_cooldown),("确认红 0 · 帧",self.feed_confirm),
                   ("喂食间隔 · 秒",self.feed_min_interval),("喂食重试 · 秒",self.feed_retry_interval),
                   ("连续失败上限",self.feed_failure_limit),("输入方式",self.input_method),
                   ("跑图海面方向",self.patrol_water_side),("跑图转向灵敏度",self.patrol_turn_sensitivity),
                   ("跑图卡死超时 · 秒",self.patrol_stuck_timeout))
        for i, (title,symbol,rows) in enumerate((("屏幕采集","monitor",capture),("模型与推理","orbit",model),("动作参数","keys",actions))):
            inner = QWidget()
            grid = QHBoxLayout(inner)
            grid.setContentsMargins(0,0,5,0)
            grid.setSpacing(16)
            p, col = card(title,symbol)
            form_rows(col,rows)
            grid.addWidget(p, 6, Qt.AlignmentFlag.AlignTop)
            q, side = card(("预览与焦点","上钩识别","输入控制")[i],("monitor","fish","shield")[i])
            if i == 0:
                form_rows(side,(("预览频率 · FPS",self.preview_fps),))
                side.addWidget(self.pause_when_inactive)
            elif i == 1:
                side.addWidget(self.bite_detection)
                form_rows(side,(("模型置信度",self.confidence),("结果有效期 · 秒",self.result_max_age)))
            else:
                for switch in (self.preview_only,self.master,self.auto_reel,self.auto_feed,self.auto_patrol,self.patrol_sprint):
                    side.addWidget(switch)
                self.patrol_status = label("自动跑图：未开启", "muted")
                self.patrol_status.setWordWrap(True)
                side.addWidget(self.patrol_status)
                side.addWidget(self.advanced_reel)
                self.advanced_note = label("白 / 黄长按，红色连点\n默认竿尾与鱼线联合识别，冲突需确认\n需开启自动收杆；仅支持 16:9 画面", "muted")
                self.advanced_note.setWordWrap(True)
                side.addWidget(self.advanced_note)
                self.advanced_status = label("高级收杆：等待检测", "muted")
                self.advanced_status.setWordWrap(True)
                side.addWidget(self.advanced_status)
                test_row = QHBoxLayout()
                self.test_z_button = QPushButton("测试 Z")
                self.test_click_button = QPushButton("测试左键")
                for btn,action in ((self.test_z_button,"z"),(self.test_click_button,"left_click")):
                    btn.setToolTip("延迟 2 秒测试，游戏需在前台")
                    btn.clicked.connect(lambda checked=False, a=action: self._schedule_input_test(a))
                    test_row.addWidget(btn)
                side.addLayout(test_row)
            grid.addWidget(q, 5, Qt.AlignmentFlag.AlignTop)
            self.setting_stack.addWidget(scrollable(inner))
        layout.addWidget(self.setting_stack,1)
        self.settings_links = QWidget()
        links = QHBoxLayout(self.settings_links)
        links.setContentsMargins(0,0,0,0)
        for name, symbol, dest in (("查看实时监测","monitor",1),("查看诊断日志","log",2)):
            link = QPushButton(icon(symbol), name)
            link.setObjectName("linkTile")
            link.clicked.connect(lambda checked=False, n=dest: self._navigate(n))
            links.addWidget(link)
        layout.addWidget(self.settings_links)
        return page

    def _refresh_summary(self):
        self.footer.setText(f"模型  {self.paths.selected_model(self.settings)}\n日志  {self.paths.log_file}")
        capture_name = "窗口 WGC · 失焦监测" if self.settings.preview_enabled else self.capture_backend.currentText()
        self.home_capture.setText(f"{capture_name}  ·  {self.settings.capture_fps:g} FPS")
        size = "448 × 768" if self.settings.static_onnx else f"{self.settings.yolo_imgsz} px"
        backend = self.onnx_provider.currentText() if self.settings.inference_backend == "onnx" else "PyTorch"
        self.home_model.setText(f"{backend}  ·  {size}")
        mode = "仅识别" if self.settings.preview_only else ("自动输入已启用" if self.settings.master_enabled else "自动输入已关闭")
        self.mode_note.setText(mode)
        if not self.settings.preview_enabled or not self._session_started:
            self.preview.setText("实时预览已关闭" if not self.settings.preview_enabled else "等待检测会话开始")
        if self._session_started and self.settings.preview_enabled and not self.preview.pixmap():
            self.preview.setText("正在等待游戏画面")
        enabled = self._session_started and not self.settings.preview_only
        self.test_z_button.setEnabled(enabled)
        self.test_click_button.setEnabled(enabled)

    def _make_controls(self):
        self.master = Switch("允许自动输入")
        self.bite_detection = Switch("上钩检测")
        self.auto_reel = Switch("自动收杆（左键）")
        self.advanced_reel = Switch("高级收杆")
        self.advanced_reel.setToolTip("确认高级图标后固定长按 1.2 秒起竿，期间不因鱼线颜色或漏检中断；每轮一次。鱼线稳定识别 500ms 后锁定本轮大范围，忽略范围外候选。失焦、急停或采集过期仍立即松开。")
        self.advanced_reel.toggled.connect(self._settings_changed)
        self.advanced_target = ComboBox()
        self.advanced_target.addItem("鱼线优先 + 竿尾补充（推荐）", "hybrid")
        self.advanced_target.addItem("远处鱼线（对照）", "line")
        self.advanced_target.currentIndexChanged.connect(self._settings_changed)
        self.advanced_color_policy = ComboBox()
        self.advanced_color_policy.addItem("只检测红线 · 默认长按", "red_only")
        self.advanced_color_policy.addItem("三色判断 · 未知时松开", "three_color")
        self.advanced_color_policy.setToolTip("红线模式：高级图标有效时默认长按，连续 2 帧红色转连点，连续 3 帧无红色恢复长按。红线漏检可能继续长按。")
        self.advanced_color_policy.currentIndexChanged.connect(self._settings_changed)
        self.advanced_click_interval = QSpinBox()
        self.advanced_click_interval.setRange(50, 1000)
        self.advanced_click_interval.setSingleStep(10)
        self.advanced_click_interval.setToolTip("红线时两次按下左键之间的间隔；100 ms 为每秒约 10 次。更改自动保存。")
        self.advanced_click_interval.valueChanged.connect(self._settings_changed)
        self.auto_feed = Switch("自动喂食（Z）")
        self.auto_patrol = Switch("自动跑图（实验）")
        self.auto_patrol.setToolTip("沿海岸线视觉巡航（WASD + 鼠标水平转向）；遇上钩/收杆/喂食自动停步让路。")
        self.patrol_sprint = Switch("跑图时自动疾跑 (Shift)")
        self.patrol_water_side = ComboBox()
        self.patrol_water_side.addItem("自动识别海面侧（推荐）", "auto")
        self.patrol_water_side.addItem("海面在左侧（逆时针）", "left")
        self.patrol_water_side.addItem("海面在右侧（顺时针）", "right")
        self.patrol_water_side.currentIndexChanged.connect(self._settings_changed)
        self.patrol_turn_sensitivity = QDoubleSpinBox()
        self.patrol_turn_sensitivity.setRange(0.2, 3.0)
        self.patrol_turn_sensitivity.setSingleStep(0.1)
        self.patrol_turn_sensitivity.setDecimals(1)
        self.patrol_stuck_timeout = QDoubleSpinBox()
        self.patrol_stuck_timeout.setRange(1.0, 8.0)
        self.patrol_stuck_timeout.setSingleStep(0.5)
        self.patrol_stuck_timeout.setDecimals(1)
        self.preview_only = Switch("仅识别模式")
        self.preview_enabled = Switch("显示实时预览")
        self.pause_when_inactive = Switch("关闭预览时，游戏失焦则暂停")
        self.pause_when_inactive.setToolTip("实时预览开启时始终继续窗口监测；关闭预览后按此开关决定是否暂停。")
        for control in (self.master,self.bite_detection,self.auto_reel,self.auto_feed,self.auto_patrol,self.patrol_sprint,self.preview_only,self.preview_enabled,self.pause_when_inactive):
            control.toggled.connect(self._settings_changed)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.005, 0.99)
        self.confidence.setSingleStep(0.005)
        self.confidence.setDecimals(2)
        self.bite_action_confidence = QDoubleSpinBox()
        self.bite_action_confidence.setRange(0.02, 0.99)
        self.bite_action_confidence.setSingleStep(0.01)
        self.bite_action_confidence.setDecimals(2)
        self.bite_confirm = QSpinBox()
        self.bite_confirm.setRange(1, 10)
        self.feed_confirm = QSpinBox()
        self.feed_confirm.setRange(1, 10)
        self.feed_min_interval = QDoubleSpinBox()
        self.feed_min_interval.setRange(0.2, 1.0)
        self.feed_min_interval.setSingleStep(0.05)
        self.feed_min_interval.setDecimals(2)
        self.feed_retry_interval = QDoubleSpinBox()
        self.feed_retry_interval.setRange(0.2, 3.0)
        self.feed_retry_interval.setSingleStep(0.05)
        self.feed_retry_interval.setDecimals(2)
        self.feed_failure_limit = QSpinBox()
        self.feed_failure_limit.setRange(1, 10)
        self.result_max_age = QDoubleSpinBox()
        self.result_max_age.setRange(0.1, 1.0)
        self.result_max_age.setSingleStep(0.05)
        self.result_max_age.setDecimals(2)
        self.inference_fps = QDoubleSpinBox()
        self.inference_fps.setRange(1, 60)
        self.inference_fps.setSingleStep(1)
        self.preview_fps = QDoubleSpinBox()
        self.preview_fps.setRange(5, 30)
        self.preview_fps.setSingleStep(1)
        self.capture_fps = QDoubleSpinBox()
        self.capture_fps.setRange(5, 60)
        self.capture_fps.setSingleStep(5)
        self.capture_fps.setDecimals(0)
        self.capture_buffer = QSpinBox()
        self.capture_buffer.setRange(1, 8)
        self.capture_backend = ComboBox()
        for label, value in (("自动（窗口优先 WGC）", "auto"), ("窗口 WGC", "wgc"), ("DXcam", "dxcam"), ("MSS", "mss")):
            self.capture_backend.addItem(label, value)
        self.capture_color_mode = ComboBox()
        self.capture_color_mode.addItem("自动识别显示器 HDR（推荐）", "auto")
        self.capture_color_mode.addItem("强制 HDR 浮点采集", "hdr")
        self.capture_color_mode.addItem("SDR 原始采集（关闭修正）", "sdr")
        self.capture_color_mode.setToolTip("HDR 使用浮点窗口采集和高光压缩；SDR 保留原画面。修改只影响助手，不更改系统或游戏 HDR。")
        self.capture_color_mode.currentIndexChanged.connect(self._settings_changed)
        self.hdr_brightness = QSpinBox()
        self.hdr_brightness.setRange(50,150)
        self.hdr_brightness.setSingleStep(5)
        self.hdr_brightness.setToolTip("默认 100。仅影响 HDR 转换后的预览与识别画面。")
        self.hdr_brightness.valueChanged.connect(self._settings_changed)
        self.monitor_index = DeviceBox()
        self.static_onnx = Switch("448×768 静态矩形")
        self.capture_source = ComboBox()
        self.capture_source.addItem("游戏窗口客户区（推荐）", "game_window")
        self.capture_source.addItem("指定显示器", "monitor")
        self.opencv_threads = QSpinBox()
        self.opencv_threads.setRange(1, 8)
        self.capture_device_index = DeviceBox()
        self.onnx_device_id = DeviceBox()
        self.yolo_imgsz = QSpinBox()
        self.yolo_imgsz.setRange(320, 1280)
        self.yolo_imgsz.setSingleStep(32)
        self.reel_cooldown = QDoubleSpinBox()
        self.reel_cooldown.setRange(0.2, 10)
        self.reel_cooldown.setSingleStep(0.1)
        self.input_method = ComboBox()
        self.input_method.addItem("SendInput（兼容模式，推荐）", "sendinput_scan")
        self.input_method.addItem("SendInput（纯扫描码）", "sendinput_raw_scan")
        self.input_method.addItem("SendInput（虚拟键）", "sendinput_vk")
        self.input_method.addItem("窗口消息（后台优先）", "postmessage")
        self.onnx_provider = ComboBox()
        self.onnx_provider.addItem("自动选择（推荐）", "auto")
        self.onnx_provider.addItem("DirectML", "directml")
        self.onnx_provider.addItem("CUDA", "cuda")
        self.onnx_provider.addItem("CPU", "cpu")
        self.use_cuda = Switch("启用 CUDA")
        for widget in (
            self.confidence,
            self.bite_action_confidence,
            self.bite_confirm,
            self.feed_confirm,
            self.feed_min_interval,
            self.feed_retry_interval,
            self.feed_failure_limit,
            self.result_max_age,
            self.inference_fps,
            self.preview_fps,
            self.capture_fps,
            self.capture_buffer,
            self.opencv_threads,
            self.yolo_imgsz,
            self.reel_cooldown,
            self.patrol_turn_sensitivity,
            self.patrol_stuck_timeout,
        ):
            widget.valueChanged.connect(self._settings_changed)
        for widget in (self.monitor_index, self.capture_device_index, self.onnx_device_id):
            widget.currentIndexChanged.connect(self._settings_changed)
        self.static_onnx.stateChanged.connect(self._settings_changed)
        self.capture_source.currentIndexChanged.connect(self._settings_changed)
        self.capture_backend.currentIndexChanged.connect(self._settings_changed)
        self.input_method.currentIndexChanged.connect(self._settings_changed)
        self.onnx_provider.currentIndexChanged.connect(self._provider_changed)
        self.use_cuda.stateChanged.connect(self._provider_changed)

    def _apply_settings_to_controls(self) -> None:
        self.master.setChecked(self.settings.master_enabled)
        self.bite_detection.setChecked(self.settings.bite_detection_enabled)
        self.auto_reel.setChecked(self.settings.auto_reel_enabled)
        self.advanced_reel.setChecked(self.settings.advanced_reel_enabled)
        self.advanced_target.setCurrentIndex(max(0, self.advanced_target.findData(self.settings.advanced_reel_target)))
        self.advanced_color_policy.setCurrentIndex(max(0,self.advanced_color_policy.findData(self.settings.advanced_reel_color_policy)))
        self.advanced_click_interval.setValue(self.settings.advanced_reel_click_interval_ms)
        self.auto_feed.setChecked(self.settings.auto_feed_enabled)
        self.auto_patrol.setChecked(self.settings.auto_patrol_enabled)
        self.patrol_sprint.setChecked(self.settings.patrol_sprint_enabled)
        self.patrol_water_side.setCurrentIndex(max(0, self.patrol_water_side.findData(self.settings.patrol_water_side)))
        self.patrol_turn_sensitivity.setValue(self.settings.patrol_turn_sensitivity)
        self.patrol_stuck_timeout.setValue(self.settings.patrol_stuck_timeout_seconds)
        self.preview_only.setChecked(self.settings.preview_only)
        self.preview_enabled.setChecked(self.settings.preview_enabled)
        self.pause_when_inactive.setChecked(self.settings.pause_when_inactive)
        self.confidence.setValue(self.settings.confidence)
        self.bite_action_confidence.setValue(self.settings.bite_action_confidence)
        self.bite_confirm.setValue(self.settings.bite_confirm_frames)
        self.feed_confirm.setValue(self.settings.feed_confirm_frames)
        self.feed_min_interval.setValue(self.settings.feed_min_interval_seconds)
        self.feed_retry_interval.setValue(self.settings.feed_retry_interval_seconds)
        self.feed_failure_limit.setValue(self.settings.feed_input_failure_limit)
        self.result_max_age.setValue(self.settings.inference_result_max_age_seconds)
        self.inference_fps.setValue(self.settings.inference_fps)
        self.preview_fps.setValue(self.settings.preview_fps)
        self.capture_fps.setValue(self.settings.capture_fps)
        self.capture_buffer.setValue(self.settings.capture_buffer)
        self._populate_monitors(self.settings.monitor_index)
        self.capture_backend.setCurrentIndex(self.capture_backend.findData(self.settings.capture_backend))
        self.capture_color_mode.setCurrentIndex(max(0,self.capture_color_mode.findData(self.settings.capture_color_mode)))
        self.hdr_brightness.setValue(self.settings.hdr_brightness)
        self.static_onnx.setChecked(self.settings.static_onnx)
        capture_index = self.capture_source.findData(self.settings.capture_source)
        self.capture_source.setCurrentIndex(max(0, capture_index))
        self.opencv_threads.setValue(self.settings.opencv_threads)
        self.capture_device_index.populate(self.devices.capture, self.settings.capture_device_index, "采集显卡未识别")
        self.yolo_imgsz.setValue(self.settings.yolo_imgsz)
        self.reel_cooldown.setValue(self.settings.reel_cooldown_seconds)
        input_index = self.input_method.findData(self.settings.input_method)
        self.input_method.setCurrentIndex(max(0, input_index))
        provider_index = self.onnx_provider.findData(self.settings.onnx_provider)
        self.onnx_provider.setCurrentIndex(max(0, provider_index))
        self.use_cuda.setChecked(self.settings.use_cuda)
        self._populate_onnx(self.settings.onnx_device_id)

    def _populate_monitors(self, selected):
        self.monitor_index.populate({0: "跟随主显示器", **self.devices.monitors}, selected, "显示器未连接")

    def _populate_onnx(self, selected):
        backend = self.onnx_provider.currentData()
        ep = "CUDAExecutionProvider" if backend == "cuda" else "DmlExecutionProvider"
        unavailable = backend != "cpu" and self.devices.available and ep not in self.devices.available
        if backend == "cpu" or unavailable or (backend == "cuda" and not self.use_cuda.isChecked()):
            name = self.devices.cpu
            if unavailable:
                name += f"（当前运行库未提供{'CUDA' if backend == 'cuda' else 'DirectML'}）"
            self.onnx_device_id.populate({selected: name}, selected, "")
            self.onnx_device_id.setEnabled(False)
        else:
            cuda = backend == "cuda"
            if not cuda:
                selected = self.devices.directml_aliases.get(selected, selected)
            names = self.devices.cuda if cuda else self.devices.directml
            self.onnx_device_id.populate(names, selected, "未检测到对应显卡")
            self.onnx_device_id.setEnabled(True)
            if backend == "auto":
                self.onnx_device_id.setToolTip(f"DirectML 候选：{self.onnx_device_id.currentText()}。自动模式会与 CPU 比较后选择。")

    def _provider_changed(self):
        if not self._initializing:
            self._populate_onnx(self.settings.onnx_device_id)
            self._settings_changed()

    def _read_settings(self) -> AppSettings:
        return replace(
            self.settings,
            master_enabled=self.master.isChecked(),
            bite_detection_enabled=self.bite_detection.isChecked(),
            auto_reel_enabled=self.auto_reel.isChecked(),
            advanced_reel_enabled=self.advanced_reel.isChecked(),
            advanced_reel_target=str(self.advanced_target.currentData()),
            advanced_reel_color_policy=str(self.advanced_color_policy.currentData()),
            advanced_reel_click_interval_ms=self.advanced_click_interval.value(),
            auto_feed_enabled=self.auto_feed.isChecked(),
            auto_patrol_enabled=self.auto_patrol.isChecked(),
            patrol_water_side=str(self.patrol_water_side.currentData()),
            patrol_sprint_enabled=self.patrol_sprint.isChecked(),
            patrol_turn_sensitivity=self.patrol_turn_sensitivity.value(),
            patrol_stuck_timeout_seconds=self.patrol_stuck_timeout.value(),
            preview_only=self.preview_only.isChecked(),
            preview_enabled=self.preview_enabled.isChecked(),
            pause_when_inactive=self.pause_when_inactive.isChecked(),
            confidence=self.confidence.value(),
            bite_action_confidence=self.bite_action_confidence.value(),
            bite_confirm_frames=self.bite_confirm.value(),
            feed_confirm_frames=self.feed_confirm.value(),
            feed_min_interval_seconds=self.feed_min_interval.value(),
            feed_retry_interval_seconds=self.feed_retry_interval.value(),
            feed_input_failure_limit=self.feed_failure_limit.value(),
            inference_result_max_age_seconds=self.result_max_age.value(),
            inference_fps=self.inference_fps.value(),
            preview_fps=self.preview_fps.value(),
            capture_fps=self.capture_fps.value(),
            capture_buffer=self.capture_buffer.value(),
            capture_backend=str(self.capture_backend.currentData()),
            capture_color_mode=str(self.capture_color_mode.currentData()),
            hdr_brightness=self.hdr_brightness.value(),
            static_onnx=self.static_onnx.isChecked(),
            monitor_index=self.monitor_index.currentData(),
            capture_source=str(self.capture_source.currentData()),
            opencv_threads=self.opencv_threads.value(),
            capture_device_index=self.capture_device_index.currentData(),
            onnx_device_id=self.onnx_device_id.currentData(),
            yolo_imgsz=self.yolo_imgsz.value(),
            reel_cooldown_seconds=self.reel_cooldown.value(),
            input_method=str(self.input_method.currentData()),
            use_cuda=self.use_cuda.isChecked(),
            onnx_provider=str(self.onnx_provider.currentData()),
        )

    @Slot()
    def _settings_changed(self) -> None:
        if self._initializing:
            return
        self.settings = self._read_settings()
        self._refresh_summary()
        try:
            save_settings(self.paths, self.settings)
        except OSError as exc:
            self.save_state.setText("保存失败")
            self._on_log("error", f"设置写入失败：{exc}")
        else:
            self.save_state.setText(f"已保存  {time.strftime('%H:%M:%S')}")
        if self.controller is not None:
            self.controller.update_settings(self.settings)

    @Slot()
    def _calibrate_feed(self):
        dialog = CalibrationDialog(self.settings.feed_regions, self._calibration_frame, self)
        if dialog.exec() == CalibrationDialog.DialogCode.Accepted and dialog.profiles != self.settings.feed_regions:
            self.settings = replace(self.settings, feed_regions=dialog.profiles)
            self._settings_changed()

    def start_session(self) -> None:
        if self._session_started:
            return
        self.settings = self._read_settings()
        self._display_frames = 0
        self._display_fps = 0.0
        self._display_fps_started = time.perf_counter()
        self._calibration_frame = None
        self._session_started = True
        self.run_state.setText("启动中")
        self.run_state.setStyleSheet("color:#f0b35b; font-weight:800; padding:8px 12px;")
        self.controller = WorkerController(self.paths, self.settings)
        self.controller.worker.frame_ready.connect(
            self.frame_mailbox.push,
            Qt.ConnectionType.DirectConnection,
        )
        self.controller.worker.metrics_ready.connect(self._on_metrics)
        self.controller.worker.status_ready.connect(self._on_status)
        self.controller.worker.log_ready.connect(self._on_log)
        self.controller.worker.input_test_result.connect(self._on_input_test_result)
        self.controller.thread.finished.connect(self._on_session_finished)
        self.start_button.hide()
        self.stop_button.show()
        self._refresh_summary()
        self.static_onnx.setEnabled(False)
        self._sync_preview_size()
        self.controller.start()
        self._on_log("info", "开始启动检测会话")

    def stop_session(self) -> None:
        if self.controller is not None:
            self.controller.stop()
            self._on_log("info", "正在停止检测会话")

    def _schedule_input_test(self, action: str) -> None:
        if self.controller is None or not self._session_started:
            self._on_log("warning", "请先启动检测会话，再执行输入测试")
            return
        self._on_log("info", f"{action} 输入测试将在 2 秒后发送，请将游戏保持在前台")
        QTimer.singleShot(2000, lambda: self._run_input_test(action))

    def _run_input_test(self, action: str) -> None:
        if self.controller is None or not self._session_started:
            return
        self.controller.test_input(action)
        self._on_log(
            "info",
            f"输入测试 {action} 已提交到检测线程",
        )

    @Slot(bool, str)
    def _on_input_test_result(self, ok: bool, result: str) -> None:
        self._on_log(
            "info" if ok else "error",
            f"输入测试结果: {'成功' if ok else '失败'} / {result}",
        )

    def emergency_stop(self) -> None:
        if self.controller is not None:
            self.controller.emergency_stop()
        self.master.setChecked(False)
        self.auto_reel.setChecked(False)
        self.auto_feed.setChecked(False)
        self.auto_patrol.setChecked(False)
        self._on_log("warning", "紧急停止：已关闭总开关、自动收杆、自动喂食和自动跑图")

    @Slot()
    def _on_frame(self) -> None:
        image = self.frame_mailbox.take()
        if image is None:
            return
        self._calibration_frame = image
        self._display_frames += 1
        now = time.perf_counter()
        elapsed = now - self._display_fps_started
        if elapsed >= 0.5:
            self._display_fps = self._display_frames / elapsed
            self._display_frames = 0
            self._display_fps_started = now
        if self.preview.isVisible() and self.settings.preview_enabled and not self.isMinimized():
            self.preview.setPixmap(QPixmap.fromImage(image))

    def _sync_preview_size(self):
        if self.controller:
            self.controller.worker.preview_size = (max(1, self.preview.width()), max(1, self.preview.height()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "outline"):
            self.outline.sync()
        self._sync_preview_size()
        if hasattr(self, "settings_links"):
            self.settings_links.setVisible(self.height() >= 720)

    @Slot(object)
    def _on_metrics(self, metrics: dict) -> None:
        if self.isMinimized() or not self.isVisible():
            return
        self.resolution.setText(metrics["resolution"])
        self.bite_value.setText(
            f'{metrics["bite_confidence"]:.3f}  / 连续 {metrics["bite_streak"]} 帧'
        )
        self.feed_value.setText(
            f'{metrics["feed_label"]} / {metrics["feed_state"]} '
            f'(0={metrics["zero_score"]:.3f}, 非0={metrics["nonzero_score"]:.3f})'
        )
        self.status_value.setText(metrics["status"])
        advanced = metrics.get("advanced_reel", {})
        colors = {"white": "白线", "yellow": "黄线", "safe": "白/黄可长按", "red": "红色", "unknown": "颜色未知"}
        if advanced.get("color_policy")=="red_only":colors["safe"]="未确认红线 · 默认长按"
        states = {"hold": "长按", "tap": "连点", "confirm_hold": "确认长按", "idle": "已松开",
                  "confirm_entry": "确认高级收杆", "lift": "固定起竿长按 · 1.2 秒"}
        detail = (f"{colors.get(advanced.get('color'), '等待识别')} / "
                  f"{states.get(advanced.get('state'), '已松开')}" if advanced.get("active")
                  else f"等待高级图标 · 分数 {advanced.get('icon_score',0):.2f}")
        self.advanced_status.setText(advanced.get("error") or
            f"高级收杆：{detail} · {advanced.get('interval_ms', 100)} ms\n"
            + ("鱼线对照模式" if advanced.get("target") == "line" else
               f"竿尾定位 {advanced.get('rod_confidence', 0):.2f} · "
               + {"hybrid_agree": "双方一致 · 采用鱼线", "hybrid_line": "优先鱼线", "rod_fallback": "竿尾补充",
                  "red_line": "鱼线红色", "red_rod": "竿尾红色补充", "default_hold": "未确认红线，默认长按",
                  "red_pending_clear": "红线短暂消失，等待恢复确认",
                  "red_result_grace": "颜色计算短暂延迟，保持已确认的红线连点",
                  "color_wait": "等待鱼线结果 · 高级图标独立确认",
                  "conflict_wait": "冲突待确认", "await_evidence": "等待可靠结果", "rod_tail": "竿尾补充"}.get(advanced.get("source"), "等待"))
            + (f"\n竿尾：{colors.get(advanced.get('rod_color'), '未知')} / "
               f"鱼线：{colors.get(advanced.get('line_color'), '未知')}"
               if advanced.get("target") == "hybrid" else ""))
        patrol = metrics.get("patrol", {})
        if patrol.get("enabled"):
            self.patrol_status.setText(
                f"自动跑图：{patrol.get('reason', '运行中')} · "
                f"海面={patrol.get('resolved_side', '?')} · "
                f"按键={patrol.get('keys', '-')} · "
                f"转向={int(patrol.get('yaw_dx') or 0):+d} · "
                f"位移={float(patrol.get('motion_px', 0.0)):.1f}"
            )
        else:
            self.patrol_status.setText("自动跑图：未开启")
        self.action_value.setText(metrics["last_action"])
        source = metrics["capture_source"]
        if source == "monitor":
            source = self.devices.monitors.get(metrics.get("actual_monitor"), "指定显示器")
        elif source == "game_window":
            source = "游戏窗口"
        capture_backend = metrics["capture_backend"].partition(" (")[0]
        if capture_backend.lower() == "dxcam":
            adapter = self.devices.capture.get(metrics.get("actual_capture_adapter"))
            if adapter:
                capture_backend = f"DXcam · {adapter}"
        self.performance_value.setText(
            f'采集 {metrics["capture_fps"]:.1f} FPS / '
            f'画面 {self._display_fps:.1f} FPS / '
            f'推理 {metrics["inference_fps"]:.1f} FPS / '
            f'推理 {metrics["inference_ms"]:.0f} ms / '
            f'采集 {metrics["capture_ms"]:.1f} ms / '
            f'结果年龄 {metrics["result_age_ms"]:.0f} ms / '
            f'跳过 {metrics["inference_skipped"]} / '
            f'推理 p95 {metrics["inference_stats"]["p95"]:.0f} ms / '
            f'会话 p95 {metrics["session_stats"]["p95"]:.0f} ms / '
            f'{self.devices.runtime_name(metrics["onnx_device"])} · 输入 {metrics["onnx_input"]} / '
            f'{metrics["activity_state"]} / '
            f'{source} / '
            f'{capture_backend}'
            + f" / {metrics.get('capture_color', 'SDR')}"
        )
        self.target_value.setText(
            f'{metrics["target_window"]} / {metrics["target_privilege"]} / '
            f'前台={metrics["target_foreground"]} / '
            f'{metrics["input_result"]}'
        )

    @Slot(str)
    def _on_status(self, status: str) -> None:
        self.status_value.setText(status)
        self.run_state.setText("运行中")
        self.run_state.setStyleSheet("color:#55e0a5; font-weight:800; padding:8px 12px;")

    @Slot(str, str)
    def _on_log(self, level: str, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {level.upper():7s} {message}")

    def _on_session_finished(self) -> None:
        self._session_started = False
        self.stop_button.hide()
        self.start_button.show()
        self._refresh_summary()
        self.static_onnx.setEnabled(True)
        self.run_state.setText("已停止")
        self.run_state.setStyleSheet("color:#8b9aaa; font-weight:800; padding:8px 12px;")
        self.controller = None

    def _start_hotkey_watcher(self) -> None:
        hwnd = wintypes.HWND(int(self.winId()))
        self.hotkey_registered = bool(ctypes.windll.user32.RegisterHotKey(hwnd, 1, 0x4000, 0x7B))
        if not self.hotkey_registered:
            # F12 may already be reserved by Windows or a debugger.
            self._f12_down = False
            self.hotkey_timer = QTimer(self)
            self.hotkey_timer.timeout.connect(self._poll_f12)
            self.hotkey_timer.start(80)

    def _poll_f12(self):
        down = bool(ctypes.windll.user32.GetAsyncKeyState(0x7B) & 0x8000)
        if down and not self._f12_down:
            self.emergency_stop()
        self._f12_down = down

    def nativeEvent(self, event_type, message):
        msg = wintypes.MSG.from_address(int(message))
        if msg.message == 0x0083 and not ctypes.windll.user32.IsZoomed(wintypes.HWND(msg.hWnd)):
            # Keep the wallpaper flush with the outer bounds of the sizing frame.
            return True, 0
        if msg.message == 0x0084 and not (self.isMaximized() or self.isFullScreen()):
            edge = resize_hit(msg)
            if edge:
                return True, edge
        if msg.message == 0x0312 and msg.wParam == 1:
            self.emergency_stop()
            return True, 0
        return super().nativeEvent(event_type, message)

    def closeEvent(self, event) -> None:
        self.emergency_stop()
        if self.controller is not None:
            self.controller.stop()
            self.controller.thread.quit()
            self.controller.thread.wait()
        if self.hotkey_registered:
            ctypes.windll.user32.UnregisterHotKey(wintypes.HWND(int(self.winId())), 1)
        event.accept()


def interface_font():
    font = QFont("Microsoft YaHei UI", 10)
    strategy = QFont.StyleStrategy
    font.setStyleStrategy(strategy.PreferOutline | strategy.PreferAntialias | strategy.NoSubpixelAntialias)
    font.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
    return font


def run() -> int:
    app = QApplication([])
    app.setApplicationName("星湾自动钓鱼助手")
    app.setFont(interface_font())
    window = MainWindow()
    window.show()
    return app.exec()
