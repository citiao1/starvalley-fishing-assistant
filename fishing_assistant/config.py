from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .feed_region import valid_profiles


def project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", project_root()))
    return project_root()


@dataclass
class AppSettings:
    master_enabled: bool = False
    bite_detection_enabled: bool = True
    auto_reel_enabled: bool = False
    advanced_reel_enabled: bool = True
    advanced_reel_target: str = "hybrid"
    advanced_reel_color_policy: str = "three_color"
    advanced_reel_click_interval_ms: int = 100
    auto_feed_enabled: bool = False
    auto_patrol_enabled: bool = False
    patrol_water_side: str = "auto"
    patrol_sprint_enabled: bool = True
    patrol_turn_sensitivity: float = 1.0
    patrol_stuck_timeout_seconds: float = 2.0
    preview_only: bool = True
    preview_enabled: bool = False
    pause_when_inactive: bool = True
    confidence: float = 0.30
    bite_action_confidence: float = 0.30
    bite_confirm_frames: int = 1
    feed_confirm_frames: int = 3
    feed_min_interval_seconds: float = 0.80
    feed_retry_interval_seconds: float = 0.75
    feed_input_failure_limit: int = 3
    reel_cooldown_seconds: float = 1.5
    inference_result_max_age_seconds: float = 0.30
    inference_fps: float = 10.0
    preview_fps: float = 12.0
    capture_fps: float = 10.0
    capture_buffer: int = 2
    capture_source: str = "game_window"
    feed_regions: dict[str, list[float]] = field(default_factory=dict)
    capture_backend: str = "dxcam"
    capture_color_mode: str = "auto"
    hdr_brightness: int = 100
    static_onnx: bool = False
    window_probe_interval_seconds: float = 0.35
    opencv_threads: int = 1
    yolo_imgsz: int = 768
    use_cuda: bool = True
    input_method: str = "sendinput_scan"
    monitor_index: int = 0
    capture_device_index: int = 0
    onnx_device_id: int = 1
    inference_backend: str = "onnx"
    onnx_provider: str = "auto"


class AppPaths:
    def __init__(self) -> None:
        self.root = project_root()
        self.resources = resource_root()
        self.data_dir = self.root / "app_data"
        self.log_dir = self.data_dir / "logs"
        self.settings_file = self.data_dir / "settings.json"
        self.log_file = self.log_dir / "session.log"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model_path(self) -> Path:
        bundled = self.resources / "models" / "best.pt"
        if bundled.exists():
            return bundled
        return self.root / "runs" / "fishing_yolo11n_v1" / "weights" / "best.pt"

    @property
    def onnx_model_path(self) -> Path:
        bundled = self.resources / "models" / "best.onnx"
        if bundled.exists():
            return bundled
        return self.root / "models" / "best.onnx"

    @property
    def patrol_landmark_model_path(self) -> Path:
        bundled = self.resources / "models" / "patrol_landmarks.onnx"
        if bundled.exists():
            return bundled
        return self.root / "models" / "patrol_landmarks.onnx"

    def selected_model(self, settings: AppSettings) -> Path:
        if settings.inference_backend != "onnx":
            return self.model_path
        if settings.static_onnx:
            return self.resources / "models" / "best_448x768.onnx"
        return self.onnx_model_path

    @property
    def icon_path(self) -> Path:
        return self.resources / "assets" / "app_icon.ico"

    @property
    def zero_template_path(self) -> Path:
        return self.resources / "templates" / "feed_red_0.png"

    @property
    def nonzero_template_path(self) -> Path:
        return self.resources / "templates" / "feed_red_2.png"


def load_settings(paths: AppPaths) -> AppSettings:
    defaults = asdict(AppSettings())
    loaded_values: dict[str, object] = {}
    try:
        if paths.settings_file.exists():
            values = json.loads(paths.settings_file.read_text(encoding="utf-8"))
            if isinstance(values, dict):
                loaded_values = values
                defaults.update(
                    {key: value for key, value in values.items() if key in defaults}
                )
    except (OSError, TypeError, ValueError):
        pass

    backend = os.environ.get("FISHING_ASSISTANT_BACKEND", "").strip().lower()
    provider = os.environ.get("FISHING_ASSISTANT_ONNX_PROVIDER", "").strip().lower()
    _migrate_legacy_performance_defaults(defaults, loaded_values)
    if backend in {"pytorch", "onnx"}:
        defaults["inference_backend"] = backend
    if provider in {"auto", "cuda", "directml", "cpu"}:
        defaults["onnx_provider"] = provider
    for key in (
        "master_enabled",
        "bite_detection_enabled",
        "auto_reel_enabled",
        "advanced_reel_enabled",
        "auto_feed_enabled",
        "auto_patrol_enabled",
        "patrol_sprint_enabled",
        "preview_only",
        "preview_enabled",
        "pause_when_inactive",
        "use_cuda",
        "static_onnx",
    ):
        defaults[key] = _coerce_bool(defaults[key], defaults[key])
    defaults["capture_backend"] = _safe_choice(defaults["capture_backend"], {"auto", "wgc", "mss", "dxcam"}, "auto")
    defaults["capture_color_mode"] = _safe_choice(defaults["capture_color_mode"], {"auto", "hdr", "sdr"}, "auto")
    defaults["hdr_brightness"] = _bounded_int(defaults["hdr_brightness"], 50, 150, 100)
    defaults["advanced_reel_target"] = _safe_choice(defaults["advanced_reel_target"], {"hybrid", "line"}, "hybrid")
    defaults["advanced_reel_color_policy"] = _safe_choice(defaults["advanced_reel_color_policy"], {"red_only", "three_color"}, "three_color")
    defaults["capture_source"] = _safe_choice(
        defaults["capture_source"],
        {"game_window", "monitor"},
        "game_window",
    )
    defaults["inference_backend"] = _safe_choice(
        defaults["inference_backend"],
        {"pytorch", "onnx"},
        "onnx",
    )
    defaults["onnx_provider"] = _safe_choice(
        defaults["onnx_provider"],
        {"auto", "cuda", "directml", "cpu"},
        "auto",
    )
    defaults["input_method"] = _safe_choice(
        defaults["input_method"],
        {
            "sendinput_scan",
            "sendinput_hybrid",
            "sendinput_raw_scan",
            "sendinput_vk",
            "postmessage",
        },
        "sendinput_scan",
    )
    defaults["confidence"] = _bounded_float(defaults["confidence"], 0.005, 0.99, AppSettings.confidence)
    defaults["bite_action_confidence"] = _bounded_float(
        defaults["bite_action_confidence"],
        0.02,
        0.99,
        AppSettings.bite_action_confidence,
    )
    defaults["bite_confirm_frames"] = _bounded_int(
        defaults["bite_confirm_frames"],
        1,
        10,
        1,
    )
    defaults["advanced_reel_click_interval_ms"] = _bounded_int(
        defaults["advanced_reel_click_interval_ms"], 50, 1000, 100,
    )
    defaults["feed_confirm_frames"] = _bounded_int(
        defaults["feed_confirm_frames"],
        1,
        10,
        3,
    )
    defaults["feed_min_interval_seconds"] = _bounded_float(
        defaults["feed_min_interval_seconds"],
        0.2,
        1.0,
        AppSettings.feed_min_interval_seconds,
    )
    defaults["feed_retry_interval_seconds"] = _bounded_float(
        defaults["feed_retry_interval_seconds"],
        0.2,
        3.0,
        AppSettings.feed_retry_interval_seconds,
    )
    defaults["feed_input_failure_limit"] = _bounded_int(
        defaults["feed_input_failure_limit"],
        1,
        10,
        3,
    )
    defaults["reel_cooldown_seconds"] = _bounded_float(
        defaults["reel_cooldown_seconds"],
        0.2,
        10.0,
        1.5,
    )
    defaults["inference_result_max_age_seconds"] = _bounded_float(
        defaults["inference_result_max_age_seconds"],
        0.1,
        1.0,
        0.3,
    )
    defaults["inference_fps"] = _bounded_float(
        defaults["inference_fps"],
        1.0,
        60.0,
        10.0,
    )
    defaults["preview_fps"] = _bounded_float(
        defaults["preview_fps"],
        5.0,
        30.0,
        12.0,
    )
    defaults["capture_fps"] = _bounded_float(defaults["capture_fps"], 5.0, 60.0, 10.0)
    defaults["capture_buffer"] = _bounded_int(defaults["capture_buffer"], 1, 8, 2)
    defaults["window_probe_interval_seconds"] = _bounded_float(
        defaults["window_probe_interval_seconds"],
        0.25,
        2.0,
        0.35,
    )
    defaults["opencv_threads"] = _bounded_int(defaults["opencv_threads"], 1, 8, 1)
    defaults["monitor_index"] = _bounded_int(defaults["monitor_index"], 0, 16, 0)
    defaults["capture_device_index"] = _bounded_int(
        defaults["capture_device_index"],
        0,
        16,
        0,
    )
    defaults["onnx_device_id"] = _bounded_int(defaults["onnx_device_id"], 0, 16, 1)
    defaults["yolo_imgsz"] = _bounded_int(defaults["yolo_imgsz"], 320, 1280, 768)
    defaults["patrol_water_side"] = _safe_choice(
        defaults["patrol_water_side"], {"auto", "left", "right"}, "auto"
    )
    defaults["patrol_turn_sensitivity"] = _bounded_float(
        defaults["patrol_turn_sensitivity"], 0.2, 3.0, 1.0
    )
    defaults["patrol_stuck_timeout_seconds"] = _bounded_float(
        defaults["patrol_stuck_timeout_seconds"], 1.0, 8.0, 2.0
    )
    defaults["feed_regions"] = valid_profiles(defaults["feed_regions"])
    return AppSettings(**defaults)


def save_settings(paths: AppPaths, settings: AppSettings) -> None:
    paths.settings_file.write_text(
        json.dumps(asdict(settings), ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


def _bounded_int(value: object, lower: int, upper: int, fallback: int) -> int:
    try:
        return max(lower, min(upper, int(value)))
    except (TypeError, ValueError):
        return fallback


def _coerce_bool(value: object, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return fallback


def _safe_choice(value: object, choices: set[str], fallback: str) -> str:
    normalized = str(value).strip().lower()
    return normalized if normalized in choices else fallback


def _migrate_legacy_performance_defaults(
    values: dict[str, object],
    loaded: dict[str, object],
) -> None:
    """Move pre-window-capture settings to the current low-impact baseline."""
    if "capture_source" in loaded or not loaded:
        return
    if "preview_enabled" not in loaded:
        values["preview_enabled"] = False
    if "capture_fps" not in loaded:
        values["capture_fps"] = 10.0
    if loaded.get("inference_fps") in {25, 30, 25.0, 30.0}:
        values["inference_fps"] = 10.0
    if loaded.get("yolo_imgsz") in {960, 1280, 960.0, 1280.0}:
        values["yolo_imgsz"] = 768
    if "inference_backend" not in loaded:
        values["inference_backend"] = "onnx"
    if "onnx_provider" not in loaded:
        values["onnx_provider"] = "auto"


def _bounded_float(
    value: object,
    lower: float,
    upper: float,
    fallback: float,
) -> float:
    try:
        return max(lower, min(upper, float(value)))
    except (TypeError, ValueError):
        return fallback
