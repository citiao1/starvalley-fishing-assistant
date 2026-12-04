"""Read-only performance isolation. No DetectionWorker or input delivery is started."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .config import AppPaths, load_settings
from .engine import ScreenCapture
from .input_control import WindowsInputController
from .onnx_detector import OnnxBiteDetector


def percentiles(samples):
    if not samples:
        return {"p50": None, "p95": None}
    return dict(zip(("p50", "p95"), map(float, np.percentile(samples, [50, 95]))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("capture_only", "inference_only", "capture_and_inference", "preview_only", "hdr_selftest"))
    parser.add_argument("--image", type=Path, help="Use a local fixture instead of the game")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--fps", type=int, default=10, choices=range(1, 61))
    parser.add_argument("--capture-backend", choices=("auto", "wgc", "dxcam", "mss"), default="auto")
    parser.add_argument("--provider", choices=("auto", "cpu", "directml", "cuda"), default="cpu")
    parser.add_argument("--device-id", type=int, default=1)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "hdr_selftest":
        output = args.output or Path.cwd() / "hdr_selftest.json"
        try:
            from .hdr_selftest import run
            report = run()
        except Exception as exc:
            report = dict(mode=args.mode, status="error", error=repr(exc),
                          screen_capture=False, game_input=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0 if report["status"] == "ok" else 1
    if args.seconds <= 0 or (args.mode == "inference_only" and not args.image):
        parser.error("Supply positive --seconds and a local --image for inference_only")
    paths = AppPaths()
    settings = load_settings(paths)
    settings.static_onnx = args.static
    settings.inference_backend = "onnx"
    cv2.setNumThreads(settings.opencv_threads)
    output = args.output or paths.log_dir / f"diagnostic_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    report = dict(mode=args.mode, source="image" if args.image else "game_window", capture_backend=None,
                  capture_device=None, capture_output=None, onnx_provider=None, onnx_device_id=None,
                  onnx_input_shape=None, frames=0, inference_skipped=0, stale_action_skips=0, status="ok")
    samples = defaultdict(list)
    capture = detector = window = None
    infer = args.mode in {"inference_only", "capture_and_inference"}
    try:
        fixture = None
        if args.image:
            fixture = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if fixture is None:
                raise ValueError(f"无法读取图片 {args.image}")
        else:
            reader = WindowsInputController()
            capture = ScreenCapture(0, reader, capture_fps=args.fps, capture_backend=args.capture_backend)
            capture.prepare()
        if infer:
            detector = OnnxBiteDetector(paths.selected_model(settings), settings.confidence, settings.yolo_imgsz,
                                        settings.use_cuda, execution_provider=args.provider, device_id=args.device_id)
            if fixture is not None:
                detector.frame_size = (fixture.shape[1], fixture.shape[0])
            detector.load()
            detector.warmup()
            report.update(onnx_provider=detector.device, onnx_device_id=detector.device_id)
        if args.mode == "preview_only":
            from PySide6.QtCore import Qt
            from PySide6.QtGui import QImage, QPixmap
            from PySide6.QtWidgets import QApplication, QLabel
            app = QApplication.instance() or QApplication([])
            window = QLabel()
            window.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
            window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            window.resize(768, 432)
            window.show()
        start = deadline = time.monotonic()
        while deadline - start < args.seconds:
            time.sleep(max(0.0, deadline - time.monotonic()))
            deadline += 1 / args.fps
            if window is not None:
                app.processEvents()
                if not window.isVisible():
                    break
            stamp = time.monotonic()
            if capture:
                info = reader.refresh_target()
                if not (info.valid and info.is_foreground and not info.is_minimized):
                    capture.pause()
                    continue
                if not capture.resolve_target_region(info) or not capture.start():
                    continue
                stamp = time.monotonic()
                frame = capture.grab()
                samples["capture_ms"].append((time.monotonic() - stamp) * 1000)
                stamp = capture.captured_at
                report.update(capture_backend=capture.actual_backend, capture_device=capture.actual_device,
                              capture_output=capture.actual_output, capture_error=capture.backend_error)
            else:
                frame = fixture
            if frame is None:
                continue
            report["frames"] += 1
            if infer:
                before = time.monotonic()
                image, _, _ = detector.resize_for_inference(frame, detector.image_size)
                samples["resize_ms"].append((time.monotonic() - before) * 1000)
                detector.detect(image)
                report["onnx_input_shape"] = detector.last_input_shape
                for name, ms in detector.last_timing.items():
                    samples[name].append(ms)
                samples["result_age_ms"].append((time.monotonic() - stamp) * 1000)
            if window is not None:
                before = time.monotonic()
                scale = min(window.width()/frame.shape[1], window.height()/frame.shape[0])
                small = cv2.resize(frame, (max(1,round(frame.shape[1]*scale)), max(1,round(frame.shape[0]*scale))))
                qimage = QImage(small.data, small.shape[1], small.shape[0], small.strides[0], QImage.Format.Format_BGR888)
                window.setPixmap(QPixmap.fromImage(qimage))
                app.processEvents()
                samples["preview_ms"].append((time.monotonic() - before) * 1000)
            overrun = time.monotonic() - deadline
            if overrun > 0:
                missed = int(overrun * args.fps) + 1
                if infer:
                    report["inference_skipped"] += missed
                deadline += missed / args.fps
        if not report["frames"]:
            raise RuntimeError("没有采到有效帧；请检查游戏前台状态及所选后端")
    except Exception as exc:
        report.update(status="error", error=str(exc))
    finally:
        if capture:
            capture.close()
        if window is not None:
            window.close()
        report["stages_ms"] = {name: percentiles(values) for name, values in samples.items()}
        report["result_age_p95_ms"] = percentiles(samples["result_age_ms"])["p95"]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["status"] == "ok" else 1
