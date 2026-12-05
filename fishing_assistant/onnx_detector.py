from __future__ import annotations

import gc
import os
import hashlib
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class OnnxBiteDetector:
    """ONNX Runtime detector matching the current YOLO preprocessing contract."""

    def __init__(
        self,
        model_path: Path,
        confidence: float,
        image_size: int,
        use_cuda: bool,
        dll_search_paths: tuple[Path, ...] = (),
        execution_provider: str = "auto",
        device_id: int = 0,
    ) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.image_size = image_size
        self.use_cuda = use_cuda
        self.dll_search_paths = dll_search_paths
        self.execution_provider = execution_provider
        self.device_id = max(0, int(device_id))
        self.session: Any = None
        self.frame_size = (1920, 1080)
        self.requested_device_id = self.device_id
        self.input_name = ""
        self.device = "cpu"
        self._dll_handles: list[Any] = []
        self.last_input_shape = ()
        self.last_timing: dict[str, float] = {}
        self.input_shape: tuple[Any, ...] = ()
        self.output_shapes: list[tuple[Any, ...]] = []
        self.model_sha256 = ""
        self.last_error = ""
        self.auto_selection_note = ""
        self._dll_paths: set[str] = set()

    def load(self) -> str:
        if not self.model_path.exists():
            raise FileNotFoundError(f"找不到 ONNX 权重: {self.model_path}")
        requested_device_id = self.device_id
        fallback_message = ""
        if self.execution_provider == "auto":
            return self._load_auto()
        try:
            self._open_session()
        except Exception as exc:
            if (
                self.execution_provider in {"cuda", "directml"}
                and self.device_id != 0
            ):
                fallback_message = (
                    f"device_id={requested_device_id} 加载失败，尝试 device_id=0："
                    f"{type(exc).__name__}: {exc}"
                )
                self.device_id = 0
                try:
                    self._open_session()
                except Exception:
                    self.device_id = requested_device_id
                    raise
            else:
                raise
        self.last_error = fallback_message
        providers = ", ".join(self.session.get_providers())
        self.model_sha256 = _sha256_file(self.model_path)
        return (
            f"ONNX 模型已加载: {self.model_path.name} / "
            f"requested={self.execution_provider} / "
            f"device={self.device} / device_id={self.device_id} / "
            f"providers={providers} / "
            f"input={self.input_shape} / sha256={self.model_sha256[:16]}"
            + (
                f" / {self.auto_selection_note}"
                if self.auto_selection_note
                else ""
            )
        )

    def _load_auto(self) -> str:
        candidates: list[tuple[OnnxBiteDetector, float]] = []
        requested_device_id = self.device_id
        self.auto_selection_note = ""
        width, height = self.benchmark_frame_size()
        frame = np.random.default_rng(20261004).integers(0, 256, (height, width, 3), dtype=np.uint8)
        for provider, device_id in (
            ("directml", requested_device_id),
            ("cpu", 0),
        ):
            candidate = OnnxBiteDetector(
                self.model_path,
                self.confidence,
                self.image_size,
                self.use_cuda,
                dll_search_paths=self.dll_search_paths,
                execution_provider=provider,
                device_id=device_id,
            )
            candidate.frame_size = self.frame_size
            try:
                candidate.load()
                candidate.warmup()
                samples = [
                    candidate._benchmark_session(frame)
                    for _ in range(3)
                ]
                candidates.append((candidate, statistics.median(samples)))
            except Exception as exc:
                candidate.session = None
                self.auto_selection_note = (
                    f"auto跳过 {provider}: {type(exc).__name__}: {exc}"
                )

        if not candidates:
            raise RuntimeError("auto provider 没有可用的 ONNX Runtime 后端")
        selected, selected_ms = min(candidates, key=lambda item: item[1])
        cpu_candidate = next(
            ((candidate, elapsed) for candidate, elapsed in candidates if candidate.device == "cpu"),
            None,
        )
        directml_candidate = next(
            (
                (candidate, elapsed)
                for candidate, elapsed in candidates
                if candidate.device.startswith("directml")
            ),
            None,
        )
        if (
            cpu_candidate is not None
            and directml_candidate is not None
            and directml_candidate[1] > cpu_candidate[1] * 0.80
        ):
            # A small synthetic benchmark advantage is not worth adding GPU
            # contention to the game. Require a clear DirectML win.
            selected, selected_ms = cpu_candidate
            self.auto_selection_note = (
                f"auto保护游戏帧时间，CPU={cpu_candidate[1]:.1f} ms，"
                f"DirectML={directml_candidate[1]:.1f} ms"
            )
        for candidate, _ in candidates:
            if candidate is not selected:
                candidate.session = None

        gc.collect()
        self.session = selected.session
        self.input_name = selected.input_name
        self.input_shape = selected.input_shape
        self.output_shapes = selected.output_shapes
        self.device = selected.device
        self.device_id = selected.device_id
        self.model_sha256 = selected.model_sha256
        self.last_error = ""
        if not self.auto_selection_note:
            self.auto_selection_note = (
                f"auto选择 {selected.device}，session p50={selected_ms:.1f} ms"
            )
        return (
            f"ONNX 模型已加载: {self.model_path.name} / "
            f"requested=auto / device={self.device} / "
            f"device_id={self.device_id} / "
            f"providers={', '.join(self.session.get_providers())} / "
            f"input={self.input_shape} / sha256={self.model_sha256[:16]} / "
            f"{self.auto_selection_note}"
        )

    def _open_session(self) -> None:
        import onnxruntime as ort

        for path in self.dll_search_paths:
            if path.exists() and hasattr(os, "add_dll_directory"):
                path_text = str(path)
                if path_text not in self._dll_paths:
                    self._dll_handles.append(os.add_dll_directory(path_text))
                    self._dll_paths.add(path_text)
            existing = os.environ.get("PATH", "").split(os.pathsep)
            if path.is_dir() and os.path.normcase(str(path)) not in {os.path.normcase(p) for p in existing}:
                os.environ["PATH"] = os.pathsep.join([str(path), *existing])

        provider_name = {
            "cuda": "CUDAExecutionProvider",
            "directml": "DmlExecutionProvider",
            "cpu": "CPUExecutionProvider",
        }.get(
            self.execution_provider if self.use_cuda or self.execution_provider != "cuda" else "cpu",
            "CPUExecutionProvider",
        )
        requested = (
            [
                (
                    provider_name,
                    {"device_id": self.device_id},
                ),
                "CPUExecutionProvider",
            ]
            if provider_name != "CPUExecutionProvider"
            else ["CPUExecutionProvider"]
        )
        session_options = ort.SessionOptions()
        # Keep CPU fallback/inference from creating a large burst of worker
        # threads that can compete with the game render thread.
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if provider_name == "DmlExecutionProvider":
            session_options.enable_mem_pattern = False
        new_session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=requested,
        )
        input_info = new_session.get_inputs()[0]
        input_name = input_info.name
        input_shape = tuple(input_info.shape)
        output_shapes = [tuple(item.shape) for item in new_session.get_outputs()]
        active = new_session.get_providers()
        active_provider = next(
            (
                name
                for name in (
                    provider_name,
                    "CPUExecutionProvider",
                )
                if name in active
            ),
            "CPUExecutionProvider",
        )
        device_name = {
            "CUDAExecutionProvider": "cuda",
            "DmlExecutionProvider": "directml",
            "CPUExecutionProvider": "cpu",
        }[active_provider]
        old_session = self.session
        self.session = new_session
        self.input_name = input_name
        self.input_shape = input_shape
        self.output_shapes = output_shapes
        self.device = f"{device_name}:{self.device_id}" if device_name != "cpu" else "cpu"
        self.actual_provider = device_name
        if old_session is not None:
            del old_session
        self.last_error = ""

    def configure(
        self,
        confidence: float,
        use_cuda: bool,
        image_size: int,
        execution_provider: str,
        device_id: int,
    ) -> bool:
        previous_values = (
            self.confidence,
            self.use_cuda,
            self.image_size,
            self.execution_provider,
            self.device_id,
            self.device,
        )
        previous_device = (
            self.device,
            self.image_size,
            self.execution_provider,
            self.device_id,
        )
        self.confidence = confidence
        self.image_size = int(image_size)
        self.use_cuda = use_cuda
        self.execution_provider = execution_provider
        requested_id = max(0, int(device_id))
        rebuild = (
            self.session is None or execution_provider != previous_values[3]
            or requested_id != self.requested_device_id
            or (execution_provider == "cuda" and use_cuda != previous_values[1])
        )
        old_session = (self.session, self.input_name, self.input_shape, self.output_shapes)
        try:
            if rebuild:
                self.device_id = requested_id
                if execution_provider == "auto":
                    self._load_auto()
                else:
                    self._open_session()
            if rebuild or self.image_size != previous_values[2]:
                self.warmup()
        except Exception as exc:
            (self.confidence, self.use_cuda, self.image_size, self.execution_provider,
             self.device_id, self.device) = previous_values
            self.session, self.input_name, self.input_shape, self.output_shapes = old_session
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.requested_device_id = requested_id
        self.last_error = ""
        return (
            self.device,
            self.image_size,
            self.execution_provider,
            self.device_id,
        ) != previous_device

    def benchmark_frame_size(self) -> tuple[int, int]:
        width, height = self.frame_size
        scaled_width = min(self.image_size, width)
        return scaled_width, max(1, round(scaled_width * height / width))

    def _benchmark_session(self, frame: np.ndarray) -> float:
        started = time.perf_counter()
        self.detect(frame)
        return (time.perf_counter() - started) * 1000

    def warmup(self) -> float:
        if self.session is None:
            return 0.0
        width, height = self.benchmark_frame_size()
        image = self._letterbox(np.zeros((height, width, 3), dtype=np.uint8))[0]
        height, width = image.shape[:2]
        tensor = np.zeros((1, 3, height, width), dtype=np.float32)
        started = time.perf_counter()
        self.session.run(None, {self.input_name: tensor})
        return (time.perf_counter() - started) * 1000

    def detect(
        self,
        frame: np.ndarray,
    ) -> tuple[list[tuple[int, int, int, int, float]], float]:
        if self.session is None:
            return [], 0.0

        started = time.perf_counter()
        timing: dict[str, float] = {}
        stage_started = time.perf_counter()
        image, gain, pad_x, pad_y = self._letterbox(frame)
        timing["letterbox_ms"] = (time.perf_counter() - stage_started) * 1000
        stage_started = time.perf_counter()
        tensor = cv2.dnn.blobFromImage(image, 1.0 / 255.0, swapRB=True, crop=False)
        timing["tensor_ms"] = (time.perf_counter() - stage_started) * 1000
        stage_started = time.perf_counter()
        self.last_input_shape = tensor.shape
        outputs = self.session.run(None, {self.input_name: tensor})
        timing["session_ms"] = (time.perf_counter() - stage_started) * 1000
        stage_started = time.perf_counter()
        prediction = np.asarray(outputs[0])
        if prediction.ndim == 3:
            prediction = prediction[0]
        if prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.transpose(1, 0)
        if prediction.shape[1] < 5:
            timing["postprocess_ms"] = (time.perf_counter() - stage_started) * 1000
            timing["total_ms"] = (time.perf_counter() - started) * 1000
            self.last_timing = timing
            return [], 0.0

        boxes_xywh = prediction[:, :4]
        class_scores = prediction[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_scores)), class_ids]
        keep = (class_ids == 0) & (scores >= self.confidence)
        if not np.any(keep):
            timing["postprocess_ms"] = (time.perf_counter() - stage_started) * 1000
            timing["total_ms"] = (time.perf_counter() - started) * 1000
            self.last_timing = timing
            return [], 0.0

        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]
        boxes: list[list[int]] = []
        for cx, cy, width, height in boxes_xywh:
            x1 = (float(cx) - float(width) / 2 - pad_x) / gain
            y1 = (float(cy) - float(height) / 2 - pad_y) / gain
            x2 = (float(cx) + float(width) / 2 - pad_x) / gain
            y2 = (float(cy) + float(height) / 2 - pad_y) / gain
            boxes.append(
                [
                    max(0, round(x1)),
                    max(0, round(y1)),
                    max(0, round(x2 - x1)),
                    max(0, round(y2 - y1)),
                ]
            )

        selected = cv2.dnn.NMSBoxes(
            boxes,
            [float(score) for score in scores],
            self.confidence,
            0.7,
        )
        detections: list[tuple[int, int, int, int, float]] = []
        for raw_index in selected:
            index = int(np.asarray(raw_index).reshape(-1)[0])
            x, y, width, height = boxes[index]
            detections.append(
                (
                    x,
                    y,
                    min(frame.shape[1], x + width),
                    min(frame.shape[0], y + height),
                    float(scores[index]),
                )
            )
        detections.sort(key=lambda item: item[4], reverse=True)
        detections = detections[:5]
        timing["postprocess_ms"] = (time.perf_counter() - stage_started) * 1000
        timing["total_ms"] = (time.perf_counter() - started) * 1000
        self.last_timing = timing
        return detections, max((item[4] for item in detections), default=0.0)

    def detect_multiclass(
        self,
        frame: np.ndarray,
        class_ids_filter: set[int] | None = None,
    ) -> list[tuple[int, int, int, int, int, float]]:
        """Run multi-class YOLO detection and return (class_id, x1, y1, x2, y2, score)."""
        if self.session is None or frame is None or frame.size == 0:
            return []

        image, gain, pad_x, pad_y = self._letterbox(frame)
        tensor = cv2.dnn.blobFromImage(image, 1.0 / 255.0, swapRB=True, crop=False)
        outputs = self.session.run(None, {self.input_name: tensor})
        prediction = np.asarray(outputs[0])
        if prediction.ndim == 3:
            prediction = prediction[0]
        if prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.transpose(1, 0)
        if prediction.shape[1] < 5:
            return []

        boxes_xywh = prediction[:, :4]
        class_scores = prediction[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_scores)), class_ids]
        keep = scores >= self.confidence
        if class_ids_filter is not None:
            keep &= np.isin(class_ids, list(class_ids_filter))
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        scores = scores[keep]

        detections: list[tuple[int, int, int, int, int, float]] = []
        for cls_id in np.unique(class_ids):
            cls_mask = class_ids == cls_id
            cls_boxes_xywh = boxes_xywh[cls_mask]
            cls_scores = scores[cls_mask]
            boxes: list[list[int]] = []
            for cx, cy, width, height in cls_boxes_xywh:
                x1 = (float(cx) - float(width) / 2 - pad_x) / gain
                y1 = (float(cy) - float(height) / 2 - pad_y) / gain
                x2 = (float(cx) + float(width) / 2 - pad_x) / gain
                y2 = (float(cy) + float(height) / 2 - pad_y) / gain
                boxes.append(
                    [
                        max(0, round(x1)),
                        max(0, round(y1)),
                        max(1, round(x2 - x1)),
                        max(1, round(y2 - y1)),
                    ]
                )
            selected = cv2.dnn.NMSBoxes(
                boxes,
                [float(s) for s in cls_scores],
                self.confidence,
                0.55,
            )
            for raw_index in selected:
                index = int(np.asarray(raw_index).reshape(-1)[0])
                x, y, width, height = boxes[index]
                detections.append(
                    (
                        int(cls_id),
                        x,
                        y,
                        min(frame.shape[1], x + width),
                        min(frame.shape[0], y + height),
                        float(cls_scores[index]),
                    )
                )
        detections.sort(key=lambda item: item[5], reverse=True)
        return detections[:8]

    def _letterbox(
        self,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float]:
        height, width = frame.shape[:2]
        target_height, target_width = self._target_input_size()
        gain = min(target_width / width, target_height / height)
        resized_width = round(width * gain)
        resized_height = round(height * gain)
        pad_width = target_width - resized_width
        pad_height = target_height - resized_height
        if not self._has_fixed_input_shape():
            stride = 32
            pad_width %= stride
            pad_height %= stride
        left = pad_width / 2
        top = pad_height / 2

        if (width, height) != (resized_width, resized_height):
            frame = cv2.resize(
                frame,
                (resized_width, resized_height),
                interpolation=cv2.INTER_LINEAR,
            )
        border_left = round(left - 0.1)
        border_right = round(left + 0.1)
        border_top = round(top - 0.1)
        border_bottom = round(top + 0.1)
        frame = cv2.copyMakeBorder(
            frame,
            border_top,
            border_bottom,
            border_left,
            border_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return frame, gain, left, top

    def _has_fixed_input_shape(self) -> bool:
        return (
            len(self.input_shape) == 4
            and isinstance(self.input_shape[2], int)
            and isinstance(self.input_shape[3], int)
        )

    def _target_input_size(self) -> tuple[int, int]:
        if self._has_fixed_input_shape():
            return int(self.input_shape[2]), int(self.input_shape[3])
        return self.image_size, self.image_size

    @staticmethod
    def resize_for_inference(
        frame: np.ndarray,
        max_width: int = 960,
    ) -> tuple[np.ndarray, float, float]:
        height, width = frame.shape[:2]
        if width <= max_width:
            return frame, 1.0, 1.0
        target_width = max_width
        target_height = max(1, round(height * target_width / width))
        resized = cv2.resize(
            frame,
            (target_width, target_height),
            interpolation=cv2.INTER_LINEAR,
        )
        return resized, width / target_width, height / target_height


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
