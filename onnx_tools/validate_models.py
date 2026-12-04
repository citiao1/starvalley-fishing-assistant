"""Evaluate class-0 bite detections at one confidence and IoU threshold."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fishing_assistant.onnx_detector import OnnxBiteDetector


def overlap(box, target):
    x1, y1 = max(box[0], target[0]), max(box[1], target[1])
    x2, y2 = min(box[2], target[2]), min(box[3], target[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    target_area = (target[2] - target[0]) * (target[3] - target[1])
    return inter / max(1, area + target_area - inter)


def evaluate(detector, model, images, labels, provider):
    d = detector(model, 0.15, 768, True, execution_provider=provider, device_id=1)
    d.load()
    if provider == "directml" and d.device != "directml:1":
        raise RuntimeError(f"Requested DirectML:1 but got {d.device}")
    d.warmup()
    tp = fp = fn = 0
    matched = []
    elapsed = []
    for path in images:
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        truth = []
        for line in (labels / (path.stem + ".txt")).read_text().splitlines():
            cls, x, y, bw, bh = map(float, line.split())
            if cls == 0:
                truth.append(((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h))
        start = time.perf_counter()
        image, sx, sy = d.resize_for_inference(frame, 768)
        boxes, _ = d.detect(image)
        elapsed.append((time.perf_counter() - start) * 1000)
        for x1, y1, x2, y2, conf in sorted(boxes, key=lambda b: -b[4]):
            ious = [overlap((x1*sx, y1*sy, x2*sx, y2*sy), b) for b in truth]
            if ious and max(ious) >= 0.5:
                idx = int(np.argmax(ious))
                matched.append(ious[idx])
                truth.pop(idx)
                tp += 1
            else:
                fp += 1
        fn += len(truth)
    return dict(model=model.name, device=d.device, images=len(images), tp=tp, fp=fp, fn=fn,
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), mean_matched_iou=float(np.mean(matched)) if matched else None,
                p50_ms=float(np.percentile(elapsed,50)), p95_ms=float(np.percentile(elapsed,95)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = sorted(p for p in (ROOT/"dataset_final/images/val").iterdir() if p.suffix.lower() in {".jpg",".png",".jpeg"})
    if not images:
        raise ValueError("Validation split is empty")
    cv2.setNumThreads(1)
    cases = [(OnnxBiteDetector, model, provider) for model in (ROOT/"models/best.onnx", ROOT/"models/best_448x768.onnx") for provider in ("cpu", "directml")]
    if args.baseline_root:
        spec = importlib.util.spec_from_file_location("baseline_detector", args.baseline_root/"fishing_assistant/onnx_detector.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cases.insert(0, (module.OnnxBiteDetector, args.baseline_root/"models/best.onnx", "cpu"))
    results = []
    for detector, model, provider in cases:
        row = evaluate(detector, model, images, ROOT/"dataset_final/labels/val", provider)
        row["implementation"] = detector.__module__
        results.append(row)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(row, flush=True)


if __name__ == "__main__":
    main()
