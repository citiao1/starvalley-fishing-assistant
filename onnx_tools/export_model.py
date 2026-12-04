from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO weights or specialize a dynamic ONNX graph.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--onnx", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--static", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.static and any(n < 32 or n % 32 for n in args.static):
        parser.error("Both static dimensions must be positive multiples of 32")
    if args.onnx:
        if not args.static:
            parser.error("--onnx requires --static HEIGHT WIDTH")
        import onnx
        from onnxslim import slim
        from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed, fix_output_shapes

        height, width = args.static
        model = onnx.load(str(args.onnx))
        make_input_shape_fixed(model.graph, model.graph.input[0].name, [1, 3, height, width])
        fix_output_shapes(model)
        model = slim(model)
        onnx.checker.check_model(model)
        output = args.output_dir / f"{args.onnx.stem}_{height}x{width}.onnx"
        onnx.save(model, str(output))
    else:
        from ultralytics import YOLO
        from shutil import copy2

        stem = args.weights.stem
        if args.static:
            stem += f"_{args.static[0]}x{args.static[1]}"
        weights = args.output_dir / (stem + ".pt")
        if args.weights.resolve() != weights.resolve():
            copy2(args.weights, weights)
        output = YOLO(str(weights)).export(format="onnx", imgsz=args.static or args.imgsz,
            batch=1, dynamic=not args.static, simplify=bool(args.static), nms=False, opset=17, device="cpu")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
