import os
import sys
from pathlib import Path

os.environ.setdefault("FISHING_ASSISTANT_BACKEND", "onnx")
if getattr(sys, "frozen", False):
    suffix = Path(sys.executable).stem.rsplit("_", 1)[-1]
    if suffix in {"cuda", "directml"}:
        os.environ.setdefault("FISHING_ASSISTANT_ONNX_PROVIDER", suffix)

from run_app import run

if __name__ == "__main__":
    if sys.argv[1:2] == ["--diagnose"]:
        from fishing_assistant.diagnostics import main
        raise SystemExit(main(sys.argv[2:]))
    raise SystemExit(run())
