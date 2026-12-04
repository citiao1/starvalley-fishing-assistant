"""Build a self-contained offline installer from a finished ONNX Auto build."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "星湾自动钓鱼助手"


def compile_setup(tag, portable, tmp, output, smoke_dir=None):
    clean_settings = tmp / "settings.json"
    clean_settings.write_text('{"capture_backend":"dxcam"}\n', encoding="utf-8")
    receipt = tmp / "receipt.txt"
    receipt.write_text(tag, encoding="ascii")
    compiler = (os.environ.get("INNO_ISCC") or shutil.which("ISCC.exe") or
                ROOT / "build/inno/nuget673/tools/ISCC.exe")
    if not Path(compiler).is_file():
        raise FileNotFoundError("请安装 Inno Setup 6.7.3 或更高版本，并用 INNO_ISCC 指定 ISCC.exe")
    file_version = ".".join((tag[1:].split(".") + ["0"] * 4)[:4])
    args=[str(compiler), "/Qp", f"/O{output}", f"/DVersion={tag[1:]}",
                    f"/DFileVersion={file_version}",
                    f"/DPortable={portable}",
                    f"/DCleanSettings={clean_settings}", f"/DReceipt={receipt}",
                    str(ROOT / "release_tools/Starbay.iss")]
    if smoke_dir is not None:
        args.insert(1,f"/DSmokeDir={smoke_dir}")
    subprocess.run(args, check=True)


def build(tag, setup_only=False, portable_path=None):
    if not re.fullmatch(r"v\d+\.\d+(?:\.\d+)?", tag):
        raise ValueError("标签格式应为 v主版本.次版本 或 v主版本.次版本.修订号")
    portable = Path(portable_path).resolve() if portable_path else ROOT / "发布版" / NAME
    exe = portable / (NAME + ".exe")
    releases = ROOT / "发布版/Release"
    releases.mkdir(exist_ok=True)
    target = releases / tag
    if not all(path.is_file() for path in (
        exe, portable / "_internal/models/best.onnx", portable / "_internal/models/best_448x768.onnx",
        portable / "_internal/templates/feed_red_0.png", portable / "_internal/templates/feed_red_2.png",
    )):
        raise FileNotFoundError("请先构建完整的 ONNX Auto 主程序")
    if setup_only:
        if not target.is_dir():
            raise FileNotFoundError(target)
        with tempfile.TemporaryDirectory(dir=releases) as work:
            tmp = Path(work)
            compile_setup(tag, portable, tmp, tmp)
            (tmp / "Starbay-Fishing-Setup.exe").replace(target / "Starbay-Fishing-Setup.exe")
        print(target)
        return
    if target.exists():
        raise FileExistsError(f"该版本已生成，请使用新标签或另行保管原产物：{target}")
    with tempfile.TemporaryDirectory(dir=releases) as work:
        tmp = Path(work)
        output = tmp / "assets"
        output.mkdir()
        compile_setup(tag, portable, tmp, output)
        output.rename(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--setup-only", action="store_true", help="为已有版本目录重建单文件离线安装器")
    parser.add_argument("--portable", type=Path, help="已完成验收的便携程序目录")
    args = parser.parse_args()
    build(args.tag, args.setup_only, args.portable)
