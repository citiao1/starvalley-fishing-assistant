"""Write Windows executable version metadata from the application version."""
from pathlib import Path
import sys

from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable,
    VarFileInfo, VarStruct, VSVersionInfo,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fishing_assistant import __version__


def main():
    parts = tuple(int(part) for part in __version__.split("."))
    numeric = parts + (0,) * (4 - len(parts))
    name = "星湾自动钓鱼助手"
    info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=numeric, prodvers=numeric, mask=0x3F,
                          flags=0, OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
        kids=[StringFileInfo([StringTable("080404B0", [
            StringStruct("FileDescription", name),
            StringStruct("FileVersion", __version__),
            StringStruct("InternalName", "StarbayFishingAssistant"),
            StringStruct("OriginalFilename", name + ".exe"),
            StringStruct("ProductName", name),
            StringStruct("ProductVersion", "v" + __version__),
        ])]), VarFileInfo([VarStruct("Translation", [2052, 1200])])],
    )
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(str(info), encoding="utf-8")


if __name__ == "__main__":
    main()
