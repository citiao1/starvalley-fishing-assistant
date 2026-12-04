"""Hardware labels keyed by the same ordinals the capture and inference backends use."""
import ctypes
import logging
import platform
import winreg
from dataclasses import dataclass, field

import mss

log = logging.getLogger(__name__)


def _monitor_model(monitor):
    parts = monitor.get("unique_id", "").split("#")
    if len(parts) >= 3:
        model, instance = parts[1:3]
        key = rf"SYSTEM\CurrentControlSet\Enum\DISPLAY\{model}\{instance}\Device Parameters"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as registry:
                edid = winreg.QueryValueEx(registry, "EDID")[0]
            for offset in (54, 72, 90, 108):
                descriptor = edid[offset:offset + 18]
                if descriptor[:5] == b"\0\0\0\xfc\0":
                    name = descriptor[5:].decode("ascii", "ignore").strip("\0 \n\r")
                    if name:
                        return name
        except OSError:
            pass
        return model
    return monitor.get("name") or "显示器"


def displays():
    with mss.MSS() as capture:
        monitors = capture.monitors[1:]
    names = {}
    primary = next((i for i, m in enumerate(monitors, 1) if m.get("is_primary")), 1)
    for index, monitor in enumerate(monitors, 1):
        name = _monitor_model(monitor)
        description = f"{name} · {monitor['width']} × {monitor['height']}"
        if description in names.values():
            description += f"（显示器 {index}）"
        names[index] = description
    automatic = "跟随主显示器"
    if primary in names:
        automatic += f" · {names[primary]}"
    return {0: automatic, **names}


class _AdapterPath(ctypes.Structure):
    # DISPLAYCONFIG_ADAPTER_NAME, including its device-info header (DWORD alignment).
    _fields_ = [("type", ctypes.c_uint32), ("size", ctypes.c_uint32),
                ("luid_low", ctypes.c_uint32), ("luid_high", ctypes.c_int32),
                ("source_id", ctypes.c_uint32), ("path", ctypes.c_wchar * 128)]


def _indirect_display(luid):
    request = _AdapterPath(4, ctypes.sizeof(_AdapterPath), luid.LowPart, luid.HighPart)
    if ctypes.windll.user32.DisplayConfigGetDeviceInfo(ctypes.byref(request)):
        return False
    parts = request.path.split("#")
    if len(parts) != 4:
        return False
    instance = "\\".join((parts[0].rsplit("\\", 1)[-1], parts[1], parts[2]))
    try:
        key = "SYSTEM\\CurrentControlSet\\Enum\\" + instance
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as registry:
            filters = winreg.QueryValueEx(registry, "UpperFilters")[0]
    except OSError:
        return False
    return any(item.casefold() == "indirectkmd" for item in filters)


def _directml_choices(entries, aliases):
    hardware = [(i, name, signature) for i, name, signature, indirect in entries if not indirect]
    for ordinal, _, signature, indirect in entries:
        if indirect:
            matches = [i for i, _, physical_signature in hardware if physical_signature == signature]
            if len(matches) == 1:
                aliases[ordinal] = matches[0]
    names = {}
    for ordinal, name, _ in hardware:
        same_model = sum(other == name for _, other, _ in hardware) > 1
        names[ordinal] = f"{name}（适配器 {ordinal}）" if same_model else name
    return names


def directml_adapters(aliases):
    from dxcam.util.io import enum_dxgi_adapters
    from dxcam._libs.dxgi import DXGI_ADAPTER_DESC1

    entries = []
    for index, adapter in enumerate(enum_dxgi_adapters()):
        desc = DXGI_ADAPTER_DESC1()
        adapter.GetDesc1(ctypes.byref(desc))
        if desc.Flags & 2:
            continue
        signature = (desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision, desc.Description.strip())
        entries.append((index, desc.Description.strip(), signature, _indirect_display(desc.AdapterLuid)))
    return _directml_choices(entries, aliases)


def capture_adapters():
    import dxcam
    return {i: device.description.strip() for i, device in enumerate(getattr(dxcam, "__factory").devices)}


def cuda_adapters():
    try:
        driver = ctypes.WinDLL("nvcuda")
    except OSError:
        return {}
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return {}
    names = {}
    for index in range(count.value):
        device = ctypes.c_int()
        name = ctypes.create_string_buffer(256)
        if not driver.cuDeviceGet(ctypes.byref(device), index) and not driver.cuDeviceGetName(name, len(name), device):
            names[index] = name.value.decode("utf8", "replace")
    return names


def processor():
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor() or "系统处理器"


def discover(reader):
    # A missing display driver must not prevent starting the settings UI.
    try:
        return reader()
    except Exception as exc:
        log.info("Device enumeration %s: %s", reader.__name__, exc)
        return {}


def providers():
    from onnxruntime import get_available_providers
    return set(get_available_providers())


@dataclass
class DeviceNames:
    available: set = field(default_factory=lambda: set(discover(providers)))
    monitors: dict = field(default_factory=lambda: discover(displays))
    capture: dict = field(default_factory=lambda: discover(capture_adapters))
    directml: dict = field(init=False)
    directml_aliases: dict = field(default_factory=dict, init=False)
    cuda: dict = field(default_factory=lambda: discover(cuda_adapters))
    cpu: str = field(default_factory=processor)

    def __post_init__(self):
        self.directml = discover(lambda: directml_adapters(self.directml_aliases))

    def runtime_name(self, device):
        backend, _, index = str(device).partition(":")
        if backend == "cpu":
            return f"CPU · {self.cpu}"
        if backend in ("directml", "cuda") and index.isdecimal():
            name = getattr(self, backend).get(int(index), f"设备 {index}（名称不可用）")
            return f"{'DirectML' if backend == 'directml' else 'CUDA'} · {name}"
        return str(device)
