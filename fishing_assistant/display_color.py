"""Read the target display's HDR mode and SDR reference white. Never sets them."""
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class DisplayColor:
    hdr_enabled: bool = False
    white_nits: float = 203.
    device: str = ""
    detected: bool = False


U32 = ct.c_uint32


class Luid(ct.Structure):
    _fields_ = [("low", U32), ("high", ct.c_int32)]


class Header(ct.Structure):
    _fields_ = [("type", U32), ("size", U32), ("adapter", Luid), ("id", U32)]


class Source(ct.Structure):
    _fields_ = [("adapter", Luid), ("id", U32), ("mode", U32), ("status", U32)]


class Rational(ct.Structure):
    _fields_ = [("numerator", U32), ("denominator", U32)]


class Target(ct.Structure):
    _fields_ = [("adapter", Luid), ("id", U32), ("mode", U32),
                ("technology", U32), ("rotation", U32), ("scaling", U32),
                ("refresh", Rational), ("scanline", U32),
                ("available", ct.c_int32), ("status", U32)]


class DisplayPath(ct.Structure):
    _fields_ = [("source", Source), ("target", Target), ("flags", U32)]


class DisplayMode(ct.Structure):
    _fields_ = [("type", U32), ("id", U32), ("adapter", Luid), ("body", ct.c_uint64 * 6)]


class SourceName(ct.Structure):
    _fields_ = [("header", Header), ("name", wt.WCHAR * 32)]


class ColorInfo(ct.Structure):
    _fields_ = [("header", Header), ("flags", U32), ("encoding", U32), ("bits", U32)]


class ColorInfo2(ct.Structure):
    _fields_ = ColorInfo._fields_ + [("active_mode", U32)]


class WhiteLevel(ct.Structure):
    _fields_ = [("header", Header), ("value", U32)]


class MonitorInfo(ct.Structure):
    _fields_ = [("size", U32), ("monitor", wt.RECT), ("work", wt.RECT),
                ("flags", U32), ("device", wt.WCHAR * 32)]


def _request(api, cls, kind, adapter, identifier):
    value = cls()
    value.header = Header(kind, ct.sizeof(cls), adapter, identifier)
    status = api.DisplayConfigGetDeviceInfo(ct.cast(ct.byref(value), ct.POINTER(Header)))
    return value if status == 0 else None


def query_display_color(hwnd=0):
    """Use INFO_2 on current Windows to distinguish HDR from SDR auto color management."""
    if sys.platform != "win32":
        return DisplayColor()
    api = ct.windll.user32
    api.MonitorFromWindow.argtypes = [wt.HWND, U32]
    api.MonitorFromWindow.restype = wt.HANDLE
    api.GetMonitorInfoW.argtypes = [wt.HANDLE, ct.POINTER(MonitorInfo)]
    api.GetMonitorInfoW.restype = wt.BOOL
    api.GetDisplayConfigBufferSizes.argtypes = [U32, ct.POINTER(U32), ct.POINTER(U32)]
    api.QueryDisplayConfig.argtypes = [U32, ct.POINTER(U32), ct.POINTER(DisplayPath),
                                     ct.POINTER(U32), ct.POINTER(DisplayMode), ct.c_void_p]
    api.DisplayConfigGetDeviceInfo.argtypes = [ct.POINTER(Header)]
    info = MonitorInfo()
    info.size = ct.sizeof(info)
    monitor = api.MonitorFromWindow(wt.HWND(hwnd), 2)
    if not api.GetMonitorInfoW(monitor, ct.byref(info)):
        return DisplayColor()
    for _ in range(3):
        path_count, mode_count = U32(), U32()
        if api.GetDisplayConfigBufferSizes(2, ct.byref(path_count), ct.byref(mode_count)):
            return DisplayColor(device=info.device)
        paths = (DisplayPath * path_count.value)()
        modes = (DisplayMode * mode_count.value)()
        status = api.QueryDisplayConfig(2, ct.byref(path_count), paths,
                                       ct.byref(mode_count), modes, None)
        if status == 122:  # configuration changed while allocating the arrays
            continue
        if status:
            return DisplayColor(device=info.device)
        for path in paths[:path_count.value]:
            source = _request(api, SourceName, 1, path.source.adapter, path.source.id)
            if source is None or source.name != info.device:
                continue
            color2 = _request(api, ColorInfo2, 15, path.target.adapter, path.target.id)
            if color2 is not None:
                hdr = color2.active_mode == 2
            else:
                color = _request(api, ColorInfo, 9, path.target.adapter, path.target.id)
                if color is None:
                    return DisplayColor(device=info.device)
                hdr = bool(color.flags & 2)
            white = _request(api, WhiteLevel, 11, path.target.adapter, path.target.id)
            nits = white.value * .08 if white is not None and white.value else 203.
            return DisplayColor(hdr, max(80., min(1000., nits)), info.device, True)
    return DisplayColor(device=info.device)
