"""Window-scoped FP16 WGC capture. No 8-bit intermediate before tone mapping."""
import ctypes as ct
import time

import numpy as np

from .hdr_color import ScRgbToSdr


def create_d3d_device():
    from dxcam._libs.d3d11 import ID3D11Device, ID3D11DeviceContext
    device, context = ct.POINTER(ID3D11Device)(), ct.POINTER(ID3D11DeviceContext)()
    create = ct.windll.d3d11.D3D11CreateDevice
    create.argtypes = [ct.c_void_p, ct.c_uint, ct.c_void_p, ct.c_uint,
                       ct.c_void_p, ct.c_uint, ct.c_uint,
                       ct.POINTER(ct.POINTER(ID3D11Device)), ct.c_void_p,
                       ct.POINTER(ct.POINTER(ID3D11DeviceContext))]
    create.restype = ct.c_long
    result = create(None, 1, None, 0x20, None, 0, 7, ct.byref(device), None, ct.byref(context))
    if result < 0:
        raise OSError(f"D3D11CreateDevice failed: 0x{result & 0xffffffff:08x}")
    return device, context


class FloatTextureReader:
    """Copy a GPU RGBA16F texture into owned half-float CPU memory, respecting pitch."""
    def __init__(self, device, context):
        self.device, self.context = device, context
        self.texture = self.surface = None
        self.size = None

    def read(self, source, width, height):
        from dxcam._libs.d3d11 import D3D11_TEXTURE2D_DESC, ID3D11Texture2D
        from dxcam._libs.dxgi import IDXGISurface, DXGI_MAPPED_RECT
        desc = D3D11_TEXTURE2D_DESC()
        source.GetDesc(ct.byref(desc))
        if desc.Format != 10 or desc.Width != width or desc.Height != height:
            raise ValueError("HDR capture texture must be RGBA16F with matching dimensions")
        if self.size != (width, height):
            self.surface = self.texture = None
            desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1
            desc.SampleDesc.Quality = 0
            desc.Usage, desc.CPUAccessFlags = 3, 0x20000
            desc.BindFlags = desc.MiscFlags = 0
            texture = ct.POINTER(ID3D11Texture2D)()
            self.device.CreateTexture2D(ct.byref(desc), None, ct.byref(texture))
            self.texture = texture
            self.surface = texture.QueryInterface(IDXGISurface)
            self.size = width, height
        self.context.CopyResource(self.texture, source)
        mapped = DXGI_MAPPED_RECT()
        self.surface.Map(ct.byref(mapped), 1)
        try:
            if mapped.Pitch < width * 8:
                raise ValueError("Invalid RGBA16F row pitch")
            raw = np.ctypeslib.as_array(mapped.pBits, shape=(mapped.Pitch * height,))
            rows = raw.reshape(height, mapped.Pitch)[:, :width * 8]
            return rows.copy().view(np.float16).reshape(height, width, 4)
        finally:
            self.surface.Unmap()


class HdrWindowCapture:
    def __init__(self, hwnd, rect, fps, white_nits, brightness=100):
        from winrt.runtime import init_apartment, ApartmentType
        self.closed = False
        self.session = self.pool = self.mapper = None
        self.device = self.context = self.winrt_device = self.item = None
        self._apartment_initialized = False
        try:
            init_apartment(ApartmentType.MULTI_THREADED)
            self._apartment_initialized = True
        except OSError as exc:
            if ((getattr(exc, "winerror", 0) or 0) & 0xffffffff) != 0x80010106:
                raise
        try:
            self._open(hwnd, rect, fps, white_nits, brightness)
        except Exception:
            self.close()
            raise

    def _open(self, hwnd, rect, fps, white_nits, brightness):
        from dxcam._libs.dxgi import IDXGIDevice
        from winrt.windows.graphics.capture import Direct3D11CaptureFramePool
        from winrt.windows.graphics.capture.interop import create_for_window
        from winrt.windows.graphics.directx import DirectXPixelFormat
        from winrt.windows.graphics.directx.direct3d11.interop import create_direct3d11_device_from_dxgi_device

        self.hwnd, self.rect = hwnd, rect
        self.closed = self.paused = self.received = False
        self.started = self.accept_after = time.monotonic()
        self.device, self.context = create_d3d_device()
        from .hdr_gpu import GpuHdrToSdr
        self.mapper = GpuHdrToSdr(self.device, self.context, white_nits, brightness)
        dxgi = self.device.QueryInterface(IDXGIDevice)
        pointer = ct.cast(dxgi, ct.c_void_p).value
        self.winrt_device = create_direct3d11_device_from_dxgi_device(pointer)
        self.item = create_for_window(hwnd)
        self.pool = Direct3D11CaptureFramePool.create_free_threaded(
            self.winrt_device, DirectXPixelFormat.R16_G16_B16_A16_FLOAT, 2, self.item.size)
        self.session = self.pool.create_capture_session(self.item)
        self.session.is_cursor_capture_enabled = False
        # Borderless availability/consent varies by Windows version; it must
        # not prevent a valid HDR capture session from starting.
        try:
            self.session.is_border_required = False
        except OSError:
            pass
        self.session.start_capture()
        self.color_description = f"HDR FP16 → SDR · 参考白 {white_nits:.0f} nit · 亮度 {brightness}%"

    def set_paused(self, paused):
        self.paused = bool(paused)
        if not paused:
            self.accept_after = self.started = time.monotonic()
            self.received = False

    def take(self):
        from dxcam._libs.d3d11 import ID3D11Texture2D
        from dxcam._libs.dxgi import IDXGISurface
        from winrt.windows.graphics.directx.direct3d11.interop import get_dxgi_surface_from_object
        from .window_capture import client_slice

        if self.closed:
            raise RuntimeError("HDR 窗口采集已关闭")
        frame = None
        while True:
            candidate = self.pool.try_get_next_frame()
            if candidate is None:
                break
            if frame is not None:
                frame.close()
            frame = candidate
        if frame is None:
            if not self.received and time.monotonic() - self.started > 2:
                raise RuntimeError("HDR WGC 等待首帧超时")
            return None
        try:
            if self.paused:
                return None
            age = max(0., time.perf_counter() - frame.system_relative_time.total_seconds())
            captured_at = time.monotonic() - age
            if captured_at < self.accept_after:
                return None
            width, height = frame.content_size.width, frame.content_size.height
            surface_ptr = get_dxgi_surface_from_object(frame.surface)
            surface = ct.cast(surface_ptr, ct.POINTER(IDXGISurface))
            texture = surface.QueryInterface(ID3D11Texture2D)
            rows, cols = client_slice(self.hwnd, self.rect, width, height)
            bgr = self.mapper.convert(texture, width, height, (rows, cols))
            self.received = True
            return bgr, captured_at
        finally:
            frame.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                for obj in (self.session, self.pool, self.mapper):
                    if obj is not None:
                        try:
                            obj.close()
                        except OSError:
                            pass
            finally:
                self.session = self.pool = self.mapper = None
                self.item = self.winrt_device = self.context = self.device = None
                if self._apartment_initialized:
                    from winrt.runtime import uninit_apartment
                    uninit_apartment()
                    self._apartment_initialized = False
