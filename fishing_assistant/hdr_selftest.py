"""Synthetic HDR pipeline validation; never captures a window or sends input."""
import ctypes as ct
import time

import numpy as np


def run():
    from dxcam._libs.d3d11 import D3D11_TEXTURE2D_DESC, ID3D11Texture2D
    from dxcam._libs.dxgi import IDXGIDevice
    from winrt.runtime import init_apartment, uninit_apartment, ApartmentType
    from winrt.windows.graphics import SizeInt32
    from winrt.windows.graphics.capture import Direct3D11CaptureFramePool
    from winrt.windows.graphics.capture.interop import create_for_window
    from winrt.windows.graphics.directx import DirectXPixelFormat
    from winrt.windows.graphics.directx.direct3d11.interop import (
        create_direct3d11_device_from_dxgi_device, get_dxgi_surface_from_object)
    from .hdr_capture import create_d3d_device
    from .hdr_color import ScRgbToSdr
    from .hdr_gpu import GpuHdrToSdr, SubresourceData

    def upload(device, array):
        height, width = array.shape[:2]
        desc = D3D11_TEXTURE2D_DESC()
        desc.Width, desc.Height, desc.Format = width, height, 10
        desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1
        texture = ct.POINTER(ID3D11Texture2D)()
        data = SubresourceData(array.ctypes.data, width * 8, 0)
        device.CreateTexture2D(ct.byref(desc), ct.byref(data), ct.byref(texture))
        return texture

    apartment_initialized = False
    try:
        init_apartment(ApartmentType.MULTI_THREADED)
        apartment_initialized = True
    except OSError as exc:
        if ((getattr(exc, "winerror", 0) or 0) & 0xffffffff) != 0x80010106:
            raise
    mapper = pool = device = context = winrt_device = dxgi = texture = None
    try:
        device, context = create_d3d_device()
        dxgi = device.QueryInterface(IDXGIDevice)
        winrt_device = create_direct3d11_device_from_dxgi_device(ct.cast(dxgi, ct.c_void_p).value)
        pool = Direct3D11CaptureFramePool.create_free_threaded(
            winrt_device, DirectXPixelFormat.R16_G16_B16_A16_FLOAT, 2, SizeInt32(65, 33))
        raw = np.random.default_rng(42).uniform(0, 12, (33, 65, 4)).astype(np.float16)
        raw[..., 3] = 1
        texture = upload(device, raw)
        mapper = GpuHdrToSdr(device, context, 240)
        try:
            mapper.convert(texture, 66, 33)
        except ValueError:
            pass
        else:
            raise AssertionError("HDR texture dimension guard did not reject a resized frame")
        result = mapper.convert(texture, 65, 33)
        reference = ScRgbToSdr(240).convert(raw)
        error = int(np.abs(result.astype(int) - reference.astype(int)).max())
        if error > 2:
            raise RuntimeError(f"HDR GPU/reference mismatch: {error}")
        texture = upload(device, np.full((1440, 2560, 4), 3, np.float16))
        timings = []
        for _ in range(6):
            start = time.perf_counter()
            result = mapper.convert(texture, 2560, 1440)
            timings.append((time.perf_counter() - start) * 1000)
        return dict(mode="hdr_selftest", status="ok", source="synthetic_fp16_texture",
                    screen_capture=False, game_input=False, gpu_cpu_max_error=error,
                    framepool="RGBA16F", resize_guard=True, size=[2560, 1440], gpu_ms=timings,
                    gpu_warm_median_ms=float(np.median(timings[1:])))
    finally:
        if pool is not None:
            pool.close()
        if mapper is not None:
            mapper.close()
        pool = mapper = texture = winrt_device = dxgi = context = device = None
        if apartment_initialized:
            uninit_apartment()
