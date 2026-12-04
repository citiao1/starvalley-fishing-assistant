"""D3D11 compute tone mapping; only the final SDR bytes are copied to the CPU."""
import ctypes as ct

import cv2
import numpy as np

from .config import resource_root


def _pointer(obj):
    return obj.pointer if isinstance(obj, ComOwner) else ct.cast(obj, ct.c_void_p)


def _call(obj, index, result_type, argtypes, *args):
    pointer = _pointer(obj)
    table = ct.cast(pointer, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
    function = ct.WINFUNCTYPE(result_type, ct.c_void_p, *argtypes)(table[index])
    return function(pointer, *args)


class ComOwner:
    """Own one COM reference returned by a native creation call."""
    def __init__(self, pointer):
        self.pointer = pointer

    def close(self):
        if self.pointer:
            _call(self, 2, ct.c_ulong, [])
            self.pointer = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class BufferDescription(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in
                ("size", "usage", "bind", "cpu", "misc", "stride")]


class SubresourceData(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("pitch", ct.c_uint32), ("slice_pitch", ct.c_uint32)]


class Parameters(ct.Structure):
    _fields_ = [("scale", ct.c_float), ("width", ct.c_uint32),
                ("height", ct.c_uint32), ("padding", ct.c_float)]


def _check(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed: 0x{result & 0xffffffff:08x}")


def compile_shader():
    source = (resource_root() / "assets/hdr_tonemap.hlsl").read_bytes()
    compiler = ct.WinDLL("d3dcompiler_47.dll").D3DCompile
    compiler.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_void_p, ct.c_void_p,
                         ct.c_char_p, ct.c_char_p, ct.c_uint, ct.c_uint,
                         ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    compiler.restype = ct.c_long
    code, errors = ct.c_void_p(), ct.c_void_p()
    buffer = ct.create_string_buffer(source)
    result = compiler(buffer, len(source), b"hdr_tonemap.hlsl", None, None,
                      b"main", b"cs_5_0", 1 << 15, 0, ct.byref(code), ct.byref(errors))
    if result < 0:
        message = ""
        if errors:
            owner = ComOwner(errors)
            pointer = _call(owner, 3, ct.c_void_p, [])
            length = _call(owner, 4, ct.c_size_t, [])
            message = ct.string_at(pointer, length).decode("utf-8", "replace")
            owner.close()
        raise RuntimeError(f"HDR shader compilation failed: {message}")
    if errors:
        ComOwner(errors).close()
    return ComOwner(code)


class GpuHdrToSdr:
    def __init__(self, device, context, white_nits=203., brightness=100):
        self.device, self.context = device, context
        self.scale = (80 / max(80., min(1000., white_nits))) * max(50., min(150., brightness)) / 100
        self.size = None
        self.input = self.output = self.staging = self.surface = None
        self.srv = self.uav = self.constants = None
        code = compile_shader()
        try:
            shader = ct.c_void_p()
            result = _call(device, 18, ct.c_long,
                           [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.POINTER(ct.c_void_p)],
                           _call(code, 3, ct.c_void_p, []), _call(code, 4, ct.c_size_t, []),
                           None, ct.byref(shader))
            _check(result, "CreateComputeShader")
            self.shader = ComOwner(shader)
        finally:
            code.close()

    def _allocate(self, width, height):
        from dxcam._libs.d3d11 import D3D11_TEXTURE2D_DESC, ID3D11Texture2D
        from dxcam._libs.dxgi import IDXGISurface
        self.srv = self.uav = self.constants = None
        self.surface = self.input = self.output = self.staging = None
        def texture(format, bind, usage=0, cpu=0):
            description = D3D11_TEXTURE2D_DESC()
            description.Width, description.Height = width, height
            description.MipLevels = description.ArraySize = description.SampleDesc.Count = 1
            description.Format, description.BindFlags = format, bind
            description.Usage, description.CPUAccessFlags = usage, cpu
            pointer = ct.POINTER(ID3D11Texture2D)()
            self.device.CreateTexture2D(ct.byref(description), None, ct.byref(pointer))
            return pointer
        self.input = texture(10, 8)  # RGBA16F + shader resource
        self.output = texture(28, 0x80)  # RGBA8 + unordered access
        self.staging = texture(28, 0, 3, 0x20000)
        self.surface = self.staging.QueryInterface(IDXGISurface)
        for attribute, index, resource in (("srv", 7, self.input), ("uav", 8, self.output)):
            view = ct.c_void_p()
            result = _call(self.device, index, ct.c_long,
                           [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p)],
                           _pointer(resource), None, ct.byref(view))
            _check(result, "Create HDR view")
            setattr(self, attribute, ComOwner(view))
        params = Parameters(self.scale, width, height, 0)
        data = SubresourceData(ct.cast(ct.byref(params), ct.c_void_p), 0, 0)
        description = BufferDescription(16, 0, 4, 0, 0, 0)
        constants = ct.c_void_p()
        result = _call(self.device, 3, ct.c_long,
                       [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p)],
                       ct.byref(description), ct.byref(data), ct.byref(constants))
        _check(result, "Create HDR parameters")
        self.constants = ComOwner(constants)
        self.size = width, height

    def convert(self, source, width, height, region=None):
        from dxcam._libs.d3d11 import D3D11_TEXTURE2D_DESC
        from dxcam._libs.dxgi import DXGI_MAPPED_RECT
        description = D3D11_TEXTURE2D_DESC()
        source.GetDesc(ct.byref(description))
        if (description.Format != 10 or (description.Width, description.Height) != (width, height)
                or description.SampleDesc.Count != 1):
            # WGC may publish new content bounds before its frame-pool buffers
            # are resized. Recreate capture instead of issuing an invalid copy.
            raise ValueError("HDR 帧尺寸或格式已改变，等待重建浮点采集")
        if self.size != (width, height):
            self._allocate(width, height)
        self.context.CopyResource(self.input, source)
        views = (ct.c_void_p * 1)(self.srv.pointer.value)
        targets = (ct.c_void_p * 1)(self.uav.pointer.value)
        buffers = (ct.c_void_p * 1)(self.constants.pointer.value)
        _call(self.context, 67, None, [ct.c_uint,ct.c_uint,ct.c_void_p], 0,1,views)
        _call(self.context, 68, None, [ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_void_p], 0,1,targets,None)
        _call(self.context, 69, None, [ct.c_void_p,ct.c_void_p,ct.c_uint], self.shader.pointer,None,0)
        _call(self.context, 71, None, [ct.c_uint,ct.c_uint,ct.c_void_p], 0,1,buffers)
        _call(self.context, 41, None, [ct.c_uint,ct.c_uint,ct.c_uint], (width+15)//16,(height+15)//16,1)
        # Unbind both views before the ordered GPU copy and CPU map.
        empty = (ct.c_void_p * 1)()
        _call(self.context, 67, None, [ct.c_uint,ct.c_uint,ct.c_void_p], 0,1,empty)
        _call(self.context, 68, None, [ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_void_p], 0,1,empty,None)
        self.context.CopyResource(self.staging, self.output)
        mapped = DXGI_MAPPED_RECT()
        self.surface.Map(ct.byref(mapped), 1)
        try:
            raw = np.ctypeslib.as_array(mapped.pBits, shape=(mapped.Pitch*height,))
            rgba = raw.view(np.uint8).reshape(height,mapped.Pitch)[:,:width*4].reshape(height,width,4)
            if region:
                rgba = rgba[region[0],region[1]]
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        finally:
            self.surface.Unmap()

    def close(self):
        _call(self.context, 110, None, [])
        self.srv = self.uav = self.constants = self.shader = None
        self.surface = self.input = self.output = self.staging = None
