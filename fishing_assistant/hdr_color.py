"""scRGB FP16 to SDR BGR, preserving hue and rolling off highlights before quantization."""
import numpy as np


_LINEAR = np.arange(65536, dtype=np.float32) / 65535
_SRGB = np.where(_LINEAR <= .0031308, _LINEAR * 12.92,
                 1.055 * np.power(_LINEAR, 1 / 2.4) - .055)
_SRGB_U8 = np.rint(np.clip(_SRGB, 0, 1) * 255).astype(np.uint8)
_CODES = np.arange(65536, dtype=np.uint16)
_CLEAN_CODES = np.where(_CODES < 0x7c00, _CODES,
                         np.where(_CODES == 0x7c00, 0x7bff, 0)).astype(np.uint16)


class ScRgbToSdr:
    def __init__(self, white_nits=203., brightness=100):
        self.white_nits = max(80., min(1000., float(white_nits)))
        self.brightness = max(50., min(150., float(brightness)))
        values = _CODES.view(np.float16).astype(np.float32)
        values = np.nan_to_num(values, nan=0, posinf=65504, neginf=0)
        values = np.maximum(values, 0)
        normalized = values * (80 / self.white_nits) * (self.brightness / 100)
        # Keep midtones linear; the shoulder avoids clipping all HDR whites to 255.
        high = np.maximum(normalized - .6, 0)
        mapped = np.where(normalized <= .6, normalized, .6 - .4 * np.expm1(-high / .4))
        self._scale = np.divide(mapped, values, out=np.zeros_like(values), where=values > 0)

    def convert(self, rgba):
        if rgba.dtype != np.float16 or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("HDR capture must supply RGBA float16 pixels")
        height, width = rgba.shape[:2]
        output = np.empty((height, width, 3), np.uint8)
        # Small blocks keep transient arrays out of the full-frame memory path.
        for y in range(0, height, 64):
            bits = rgba[y:y+64, :, :3].view(np.uint16)
            clean = _CLEAN_CODES[bits]
            peak = np.max(clean, axis=2)
            linear = clean.view(np.float16).astype(np.float32)
            linear *= self._scale[peak][..., None]
            linear *= 65535
            np.clip(linear, 0, 65535, out=linear)
            indices = np.rint(linear).astype(np.uint16)
            output[y:y+64] = _SRGB_U8[indices[..., ::-1]]
        return output
