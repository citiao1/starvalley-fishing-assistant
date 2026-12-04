"""Stamina-digit coordinates relative to the captured game image."""
from fractions import Fraction
import re

REFERENCE_SIZE = (2560, 1440)
# Saved 16:9 calibration for the current game HUD, retained without pixel rounding.
DEFAULT_REGION = (0.7947635135135134, 0.7695195195195195,
                  0.8124999999999999, 0.8160660660660659)
REFERENCE_BOX = tuple(round(n * size) for n, size in zip(DEFAULT_REGION, REFERENCE_SIZE * 2))


def valid_profiles(value):
    if not isinstance(value, dict):
        return {}
    profiles = {}
    for key, box in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[1-9]\d{0,5}:[1-9]\d{0,5}", key):
            continue
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        if not all(type(n) in (float, int) and 0 <= n <= 1 for n in box):
            continue
        if box[0] < box[2] and box[1] < box[3]:
            profiles[key] = list(box)
    return profiles


def profile_key(width, height, profiles):
    ratio = Fraction(width, height)
    key = f"{ratio.numerator}:{ratio.denominator}"
    if key in profiles or not profiles:
        return key
    # Window borders and rounded render sizes can change the ratio by a pixel.
    def difference(existing):
        w, h = map(int, existing.split(":"))
        return abs((w / h) / float(ratio) - 1)
    closest = min(profiles, key=difference)
    return closest if difference(closest) <= .005 else key


def pixel_region(width, height, profiles):
    box = profiles.get(profile_key(width, height, profiles), DEFAULT_REGION)
    left, top, right, bottom = (round(n * size) for n, size in zip(box, (width, height) * 2))
    left, top = min(left, width - 1), min(top, height - 1)
    return left, top, max(left + 1, right), max(top + 1, bottom)
