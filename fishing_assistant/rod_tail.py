"""Locate the lower rod by shape, then sample its colored filament only.

Templates are edge maps and filament stencils, not background/color classifiers.
All coordinates refer to the normalized 1280 x 720, 16:9 close-up view.
"""
from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


@dataclass
class RodTailResult:
    color: str = "unknown"
    confidence: float = 0.
    box: tuple[int, int, int, int] | None = None
    line: tuple[int, int, int, int] | None = None
    length: float = 0.


def read_gray(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def load_rod_templates(directory: Path):
    templates = []
    for index in range(1, 10):
        edge = read_gray(directory / f"advanced_rod_edge_{index}.png")
        stencil = read_gray(directory / f"advanced_rod_stencil_{index}.png")
        if (edge is None or stencil is None or edge.shape != stencil.shape
                or min(edge.shape) < 20 or cv2.countNonZero(stencil) < 10):
            raise ValueError("高级收杆竿尾模板缺失或损坏，请使用完整程序目录")
        templates.append((edge, stencil))
    return templates


def edge_map(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 110)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # Remove horizontal wave/horizon edges while retaining slanted rod edges.
    edges[np.abs(gx) < np.abs(gy) * .35] = 0
    return cv2.GaussianBlur(edges.astype(np.float32) / 255, (5, 5), .9)


class RodTailVision:
    def __init__(self, templates):
        self.bank = []
        self._tracked = None
        for edge, stencil in templates:
            for scale in (.9, 1., 1.1):
                reference = cv2.resize(edge.astype(np.float32) / 255, None,
                                       fx=scale, fy=scale)
                support = cv2.resize(stencil, (reference.shape[1], reference.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                support = cv2.dilate(support, np.ones((5, 5), np.uint8))
                for side in ("left", "right"):
                    local_support = support if side == "left" else cv2.flip(support, 1)
                    yy, xx = np.nonzero(local_support)
                    vx, vy, _, _ = cv2.fitLine(np.column_stack((xx, yy)).astype(np.float32),
                                              cv2.DIST_L2, 0, .01, .01).ravel()
                    direction = math.atan2(float(vy), float(vx))
                    local_reference = reference if side == "left" else cv2.flip(reference, 1)
                    coarse = cv2.resize(local_reference,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
                    self.bank.append((local_reference,local_support,side,direction,coarse))

    def reset(self):
        self._tracked = None

    def _follow(self, frame):
        if self._tracked is None:
            return None
        reference, support, direction, box = self._tracked
        x,y,r,b = box
        x0,y0,x2,y2 = max(0,x-24),max(0,y-24),min(1280,r+24),min(720,b+24)
        search = edge_map(frame[y0:y2,x0:x2])
        _,score,_,(dx,dy) = cv2.minMaxLoc(cv2.matchTemplate(search,reference,cv2.TM_CCORR_NORMED))
        if score < .75:
            return None
        h,w = reference.shape
        x,y = x0+dx,y0+dy
        color,length,line = self._color(frame[y:y+h,x:x+w],support,direction)
        if color == "unknown":
            return None
        a,b,c,d = line
        result = RodTailResult(color,score,(x,y,x+w,y+h),(a+x,b+y,c+x,d+y),length)
        self._tracked = (reference,support,direction,result.box)
        return result

    @staticmethod
    def _color(frame, support, direction):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        masks = {
            "red": (cv2.inRange(hsv, (0, 105, 175), (15, 255, 255))
                    | cv2.inRange(hsv, (170, 105, 175), (179, 255, 255))),
            "core": (cv2.inRange(hsv, (0, 105, 175), (12, 255, 255))
                     | cv2.inRange(hsv, (170, 105, 175), (179, 255, 255))),
            "white": cv2.inRange(hsv, (0, 0, 190), (179, 80, 255)),
            "yellow": cv2.inRange(hsv, (16, 65, 150), (43, 255, 255)),
        }
        measured, counts = {}, {}
        for color, mask in masks.items():
            mask = cv2.bitwise_and(mask, support)
            counts[color] = cv2.countNonZero(mask)
            raw = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=6,
                                  minLineLength=9, maxLineGap=3)
            length, line = 0., None
            if raw is not None:
                for x1, y1, x2, y2 in raw.reshape(-1, 4):
                    dx, dy = int(x2-x1), int(y2-y1)
                    angle = math.atan2(dy, dx)
                    # Filament direction belongs to the located pose, rather
                    # than a fixed assumption about the character's side.
                    delta = abs((angle-direction+math.pi/2) % math.pi-math.pi/2)
                    correct_direction = delta < math.radians(28)
                    if correct_direction and math.hypot(dx, dy) > length:
                        length = math.hypot(dx, dy)
                        line = tuple(map(int, (x1, y1, x2, y2)))
            measured[color] = length, line
        # Orange-red tension can resemble the permanently gold shaft. Require
        # filament dominance for that hue range; a saturated red core is clearer.
        red = ((measured["core"][0] >= 18 and counts["core"] >= 25) or
               (measured["red"][0] >= 18 and counts["red"] >= 25
                and counts["red"] > counts["white"] * 1.5
                and counts["red"] >= counts["yellow"] * .4))
        color = "red" if red else max(("white", "yellow"), key=lambda c: measured[c][0])
        length, line = measured[color]
        if length < 14:
            return "unknown", 0., None
        return color, length, line

    def detect(self, frame):
        followed = self._follow(frame)
        if followed is not None:
            return followed
        self._tracked = None
        regions = {"left": (80, 220, 420, 455), "right": (860, 220, 1200, 455)}
        edges = {side: edge_map(frame[y1:y2, x1:x2])
                 for side, (x1, y1, x2, y2) in regions.items()}
        coarse_edges = {side: cv2.resize(value,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
                        for side,value in edges.items()}
        candidates = []
        for reference, support, side, direction, coarse in self.bank:
            x0, y0, _, _ = regions[side]
            _, _, _, (cx,cy) = cv2.minMaxLoc(cv2.matchTemplate(
                coarse_edges[side],coarse,cv2.TM_CCORR_NORMED))
            height, width = reference.shape
            left,top = max(0,cx*2-8),max(0,cy*2-8)
            right,bottom = min(edges[side].shape[1],cx*2+width+8),min(edges[side].shape[0],cy*2+height+8)
            _,score,_,(dx,dy) = cv2.minMaxLoc(cv2.matchTemplate(
                edges[side][top:bottom,left:right],reference,cv2.TM_CCORR_NORMED))
            x,y = left+dx,top+dy
            candidates.append((score, (x+x0, y+y0, width, height), support, direction, reference))
        top = max(candidates, key=lambda c: c[0])
        if top[0] < .65:
            return RodTailResult(confidence=top[0])
        observations = []
        for score, (x, y, w, h), support, direction, reference in candidates:
            if score < max(.65, top[0] - .08):
                continue
            color, length, line = self._color(frame[y:y+h, x:x+w], support, direction)
            if line:
                a, b, c, d = line
                line = (a+x, b+y, c+x, d+y)
            result = RodTailResult(color, score, (x, y, x+w, y+h), line, length)
            observations.append((result,reference,support,direction))
        reds = [o for o in observations if o[0].color == "red" and o[0].confidence >= .69]
        chosen = max(reds or observations, key=lambda o: o[0].confidence)
        result,reference,support,direction = chosen
        if result.color != "unknown":
            self._tracked = (reference,support,direction,result.box)
        return result
