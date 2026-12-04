"""Advanced reeling: vision, deterministic button plan and live watchdog.

The vision and button clock run independently of YOLO. No input is sent until
configure() authorizes it, with a fresh observation and foreground game window.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import deque
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from .rod_tail import RodTailVision, load_rod_templates
from .line_tracking import RedOnlyDecision, LineCandidate, RedLineLock, coarse_red_seed, RoundLineRegion, restrict_to_region

@dataclass
class Observation:
    advanced: bool = False
    color: str = "unknown"
    icon_score: float = 0.0
    line: tuple[int, int, int, int] | None = None
    line_length: float = 0.0
    source: str = "line"
    rod_confidence: float = 0.0
    region: tuple[int, int, int, int] | None = None
    raw_color: str = "unknown"
    rod_color: str = "unknown"
    line_color: str = "unknown"
    action_ready: bool = True
    secondary_line: tuple[int, int, int, int] | None = None
    tip: tuple | None = None
    tracking_state: str = ""
    color_policy: str = "three_color"
    display_line: tuple | None = None
    line_region: tuple | None = None


def normalized(frame):
    return cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)


def icon_mask(hsv):
    return cv2.inRange(hsv, (0, 0, 185), (179, 85, 255))


def thin_line_candidates(mask, flat_anchor=None):
    small = cv2.resize(mask, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    small = np.uint8(small > 25) * 255
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(small, 8)
    widths, heights, areas = stats[:, 2], stats[:, 3], stats[:, 4]
    thin = areas / np.maximum(1, widths * heights) < .4
    if flat_anchor is not None:
        thin |= np.maximum(widths, heights) / np.maximum(1, np.minimum(widths, heights)) >= 15
    good = (areas >= 8) & (np.maximum(widths, heights) >= 15) & thin
    good[0] = False
    selected = np.uint8(good[labels]) * 255
    raw = cv2.HoughLinesP(selected, 1, np.pi / 180, threshold=12,
                          minLineLength=35, maxLineGap=7)
    candidates=[]
    if raw is not None:
        for x1, y1, x2, y2 in raw.reshape(-1, 4):
            dx, dy = int(x2 - x1), int(y2 - y1)
            length = 2 * math.hypot(dx, dy)
            angle = math.degrees(math.atan2(abs(dy), abs(dx)))
            line = (int(x1)*2+100, int(y1)*2+180,
                    int(x2)*2+100, int(y2)*2+180)
            anchored_flat = False
            if angle <= 8 and flat_anchor is not None and length >= 180:
                a,b,c,d = flat_anchor
                center = (a+c)/2
                # A near-horizontal water highlight alone is insufficient.
                # Require the visible line's near end to lead away from a
                # freshly located rod on that character's side of the screen.
                outward = min(line[0],line[2]) >= center-20 if center < 640 else max(line[0],line[2]) <= center+20
                distance = min(math.hypot(x-u,y-v) for x,y in ((line[0],line[1]),(line[2],line[3]))
                               for u,v in ((a,b),(c,d)))
                anchor_angle = math.degrees(math.atan2(abs(d-b),abs(c-a)))
                height_delta = abs((line[1]+line[3]-b-d)/2)
                # A raised rod below the horizon does not anchor that horizon.
                # Flat-line support is only for a low, nearly level rod, and
                # its distant segment must stay near the local rod's height.
                anchored_flat = (outward and distance < 210
                                 and anchor_angle <= 35 and height_delta < 50)
            if 8 < angle < 88 or anchored_flat:
                candidates.append((length,line))
    return candidates


def longest_thin_line(mask, flat_anchor=None):
    return max(thin_line_candidates(mask,flat_anchor),key=lambda row:row[0],default=(0.,None))


class ReelEvidenceFusion:
    """Prefer a stable distant line; use local rod color when it is unavailable.

    Scores from template matching and line length are not comparable
    probabilities. Geometric continuity qualifies the primary line instead.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous_line = None
        self.line_streak = 0
        self.last_group = None
        self.pending_group = None
        self.pending_count = 0
        self.last_stamp = None
        self.rod_seen = False

    @staticmethod
    def group(color):
        return "hold" if color in {"white", "yellow", "safe"} else color

    def update(self, rod, line, stamp):
        if self.last_stamp is not None and (stamp-self.last_stamp > .18 or stamp < self.last_stamp):
            self.reset()
        self.last_stamp = stamp
        valid_line = line.color in {"white", "yellow", "red"} and line.line is not None
        continuous = False
        if valid_line and self.previous_line is not None:
            previous = self.previous_line
            a, b, c, d = previous.line
            x, y, u, v = line.line
            angle_a, angle_b = math.atan2(d-b, c-a), math.atan2(v-y, u-x)
            angle_delta = abs((angle_b-angle_a+math.pi/2) % math.pi - math.pi/2)
            # Hough may return another exposed piece of the same submerged
            # line. Motion along it is harmless; displacement across it is not.
            dx, dy = c-a, d-b
            midpoint_x, midpoint_y = (x+u)/2-a, (y+v)/2-b
            perpendicular_distance = abs(dx*midpoint_y-dy*midpoint_x) / max(1., math.hypot(dx,dy))
            # Tension changes color on the same line. Keep its geometric
            # qualification across that transition; confirm action separately.
            continuous = (angle_delta < math.radians(15)
                          and perpendicular_distance < 18)
        self.line_streak = self.line_streak+1 if continuous else int(valid_line)
        self.previous_line = line if valid_line else None
        rod_valid = rod.color in {"white", "yellow", "red"} and rod.rod_confidence >= .65
        self.rod_seen = self.rod_seen or rod_valid
        line_valid = (valid_line and self.line_streak >= 3
                      and line.line_length >= (150 if self.rod_seen else 300))
        conflict = line_valid and rod_valid and self.group(rod.color) != self.group(line.color)
        if line_valid:
            chosen = replace(line, rod_confidence=rod.rod_confidence, region=rod.region)
            source = "hybrid_agree" if rod_valid and not conflict else "hybrid_line"
            secondary = rod.line
        elif rod_valid:
            chosen = rod
            source = "rod_fallback"
            secondary = line.line
        else:
            self.pending_count = 0
            self.pending_group = None
            return replace(rod, color="unknown", source="await_evidence",
                           rod_color=rod.color, line_color=line.color, secondary_line=line.line)
        group = self.group(chosen.color)
        if conflict and group != self.last_group:
            self.pending_count = self.pending_count+1 if self.pending_group == group else 1
            self.pending_group = group
            if self.pending_count < 2:
                return replace(chosen, action_ready=False, source="conflict_wait",
                               rod_color=rod.color, line_color=line.color, secondary_line=secondary)
        else:
            self.pending_count = 0
            self.pending_group = None
        self.last_group = self.group(chosen.color)
        return replace(chosen, source=source, rod_color=rod.color, line_color=line.color,
                       secondary_line=secondary)


class AdvancedReelVision:
    """16:9 advanced HUD and fishing-line detector; templates are bundled assets."""
    def __init__(self, templates, icon_threshold=.68, rod_templates=None):
        if not templates:
            raise ValueError("At least one icon template is required")
        self.templates = templates
        self.icon_threshold = icon_threshold
        self.rod = RodTailVision(rod_templates) if rod_templates else None
        self.fusion = ReelEvidenceFusion()
        self.red_decision = RedOnlyDecision()
        self._last_target = None
        self._last_policy = None
        self._line_lock=RedLineLock()
        self.line_region=RoundLineRegion()

    def icon_score(self, frame):
        """Fast HUD-only path; never waits for rod or fishing-line analysis."""
        search=icon_mask(cv2.cvtColor(frame[600:713,1160:1275],cv2.COLOR_BGR2HSV))
        return max(float(cv2.minMaxLoc(cv2.matchTemplate(search,t,cv2.TM_CCOEFF_NORMED))[1]) for t in self.templates)

    def _reset_candidates(self):
        self.fusion.reset()
        self.red_decision.reset()
        self._line_lock.reset()
        if self.rod is not None:
            self.rod.reset()

    def detect(self, frame, target="hybrid", captured_at=None, color_policy="three_color"):
        stamp=time.monotonic() if captured_at is None else captured_at
        target=target if target in {"hybrid","line"} else "hybrid"
        color_policy=color_policy if color_policy in {"three_color","red_only"} else "three_color"
        if target!=self._last_target or color_policy!=self._last_policy:
            self._reset_candidates()
            self._last_target=target;self._last_policy=color_policy
        if frame is None or not frame.size:
            self.line_region.cancel_pending()
            self._reset_candidates()
            return Observation()
        height,width=frame.shape[:2]
        if abs(width/height-16/9)>.01:
            raise ValueError("This offline calibration only supports 16:9 images")
        f=normalized(frame);hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
        search=icon_mask(hsv[600:713,1160:1275])
        score=max(float(cv2.minMaxLoc(cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED))[1]) for template in self.templates)
        self.line_region.presence(score>=self.icon_threshold,stamp)
        if score<self.icon_threshold:
            self._reset_candidates()
            return Observation(icon_score=score)
        rod=None;rod_observation=None
        if self.rod is not None and target=="hybrid":
            rod=self.rod.detect(f)
            rod_observation=Observation(True,rod.color,score,rod.line,rod.length,"rod_tail",rod.confidence,rod.box,rod.color)
        anchor=rod.line if rod is not None and rod.confidence>=.75 else None
        if color_policy=="red_only":
            red=cv2.inRange(hsv,(0,80,145),(12,255,255))|cv2.inRange(hsv,(172,80,145),(179,255,255))
            candidates=coarse_red_seed(restrict_to_region(red,self.line_region.region),min_length=120,return_candidates=True)
            tracked=self._line_lock.update(candidates)
            state="geometry_wait" if candidates and tracked is None else "line"
        else:
            candidates=self._detect_line(hsv,score,anchor,self.line_region.region,return_candidates=True)
            tracked=self._line_lock.update(candidates)
            state="geometry_wait" if candidates and tracked is None else "line"
        self.line_region.observe(tracked.line if tracked else None,stamp)
        line=Observation(True,tracked.color if tracked else "unknown",score,
                         tracked.line if tracked else None,tracked.length if tracked else 0.,
                         tracking_state=state,color_policy=color_policy,
                         display_line=tracked.display_line if tracked else None,line_region=self.line_region.region)
        if color_policy=="red_only":
            line_red=line.color=="red"
            rod_red=rod_observation is not None and rod_observation.color=="red" and rod_observation.rod_confidence>=.69
            confirmed=self.red_decision.update(line_red or rod_red,stamp)
            chosen=rod_observation if rod_red and not line_red else line
            source="red_line" if line_red else "red_rod" if rod_red else "red_pending_clear" if confirmed else "default_hold"
            return replace(chosen,color="red" if confirmed else "safe",source=source,
                rod_color=rod_observation.color if rod_observation else "unknown",line_color=line.color,
                tracking_state=state,color_policy=color_policy,line_region=self.line_region.region)
        if rod_observation is None:
            return line
        result=self.fusion.update(rod_observation,line,stamp)
        return replace(result,color_policy=color_policy,line_region=self.line_region.region,
                       display_line=line.display_line if result.line==line.line else None)

    @staticmethod
    def _detect_line(hsv, score, flat_anchor=None, region=None, return_candidates=False):
        roi = hsv[180:570, 100:1180]
        masks = {
            "white": cv2.inRange(roi, (0, 0, 205), (179, 55, 255)),
            "yellow": cv2.inRange(roi, (16, 55, 155), (45, 255, 255)),
            "red": (cv2.inRange(roi, (0, 80, 145), (15, 255, 255))
                    | cv2.inRange(roi, (172, 80, 145), (179, 255, 255))),
        }
        if region is not None:
            x,y,u,v=region
            masks={color:restrict_to_region(mask,(max(0,x-100),max(0,y-180),min(1079,u-100),min(389,v-180))) for color,mask in masks.items()}
        candidates=[LineCandidate(color,line,length) for color,mask in masks.items()
                    for length,line in thin_line_candidates(mask,flat_anchor) if length>=120]
        if return_candidates:
            return candidates
        if not candidates:
            return Observation(True, "unknown", score)
        selected=max(candidates,key=lambda c:c.length)
        return Observation(True,selected.color,score,selected.line,selected.length)


class ReelColorStabilizer:
    """Require two fresh safe-color frames before exiting a red phase.

    Unknown color, missing icon and time gaps still release immediately. No
    previous color is reused to bridge a missing/occluded rod.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_color = "unknown"
        self.safe_streak = 0
        self.last_stamp = None

    def update(self, observation, stamp):
        if self.last_stamp is not None and stamp - self.last_stamp > .18:
            self.reset()
        self.last_stamp = stamp
        raw = observation.color
        if not observation.advanced or raw == "unknown" or not observation.action_ready:
            self.reset()
            return observation
        if self.last_color == "red" and raw in {"white", "yellow"}:
            self.safe_streak += 1
            if self.safe_streak < 2:
                return replace(observation, color="red", raw_color=raw)
        else:
            self.safe_streak = 0
        self.last_color = raw
        color = "safe" if observation.source != "line" and raw in {"white", "yellow"} else raw
        return replace(observation, color=color, raw_color=raw)


class VirtualReelController:
    """Outputs virtual down/up events only; no Windows APIs or sleeps."""
    def __init__(self, tap_interval=.100, pulse_seconds=.030, max_age=.18, startup_hold_seconds=0.):
        if not 0 < pulse_seconds < tap_interval:
            raise ValueError("Pulse duration must be shorter than tap interval")
        self.tap_interval = tap_interval
        self.pulse_seconds = pulse_seconds
        self.max_age = max_age
        self.held = False
        self.state = "idle"
        self.hold_streak = 0
        self.last_time = None
        self.next_down = self.next_up = 0.
        self.startup_hold_seconds = max(0., float(startup_hold_seconds))
        self.entry_seen = False
        self.entry_confirmations = 0
        self.entry_hold_until = 0.
        self.absent_since = None

    def stop(self):
        events = ["left_up"] if self.held else []
        self.held = False
        self.state = "idle"
        self.hold_streak = 0
        self.next_down = self.next_up = 0.
        self.entry_confirmations = 0
        return events

    def step(self, observation, now, *, captured_at=None, allowed=True, fresh=True):
        captured_at = now if captured_at is None else captured_at
        gap = self.last_time is not None and now - self.last_time > self.max_age
        self.last_time = now
        if not observation.advanced:
            if fresh and 0 <= now-captured_at <= self.max_age:
                if self.absent_since is None:
                    self.absent_since = now
                elif now-self.absent_since >= .5:
                    self.entry_seen = False
        else:
            self.absent_since = None
        if (not allowed or gap or now - captured_at > self.max_age
                or captured_at > now + .01 or not observation.advanced):
            return self.stop()
        if self.startup_hold_seconds and not self.entry_seen:
            self.entry_confirmations += int(fresh)
            self.state = "confirm_entry"
            if self.entry_confirmations < 2:
                return []
            self.entry_seen = self.held = True
            self.entry_hold_until = now+self.startup_hold_seconds
            self.state = "lift"
            return ["left_down"]
        if self.state == "lift":
            if now < self.entry_hold_until:
                return []
            if observation.color_policy=="red_only" and observation.color=="safe" and observation.action_ready:
                self.state="hold"
                self.hold_streak=2
                return []
            # End the finite startup hold even when color is still unknown.
            # Subsequent ticks must qualify ordinary color-driven actions.
            return self.stop()
        if (not observation.action_ready
                or observation.color not in {"white", "yellow", "safe", "red"}):
            return self.stop()
        if observation.color in {"white", "yellow", "safe"}:
            self.hold_streak += int(fresh)
            if self.hold_streak < 2:
                events = ["left_up"] if self.held else []
                self.held = False
                self.state = "confirm_hold"
                return events
            self.state = "hold"
            if not self.held:
                self.held = True
                return ["left_down"]
            return []
        self.hold_streak = 0
        if self.state != "tap":
            events = ["left_up"] if self.held else []
            self.held = False
            self.state = "tap"
            self.next_down = now + .05
            return events
        if self.held and now >= self.next_up:
            self.held = False
            return ["left_up"]
        if not self.held and now >= self.next_down:
            self.held = True
            self.next_up = now + self.pulse_seconds
            # Anchor the cadence: Windows timer jitter must not accumulate on
            # every click. Skip overdue slots instead of sending catch-up bursts.
            self.next_down += self.tap_interval
            if self.next_down <= now:
                self.next_down = now + self.tap_interval
            return ["left_down"]
        return []


class AdvancedReelRuntime:
    """Latest-frame vision thread and 5 ms button clock, with fail-closed input.

    Button confirmations count distinct observations, never timer ticks. A
    stalled capture/vision/main loop expires its lease and releases the button.
    """

    def __init__(self, input_controller, template_dir: Path):
        self.input = input_controller
        self.template_dir = template_dir
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._frame_ready = threading.Event()
        self._threads = []
        self._vision = None
        self._pending = None
        self._generation = 0
        self._enabled = self._allowed = False
        self._heartbeat = 0.
        self._method = "sendinput_scan"
        self._interval_ms = 100
        self._target = "hybrid"
        self._color_policy = "three_color"
        self._color_filter = ReelColorStabilizer()
        self._observation = Observation()
        self._captured_at = 0.
        self._observation_id = self._used_id = 0
        self._last_icon_at = float("-inf")
        self._controller = VirtualReelController(startup_hold_seconds=1.2)
        self._hud_observation=None
        self._hud_at=0.
        self._hud_id=self._used_hud_id=0
        self._events=deque(maxlen=256)
        self._lift_started_at=None
        self._block_reason="等待高级图标"
        self._recent_red=None
        self._recent_red_at=float('-inf')
        self.error = ""

    def _event(self,message,level="info"):
        self._events.append((level,message))

    def drain_events(self):
        with self._lock:
            events=list(self._events);self._events.clear();return events

    def note_normal_reel(self):
        with self._lock:
            self._event(f"普通收杆单击完成，等待高级图标确认；当前图标分数={self._hud_observation.icon_score if self._hud_observation else 0:.3f}")

    def start(self):
        templates = [cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                     for p in sorted(self.template_dir.glob("advanced_reel_icon_*.png"))]
        if len(templates) != 6 or any(t is None or t.shape != (76, 69) for t in templates):
            raise ValueError("高级收杆图标模板缺失或损坏，请重新解压完整程序")
        self._vision = AdvancedReelVision(templates, rod_templates=load_rod_templates(self.template_dir))
        self._stop.clear()
        self._threads = [threading.Thread(target=target, name=name, daemon=True)
                         for target, name in ((self._vision_loop, "advanced-vision"),
                                              (self._button_loop, "advanced-button"))]
        for thread in self._threads:
            thread.start()

    def configure(self, *, enabled, allowed, interval_ms, method, target="hybrid", color_policy="three_color", now=None):
        now = time.monotonic() if now is None else now
        interval_ms = max(50, min(1000, int(interval_ms)))
        with self._lock:
            target = target if target in {"hybrid", "line"} else "hybrid"
            color_policy = color_policy if color_policy in {"red_only","three_color"} else "three_color"
            changed = ((enabled, allowed, interval_ms, method, target, color_policy) !=
                       (self._enabled, self._allowed, self._interval_ms, self._method, self._target,self._color_policy))
            self._heartbeat = now
            if changed:
                self._generation += 1
                self._pending = None
                self._observation = Observation()
                self._hud_observation=None
                self._recent_red=None
                self._color_filter.reset()
                self._last_icon_at = float("-inf")
                self._controller.stop()
                self.input.left_up()
                if self._lift_started_at is not None:
                    self._event(f"高级起竿提前释放：{(now-self._lift_started_at)*1000:.0f} ms，原因=设置或输入授权变化","warning")
                    self._lift_started_at=None
                # Preserve the per-round entry latch across focus/settings
                # changes; a brief interruption must not force another lift.
                self._controller.tap_interval = interval_ms / 1000
                self.error = ""
            self._enabled, self._allowed = bool(enabled), bool(allowed)
            self._interval_ms, self._method = interval_ms, method
            self._target = target
            self._color_policy = color_policy

    def submit(self, frame, captured_at):
        with self._lock:
            if not self._enabled:
                return
            generation = self._generation
        # Keep a private small copy: DXcam may reuse its capture buffer.
        height, width = frame.shape[:2]
        supported = height > 0 and abs(width / height - 16 / 9) <= .01
        small = normalized(frame).copy() if supported else None
        hud_score=self._vision.icon_score(small) if small is not None and self._vision is not None else 0.
        with self._lock:
            if generation == self._generation and self._enabled:
                present=hud_score>=self._vision.icon_threshold if self._vision is not None else False
                previous=bool(self._hud_observation and self._hud_observation.advanced)
                self._hud_observation=Observation(present,icon_score=hud_score)
                self._hud_at=captured_at;self._hud_id+=1
                if present:
                    self._last_icon_at=captured_at
                    if not previous:self._event(f"高级图标出现：分数={hud_score:.3f}，帧龄={(time.monotonic()-captured_at)*1000:.0f} ms")
                self._pending = (small, captured_at, generation)
                self._frame_ready.set()

    def _vision_loop(self):
        while not self._stop.is_set():
            self._frame_ready.wait(.05)
            with self._lock:
                pending, self._pending = self._pending, None
                self._frame_ready.clear()
            if pending is None:
                continue
            frame, captured_at, generation = pending
            error = ""
            try:
                observation = self._vision.detect(frame, target=self._target, captured_at=captured_at,color_policy=self._color_policy)
                if frame is None:
                    error = "高级收杆当前仅支持 16:9 游戏画面"
            except Exception as exc:
                observation = Observation()
                error = f"高级收杆识别失败：{type(exc).__name__}: {exc}"
            with self._lock:
                if generation != self._generation or self._stop.is_set():
                    continue
                if observation.line_region is not None and observation.line_region!=self._observation.line_region:
                    self._event(f"鱼线范围锁定：稳定识别 500 ms，区域={observation.line_region}；本轮忽略区域外候选")
                self._observation = observation if self._color_policy=="red_only" else self._color_filter.update(observation, captured_at)
                self._captured_at = captured_at
                self._observation_id += 1
                if observation.advanced:
                    self._last_icon_at = max(self._last_icon_at,captured_at)
                # Input failures are latched until settings are changed/restarted.
                if not self.error.startswith("高级收杆输入失败"):
                    self.error = error

    def _current_observation(self,now):
        if self._hud_observation is None:return self._observation,self._captured_at
        hud=self._hud_observation
        if not hud.advanced or now-self._hud_at>self._controller.max_age:
            self._recent_red=None
            return replace(hud,advanced=False),self._hud_at
        if self._observation.advanced and now-self._captured_at<=self._controller.max_age:
            uncertain=(self._observation.line_color=='red' or self._observation.tracking_state in {'await_line_seed','geometry_wait'})
            if (self._color_policy=='red_only' and self._observation.color=='safe' and uncertain
                    and self._recent_red is not None and now-self._recent_red_at<=.35):
                return replace(self._recent_red,source='red_result_grace',icon_score=hud.icon_score,
                               line=None,display_line=None,tip=None),self._hud_at
            if self._observation.color=='red':
                self._recent_red=self._observation;self._recent_red_at=self._captured_at
            elif self._observation.color in {'safe','white','yellow'}:
                self._recent_red=None
            return replace(self._observation,icon_score=hud.icon_score),self._hud_at
        if self._color_policy=='red_only' and self._recent_red is not None and now-self._recent_red_at<=.35:
            return replace(self._recent_red,source='red_result_grace',icon_score=hud.icon_score,line=None,
                           display_line=None,tip=None),self._hud_at
        return Observation(True,'safe' if self._color_policy=='red_only' else 'unknown',hud.icon_score,
                           source='color_wait',color_policy=self._color_policy),self._hud_at

    def tick(self, now=None):
        """One clock step; explicit time and fake input support offline tests."""
        now = time.monotonic() if now is None else now
        with self._lock:
            fresh = self._used_id != self._observation_id
            self._used_id = self._observation_id
            if self._hud_observation is not None:
                fresh=self._used_hud_id!=self._hud_id;self._used_hud_id=self._hud_id
            observation,captured_at=self._current_observation(now)
            previous_state=self._controller.state
            try:
                foreground=self.input.target_is_foreground
                allowed = bool(self._enabled and self._allowed and not self.error
                               and now - self._heartbeat <= .20
                               and not self.input.emergency_stopped and foreground)
                reason=('高级功能未启用' if not self._enabled else '自动输入未授权或会话暂停' if not self._allowed
                        else self.error if self.error else '急停锁定' if self.input.emergency_stopped
                        else '游戏失焦' if not foreground else '主循环心跳过期' if now-self._heartbeat>.20
                        else '高级图标画面过期' if now-captured_at>self._controller.max_age
                        else '高级图标未通过' if not observation.advanced else '')
                if reason and reason!=self._block_reason and self._hud_observation is not None and self._hud_observation.advanced:
                    self._event(f"高级输入等待：{reason}，图标帧龄={(now-captured_at)*1000:.0f} ms，颜色帧龄={(now-self._captured_at)*1000:.0f} ms",'warning')
                self._block_reason=reason
                events = self._controller.step(
                    observation, now, captured_at=captured_at,
                    allowed=allowed, fresh=fresh,
                )
                for event in events:
                    ok = (self.input.left_down(self._method) if event == "left_down"
                          else self.input.left_up())
                    if not ok:
                        self.error = f"高级收杆输入失败：{self.input.last_result}"
                        self._event(self.error,'error')
                        self._controller.stop()
                        break
                # Retry a failed release even after the virtual state is idle.
                if not self._controller.held and self.input.left_button_held:
                    self.input.left_up()
                state=self._controller.state
                if state=='lift' and previous_state!='lift' and self.input.left_button_held:
                    self._lift_started_at=now
                    self._event(f"高级起竿实际按下：固定 {self._controller.startup_hold_seconds*1000:.0f} ms，输入={self.input.last_result}，图标={observation.icon_score:.3f}，帧龄={(now-captured_at)*1000:.0f} ms")
                elif previous_state=='lift' and state!='lift' and self._lift_started_at is not None:
                    elapsed=(now-self._lift_started_at)*1000
                    complete=elapsed>=self._controller.startup_hold_seconds*1000-20 and not reason
                    cause='固定时长已到' if complete else reason or self.error or '输入时钟中断或颜色交接'
                    self._event(f"高级起竿{'完成' if complete else '提前释放'}：{elapsed:.0f} ms，交接={state}，原因={cause}",'info' if complete else 'warning')
                    self._lift_started_at=None
                elif state!=previous_state and state in {'hold','tap'}:
                    self._event(f"高级动作切换：{state}，颜色={observation.color}，来源={observation.source}")
            except Exception as exc:
                self.error = f"高级收杆输入失败：{type(exc).__name__}: {exc}"
                self._event(self.error,'error')
                self._controller.stop()
                self.input.left_up()

    def _button_loop(self):
        while not self._stop.wait(.005):
            self.tick()

    @property
    def busy(self):
        with self._lock:
            return bool(self.input.left_button_held or
                        (self._enabled and time.monotonic() - self._last_icon_at <= .30))

    def snapshot(self):
        with self._lock:
            now=time.monotonic()
            observation,captured_at=self._current_observation(now)
            fresh = now-captured_at <= self._controller.max_age
            return {"enabled": self._enabled, "active": observation.advanced and fresh,
                    "color": observation.color if fresh else "unknown",
                    "icon_score": observation.icon_score,
                    "line": observation.line if fresh else None,
                    "display_line": observation.display_line if fresh else None,
                    "line_region": self._observation.line_region if observation.advanced and fresh else None,
                    "region": observation.region if fresh else None,
                    "source": observation.source,
                    "target": self._target,
                    "rod_confidence": observation.rod_confidence,
                    "raw_color": observation.raw_color,
                    "rod_color": observation.rod_color,
                    "line_color": observation.line_color,
                    "action_ready": observation.action_ready,
                    "secondary_line": observation.secondary_line if fresh else None,
                    "tip": observation.tip if fresh else None,
                    "tracking_state": observation.tracking_state,
                    "color_policy": self._color_policy,
                    "hud_age_ms":max(0.,(now-captured_at)*1000),
                    "color_age_ms":max(0.,(now-self._captured_at)*1000),
                    "block_reason":self._block_reason,
                    "state": self._controller.state, "error": self.error,
                    "interval_ms": self._interval_ms,
                    "held": self.input.left_button_held}

    def suspend(self):
        with self._lock:
            self._generation += 1
            self._allowed = False
            self._pending = None
            self._observation = Observation()
            self._hud_observation=None
            self._recent_red=None
            self._color_filter.reset()
            self._controller.stop()
            self.input.left_up()
            if self._lift_started_at is not None:
                self._event(f"高级起竿提前释放：{(time.monotonic()-self._lift_started_at)*1000:.0f} ms，原因=会话或前台状态暂停",'warning')
                self._lift_started_at=None

    def close(self):
        self._stop.set()
        self._frame_ready.set()
        self.suspend()
        for thread in self._threads:
            thread.join(timeout=1.)
        self.input.left_up()
