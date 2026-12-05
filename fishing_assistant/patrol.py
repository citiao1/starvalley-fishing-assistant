"""Coastline visual auto-patrol: shoreline contour extraction, Pure-Pursuit steering, and stuck recovery.

All movement inputs are gated by foreground window ownership, emergency stop, and
explicit yield reasons (bite detection, advanced reeling, cooldown, auto-feed).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading

import cv2
import numpy as np

from .input_control import WindowsInputController


@dataclass(frozen=True)
class LandmarkDetection:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


@dataclass(frozen=True)
class CoastlineObservation:
    water_side: str
    left_water: float
    center_water: float
    right_water: float
    total_water: float
    shore_x: float | None = None
    shore_angle_deg: float | None = None
    shore_top_x: float | None = None
    shore_bot_x: float | None = None
    target_x: float | None = None
    motion_px: float = 0.0
    valid: bool = True
    landmarks: tuple[LandmarkDetection, ...] = ()


LANDMARK_CLASS_NAMES = {0: "pier", 1: "cliff_rock"}


@dataclass(frozen=True)
class PatrolCommand:
    keys: frozenset[int]
    sprint: bool
    yaw_dx: int
    state: str
    reason: str
    pitch_dy: int = 0


def deep_water_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Segment deep-blue/turquoise fishable ocean across day and night while rejecting grass/shoals."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    b = frame_bgr[:, :, 0].astype(np.int16)
    g = frame_bgr[:, :, 1].astype(np.int16)
    r = frame_bgr[:, :, 2].astype(np.int16)
    night_sea = (cv2.inRange(hsv, (94, 105, 72), (124, 255, 255)) > 0) & ((b - g) >= 12)
    day_sea = (
        (cv2.inRange(hsv, (90, 135, 105), (124, 255, 255)) > 0)
        & ((b - g) >= 4)
        & ((b - r) >= 65)
    )
    mask = (night_sea | day_sea).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def water_mask_hsv(hsv: np.ndarray) -> np.ndarray:
    """Legacy HSV-only helper kept for compatibility; prefer deep_water_mask(bgr)."""
    mask = cv2.inRange(hsv, (94, 105, 72), (124, 255, 255))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def analyze_coastline(
    frame_bgr: np.ndarray,
    water_side_hint: str = "auto",
) -> dict[str, float | None]:
    """Extract main sea region, scanline shoreline contour, and Pure-Pursuit look-ahead target."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return {
            "left_water": 0.0,
            "center_water": 0.0,
            "right_water": 0.0,
            "total_water": 0.0,
            "shore_x": None,
            "shore_angle_deg": None,
            "shore_top_x": None,
            "shore_bot_x": None,
            "target_x": None,
        }

    small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    raw_mask = deep_water_mask(small)

    # Keep only significant connected ocean components inside the playable band y=[24,152), x=[12,308).
    sea_mask = np.zeros_like(raw_mask)
    band_roi = raw_mask[24:152, 12:308]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(band_roi, connectivity=8)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(num_labels, dtype=bool)
        for idx in range(1, num_labels):
            if areas[idx] >= 120:
                keep[idx] = True
        sea_mask[24:152, 12:308] = np.where(keep[labels], 255, 0).astype(np.uint8)

    valid_mask = np.zeros((180, 320), dtype=bool)
    valid_mask[36:142, 19:301] = True
    valid_mask[81:142, 134:186] = False

    water_bool = sea_mask > 0

    def _ratio(y0: int, y1: int, x0: int, x1: int) -> float:
        region_valid = valid_mask[y0:y1, x0:x1]
        denom = int(region_valid.sum())
        if denom <= 0:
            return 0.0
        hits = int((water_bool[y0:y1, x0:x1] & region_valid).sum())
        return hits / denom

    left_water = _ratio(36, 142, 19, 115)
    center_water = _ratio(68, 132, 115, 205)
    right_water = _ratio(36, 142, 205, 301)
    total_water = _ratio(36, 142, 19, 301)

    side = (
        water_side_hint
        if water_side_hint in {"left", "right"}
        else ("left" if left_water >= right_water else "right")
    )

    # Scanline shoreline boundary extraction from y=38..136 step 2.
    pts_y: list[float] = []
    pts_x: list[float] = []
    for y in range(38, 138, 2):
        row = sea_mask[y, 12:308] > 0
        w_cnt = int(row.sum())
        if w_cnt < 8 or (len(row) - w_cnt) < 8:
            continue
        w_cols = np.where(row)[0]
        x_b = int(w_cols[-1] if side == "left" else w_cols[0]) + 12
        # Skip boundary points overlapping the character sprite.
        if y >= 81 and 134 <= x_b <= 186:
            continue
        pts_y.append(float(y))
        pts_x.append(float(x_b))

    shore_top_x: float | None = None
    shore_bot_x: float | None = None
    shore_mid_x: float | None = None
    shore_angle_deg: float | None = None
    target_x: float | None = None

    if len(pts_y) >= 6:
        ys = np.array(pts_y, dtype=np.float64)
        xs = np.array(pts_x, dtype=np.float64)
        m, c = np.polyfit(ys, xs, 1)
        residuals = np.abs(xs - (m * ys + c))
        inliers = residuals <= 22.0
        if int(inliers.sum()) >= 5:
            m, c = np.polyfit(ys[inliers], xs[inliers], 1)

        shore_top_x = _clamp01((m * 56.0 + c) / 320.0)
        shore_mid_x = _clamp01((m * 82.0 + c) / 320.0)
        shore_bot_x = _clamp01((m * 118.0 + c) / 320.0)
        shore_angle_deg = math.degrees(math.atan2((shore_top_x - shore_bot_x) * 320.0, 62.0))
        lookahead_x = 0.60 * shore_top_x + 0.40 * shore_mid_x
        shore_offset = 0.06 if side == "left" else -0.06
        target_x = max(0.08, min(0.92, lookahead_x + shore_offset))

    return {
        "left_water": round(left_water, 4),
        "center_water": round(center_water, 4),
        "right_water": round(right_water, 4),
        "total_water": round(total_water, 4),
        "shore_x": round(shore_mid_x, 4) if shore_mid_x is not None else None,
        "shore_angle_deg": round(shore_angle_deg, 2) if shore_angle_deg is not None else None,
        "shore_top_x": round(shore_top_x, 4) if shore_top_x is not None else None,
        "shore_bot_x": round(shore_bot_x, 4) if shore_bot_x is not None else None,
        "target_x": round(target_x, 4) if target_x is not None else None,
    }


class MotionTracker:
    """Estimate net 0.5s-equivalent land translation via sparse LK optical flow."""

    _WATER_DILATE_KERNEL = np.ones((15, 15), np.uint8)

    def __init__(self) -> None:
        self._steps: deque[tuple[float, float, float, float]] = deque(maxlen=64)
        self._prev_gray: np.ndarray | None = None
        self._prev_land_mask: np.ndarray | None = None
        self._prev_time: float | None = None
        self._first_time: float | None = None
        self._last_stamp: float | None = None

    def reset(self) -> None:
        self._steps.clear()
        self._prev_gray = None
        self._prev_land_mask = None
        self._prev_time = None
        self._first_time = None
        self._last_stamp = None

    @classmethod
    def _build_land_mask(cls, small_bgr: np.ndarray) -> np.ndarray:
        water = deep_water_mask(small_bgr)
        water_dil = cv2.dilate(water, cls._WATER_DILATE_KERNEL) > 0
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        foam = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 185)
        land = (~water_dil) & (~foam)
        mask = np.zeros((180, 320), dtype=np.uint8)
        mask[48:146, 24:296] = np.where(land[48:146, 24:296], 255, 0).astype(np.uint8)
        mask[72:146, 124:196] = 0
        return mask

    def _current_motion(self, now: float) -> float:
        while self._steps and now - self._steps[0][0] > 1.5:
            self._steps.popleft()
        if not self._steps:
            return 3.0
        sum_dx = sum(step[2] for step in self._steps)
        sum_dy = sum(step[3] for step in self._steps)
        total_dt = sum(step[1] for step in self._steps)
        if total_dt < 0.35:
            return 3.0
        span = max(0.50, total_dt)
        return float(math.hypot(sum_dx, sum_dy) * (0.50 / span))

    def update(self, frame_bgr: np.ndarray, now: float, yaw_active: bool = False) -> float:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            self.reset()
            return 0.0
        if self._last_stamp is not None and (now < self._last_stamp or now - self._last_stamp > 1.5):
            self.reset()
        self._last_stamp = now

        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        land_mask = self._build_land_mask(small)

        if self._prev_gray is None or self._prev_land_mask is None or self._prev_time is None:
            self._prev_gray = gray
            self._prev_land_mask = land_mask
            self._prev_time = now
            self._first_time = now
            return 3.0

        dt = now - self._prev_time
        if dt < 0.20:
            if self._first_time is not None and (now - self._first_time) < 0.35:
                return 3.0
            return self._current_motion(now)

        med_dx, med_dy = 0.0, 0.0
        pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=80,
            qualityLevel=0.02,
            minDistance=8,
            mask=self._prev_land_mask,
        )
        if pts is not None and len(pts) >= 5:
            nxt, st, err = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                pts,
                None,
                winSize=(15, 15),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
            )
            if nxt is not None and st is not None and err is not None:
                good = (st.reshape(-1) == 1) & (err.reshape(-1) < 18.0)
                if int(good.sum()) >= 4:
                    delta = (nxt[good] - pts[good]).reshape(-1, 2)
                    med_dx = float(np.median(delta[:, 0]))
                    med_dy = float(np.median(delta[:, 1]))
                    if not (math.isfinite(med_dx) and math.isfinite(med_dy)):
                        med_dx, med_dy = 0.0, 0.0

        if yaw_active:
            med_dx *= 0.20

        self._steps.append((now, dt, med_dx, med_dy))
        self._prev_gray = gray
        self._prev_land_mask = land_mask
        self._prev_time = now
        return self._current_motion(now)


class CoastlinePatrolPlanner:
    """Stateful Pure-Pursuit shoreline-following, obstacle-detour, and dead-end turnaround planner."""

    def __init__(self) -> None:
        self._locked_side: str | None = None
        self._pitch_lifted_ticks: int = 0
        self._realign_active: bool = False
        self._lost_since: float | None = None
        self._low_motion_since: float | None = None
        self._moving_since: float | None = None
        self._high_motion_streak: int = 0
        self._recover_until: float = 0.0
        self._recover_started_at: float = 0.0
        self._recover_mode: str = "detour"
        self._recover_old_side_sign: int = -1
        self._post_detour_until: float = 0.0
        self._recent_recoveries: deque[float] = deque(maxlen=6)
        self._cliff_streak: int = 0
        self._pier_streak: int = 0
        self._cliff_cooldown_until: float = 0.0
        self._pier_cooldown_until: float = 0.0

    def reset(self) -> None:
        self._locked_side = None
        self._pitch_lifted_ticks = 0
        self._realign_active = False
        self._lost_since = None
        self._low_motion_since = None
        self._moving_since = None
        self._high_motion_streak = 0
        self._recover_until = 0.0
        self._recover_started_at = 0.0
        self._recover_mode = "detour"
        self._recover_old_side_sign = -1
        self._post_detour_until = 0.0
        self._recent_recoveries.clear()
        self._cliff_streak = 0
        self._pier_streak = 0
        self._cliff_cooldown_until = 0.0
        self._pier_cooldown_until = 0.0

    def clear_motion_timer(self) -> None:
        self._low_motion_since = None
        self._moving_since = None
        self._high_motion_streak = 0
        self._cliff_streak = 0
        self._pier_streak = 0

    def _resolve_side(self, obs: CoastlineObservation, configured_side: str) -> str:
        if configured_side in {"left", "right"}:
            self._locked_side = configured_side
            return configured_side
        if self._locked_side in {"left", "right"}:
            return self._locked_side
        if obs.total_water >= 0.05 or abs(obs.left_water - obs.right_water) >= 0.05:
            self._locked_side = "left" if obs.left_water >= obs.right_water else "right"
            return self._locked_side
        return "left"

    @staticmethod
    def _has_blocking_cliff(obs: CoastlineObservation) -> bool:
        for lm in obs.landmarks:
            if lm.label != "cliff_rock" or lm.confidence < 0.45:
                continue
            cx = (lm.x1 + lm.x2) * 0.5
            width = lm.x2 - lm.x1
            if 0.12 <= cx <= 0.88 and lm.y2 >= 0.34 and width >= 0.18:
                return True
        return False

    @staticmethod
    def _blocking_pier_extent(obs: CoastlineObservation) -> tuple[bool, float]:
        piers = [
            lm for lm in obs.landmarks
            if lm.label == "pier" and lm.confidence >= 0.45
        ]
        if not piers:
            return False, 0.0
        min_x1 = min(lm.x1 for lm in piers)
        max_x2 = max(lm.x2 for lm in piers)
        max_y2 = max(lm.y2 for lm in piers)
        span_w = max_x2 - min_x1
        if max_y2 >= 0.36 and span_w >= 0.22 and min_x1 < 0.72 and max_x2 > 0.28:
            return True, max_y2
        return False, 0.0

    def step(
        self,
        obs: CoastlineObservation,
        now: float,
        configured_side: str = "auto",
        turn_sensitivity: float = 1.0,
        sprint_enabled: bool = False,
        stuck_timeout_seconds: float = 2.0,
    ) -> PatrolCommand:
        if not obs.valid:
            self.clear_motion_timer()
            return PatrolCommand(frozenset(), False, 0, "paused", "画面无效")

        side = self._resolve_side(obs, configured_side)
        side_sign = -1 if side == "left" else 1
        away_strafe = WindowsInputController.VK_D if side == "left" else WindowsInputController.VK_A
        toward_strafe = WindowsInputController.VK_A if side == "left" else WindowsInputController.VK_D

        locked_water = obs.left_water if side == "left" else obs.right_water
        opp_water = obs.right_water if side == "left" else obs.left_water

        if now < self._recover_until:
            self._realign_active = False
            elapsed = now - self._recover_started_at
            old_side_sign = self._recover_old_side_sign
            old_away_strafe = (
                WindowsInputController.VK_D
                if old_side_sign == -1
                else WindowsInputController.VK_A
            )
            old_toward_strafe = (
                WindowsInputController.VK_A
                if old_side_sign == -1
                else WindowsInputController.VK_D
            )
            if self._recover_mode == "cliff_uturn":
                if elapsed < 0.45:
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_S, old_away_strafe}),
                        False,
                        0,
                        "recover",
                        "识别到尽头岩石：后退脱离",
                    )
                if elapsed < 1.95:
                    yaw_dx = int(round(-old_side_sign * 175 * turn_sensitivity))
                    return PatrolCommand(
                        frozenset(),
                        False,
                        yaw_dx,
                        "recover",
                        "识别到尽头岩石：180° 掉头",
                    )
                return PatrolCommand(
                    frozenset({WindowsInputController.VK_W}),
                    False,
                    0,
                    "recover",
                    "识别到尽头岩石：沿反方向出发",
                )
            if self._recover_mode == "pier_escape":
                if elapsed < 1.15:
                    yaw_dx = int(round(-old_side_sign * 45 * turn_sensitivity)) if elapsed >= 0.65 else 0
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_S, old_away_strafe}),
                        False,
                        yaw_dx,
                        "recover",
                        "识别到近距码头：后退绕出坡道端头",
                    )
                if elapsed < 1.75:
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W, old_away_strafe}),
                        False,
                        0,
                        "recover",
                        "识别到近距码头：斜向绕过坡道端头",
                    )
                if elapsed < 2.85:
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W}),
                        False,
                        0,
                        "recover",
                        "识别到近距码头：沿沙滩直行通过",
                    )
                if locked_water >= 0.25 and obs.target_x is not None:
                    self._recover_until = 0.0
                else:
                    yaw_dx = int(round(old_side_sign * 95 * turn_sensitivity)) if elapsed < 3.50 else 0
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W, old_toward_strafe}),
                        False,
                        yaw_dx,
                        "recover",
                        "识别到近距码头：回切海边继续巡航",
                    )
            if self._recover_mode == "pier_bypass":
                if elapsed < 0.85:
                    yaw_dx = int(round(-old_side_sign * 50 * turn_sensitivity)) if elapsed < 0.45 else 0
                    return PatrolCommand(
                        frozenset({old_away_strafe}),
                        False,
                        yaw_dx,
                        "recover",
                        "识别到码头：横移远离码头",
                    )
                if elapsed < 1.45:
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W, old_away_strafe}),
                        False,
                        0,
                        "recover",
                        "识别到码头：向沙滩内侧绕过坡道",
                    )
                if elapsed < 2.45:
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W}),
                        False,
                        0,
                        "recover",
                        "识别到码头：沿沙滩直行通过",
                    )
                if locked_water >= 0.25 and obs.target_x is not None:
                    self._recover_until = 0.0
                else:
                    yaw_dx = int(round(old_side_sign * 95 * turn_sensitivity)) if elapsed < 3.10 else 0
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W, old_toward_strafe}),
                        False,
                        yaw_dx,
                        "recover",
                        "识别到码头：回切海边继续巡航",
                    )
            if now < self._recover_until:
                if self._recover_mode == "u_turn":
                    if elapsed < 0.45:
                        return PatrolCommand(
                            frozenset({WindowsInputController.VK_S}),
                            False,
                            0,
                            "recover",
                            "终点掉头：后退脱离",
                        )
                    yaw_dx = int(round(-side_sign * 165 * turn_sensitivity))
                    return PatrolCommand(
                        frozenset(),
                        False,
                        yaw_dx,
                        "recover",
                        "终点掉头：原地转身",
                    )
                if elapsed < 0.45:
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_S, away_strafe}),
                        False,
                        0,
                        "recover",
                        "障碍绕行：后退向岸侧",
                    )
                if elapsed < 1.25:
                    yaw_dx = int(round(-side_sign * 90 * turn_sensitivity))
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_W, away_strafe}),
                        False,
                        yaw_dx,
                        "recover",
                        "障碍绕行：转向绕开直角/障碍",
                    )
                return PatrolCommand(
                    frozenset({WindowsInputController.VK_W}),
                    False,
                    0,
                    "recover",
                    "障碍绕行：直行通过",
                )

        # Dedicated landmark recognition maneuvers (cliff_rock U-turn & pier inland bypass/escape).
        if now >= self._cliff_cooldown_until and self._has_blocking_cliff(obs):
            self._cliff_streak += 1
        else:
            self._cliff_streak = 0
        has_pier, pier_max_y2 = self._blocking_pier_extent(obs)
        pier_cooldown_ok = (now >= self._pier_cooldown_until) or (
            pier_max_y2 >= 0.62 and now >= self._recover_until + 0.50
        )
        if has_pier and pier_cooldown_ok:
            self._pier_streak += 1
        else:
            self._pier_streak = 0

        if self._cliff_streak >= 2:
            self._cliff_streak = 0
            self._pier_streak = 0
            self._low_motion_since = None
            self._recover_mode = "cliff_uturn"
            self._recover_started_at = now
            self._recover_until = now + 2.35
            self._cliff_cooldown_until = now + 7.5
            self._recover_old_side_sign = side_sign
            if configured_side == "auto":
                self._locked_side = "right" if side == "left" else "left"
            return PatrolCommand(
                frozenset({WindowsInputController.VK_S, away_strafe}),
                False,
                0,
                "recover",
                "识别到尽头岩石：后退脱离",
            )

        if self._pier_streak >= 2:
            self._pier_streak = 0
            self._cliff_streak = 0
            self._low_motion_since = None
            self._recover_started_at = now
            self._recover_old_side_sign = side_sign
            if pier_max_y2 >= 0.54:
                self._recover_mode = "pier_escape"
                self._recover_until = now + 3.95
                self._post_detour_until = 0.0
                self._pier_cooldown_until = now + 8.0
                return PatrolCommand(
                    frozenset({WindowsInputController.VK_S, away_strafe}),
                    False,
                    0,
                    "recover",
                    "识别到近距码头：后退绕出坡道端头",
                )
            self._recover_mode = "pier_bypass"
            self._recover_until = now + 3.55
            self._post_detour_until = 0.0
            self._pier_cooldown_until = now + 7.5
            return PatrolCommand(
                frozenset({away_strafe}),
                False,
                int(round(-side_sign * 50 * turn_sensitivity)),
                "recover",
                "识别到码头：横移远离码头",
            )

        # Wrong-side camera realignment: keep original locked side, sweep ocean back onto locked side.
        if (opp_water >= 0.10 and locked_water <= 0.04) or (
            self._realign_active
            and not (locked_water >= 0.16 and locked_water > opp_water)
            and obs.total_water >= 0.03
        ):
            self._realign_active = True
            self.clear_motion_timer()
            return PatrolCommand(
                frozenset(),
                False,
                int(round(-side_sign * 155 * turn_sensitivity)),
                "realign_side",
                "海面在反侧：保持原方向旋转找回正确海侧",
            )
        self._realign_active = False

        # Lost ocean: lift camera pitch to see the horizon, spin to locate sea, then walk forward to shore.
        if obs.total_water < 0.03 and obs.target_x is None:
            self.clear_motion_timer()
            if self._lost_since is None:
                self._lost_since = now
            lost_for = now - self._lost_since
            if self._pitch_lifted_ticks < 6:
                pitch_dy = -40
                self._pitch_lifted_ticks += 1
            else:
                pitch_dy = 0
            yaw_dx = int(round(side_sign * 130 * turn_sensitivity))
            if lost_for < 1.50:
                keys = frozenset()
                reason = "未见海面：抬头向海侧转身搜寻"
            else:
                cycle = (lost_for - 1.50) % 2.10
                if cycle < 1.20:
                    keys = frozenset({WindowsInputController.VK_W})
                    yaw_dx = 0
                    reason = "未见海面：向海侧前行找回海岸线"
                else:
                    keys = frozenset()
                    reason = "未见海面：抬头扫视寻找海岸线"
            return PatrolCommand(keys, False, yaw_dx, "search_shore", reason, pitch_dy=pitch_dy)
        self._lost_since = None

        # Wave-immune stuck detection (1.5s net LK displacement, scaled to 0.5s).
        if obs.motion_px >= 3.0:
            self._high_motion_streak += 1
            if self._high_motion_streak >= 2:
                self._low_motion_since = None
            if self._moving_since is None:
                self._moving_since = now
            elif now - self._moving_since >= 2.5:
                self._recent_recoveries.clear()
        else:
            self._high_motion_streak = 0
            self._moving_since = None
            if obs.motion_px < 2.2:
                if self._low_motion_since is None:
                    self._low_motion_since = now
                elif now - self._low_motion_since >= max(1.0, stuck_timeout_seconds):
                    self._low_motion_since = None
                    while self._recent_recoveries and now - self._recent_recoveries[0] > 14.0:
                        self._recent_recoveries.popleft()
                    self._recent_recoveries.append(now)
                    is_u_turn = len(self._recent_recoveries) >= 2
                    self._recover_mode = "u_turn" if is_u_turn else "detour"
                    self._recover_started_at = now
                    if is_u_turn:
                        self._recover_until = now + 2.25
                        if configured_side == "auto":
                            self._locked_side = "right" if side == "left" else "left"
                        return PatrolCommand(
                            frozenset({WindowsInputController.VK_S}),
                            False,
                            0,
                            "recover",
                            "连续受阻：触发终点掉头",
                        )
                    self._recover_until = now + 1.85
                    self._post_detour_until = self._recover_until + 0.40
                    return PatrolCommand(
                        frozenset({WindowsInputController.VK_S, away_strafe}),
                        False,
                        0,
                        "recover",
                        "触发障碍绕行",
                    )

        # Open ocean filling almost entire screen with no shoreline: skirt away.
        if obs.total_water > 0.88:
            yaw_dx = int(round(-side_sign * 110 * turn_sensitivity))
            return PatrolCommand(
                frozenset({WindowsInputController.VK_W, away_strafe}),
                False,
                yaw_dx,
                "avoid_water",
                "前方全为深海，向岸侧避让",
            )

        keys = {WindowsInputController.VK_W}
        limit = max(30, int(round(125 * turn_sensitivity)))

        # Perspective-compensated Seaward Pure-Pursuit shoreline contour steering.
        if obs.target_x is not None and obs.shore_top_x is not None and obs.shore_bot_x is not None:
            expected_slope = -0.22 if side == "right" else 0.22
            e_pos = obs.target_x - 0.50
            e_heading = (obs.shore_top_x - obs.shore_bot_x) - expected_slope
            near_water = obs.left_water if side == "left" else obs.right_water
            concave_bend = (
                (side == "left" and (obs.shore_top_x > 0.54 or obs.center_water > 0.22))
                or (side == "right" and (obs.shore_top_x < 0.44 or obs.center_water > 0.22))
            )
            sea_bias = (
                0.0
                if concave_bend
                else (side_sign * (0.55 - near_water) * 0.90 if near_water < 0.55 else 0.0)
            )
            steer = 1.65 * e_pos + 1.15 * e_heading + sea_bias
            if now < self._post_detour_until and (side_sign * steer) > 0:
                steer *= 0.30

            if abs(steer) < 0.05:
                yaw_dx = 0
            else:
                yaw_dx = max(-limit, min(limit, int(round(steer * 185.0 * turn_sensitivity))))

            if (
                obs.center_water > 0.38
                or (
                    obs.center_water > 0.26
                    and (
                        (side == "left" and obs.shore_top_x > 0.50)
                        or (side == "right" and obs.shore_top_x < 0.50)
                    )
                )
                or (side == "right" and obs.shore_bot_x < 0.44)
                or (side == "left" and obs.shore_bot_x > 0.56)
            ):
                keys.add(away_strafe)

            restore_pitch = 0
            if obs.total_water >= 0.06 and self._pitch_lifted_ticks > 0:
                self._pitch_lifted_ticks -= 1
                restore_pitch = 25

            aligned = abs(steer) < 0.28 and len(keys) == 1
            return PatrolCommand(
                frozenset(keys),
                bool(sprint_enabled and aligned),
                yaw_dx,
                "patrol",
                "Pure-Pursuit 沿海岸线巡航",
                pitch_dy=restore_pitch,
            )

        # Fallback when water is visible but too few scanlines were fitted (e.g. pier corner).
        near_water = obs.left_water if side == "left" else obs.right_water
        if obs.center_water > 0.50:
            yaw_dx = int(round(-side_sign * 95 * turn_sensitivity))
            keys.add(away_strafe)
        elif near_water < 0.40:
            yaw_dx = int(round(side_sign * 100 * turn_sensitivity))
        else:
            yaw_dx = 0
        restore_pitch = 0
        if obs.total_water >= 0.06 and self._pitch_lifted_ticks > 0:
            self._pitch_lifted_ticks -= 1
            restore_pitch = 25
        return PatrolCommand(
            frozenset(keys),
            False,
            yaw_dx,
            "patrol",
            "沿可见海侧巡航",
            pitch_dy=restore_pitch,
        )


class PatrolRuntime:
    """Thread-safe runtime bridge between DetectionWorker and WindowsInputController."""

    def __init__(self, input_controller: WindowsInputController) -> None:
        self._input = input_controller
        self._lock = threading.RLock()
        self._motion = MotionTracker()
        self._planner = CoastlinePatrolPlanner()

        self._enabled = False
        self._allowed = False
        self._water_side = "auto"
        self._sprint_enabled = False
        self._turn_sensitivity = 1.0
        self._stuck_timeout_seconds = 2.0
        self._input_method = "sendinput_scan"

        self._last_yaw_at = 0.0
        self._last_sent_yaw_at = 0.0
        self._last_sent_yaw_dx = 0
        self._w_held_since: float | None = None
        self._sprint_tapped_for_run = False
        self._landmark_detector = None
        self._last_landmark_at = 0.0
        self._latest_landmarks: tuple[LandmarkDetection, ...] = ()
        self._latest_landmark_boxes: list[dict[str, object]] = []
        self._snapshot: dict[str, object] = self._empty_snapshot()

    def set_landmark_detector(self, detector) -> None:
        with self._lock:
            self._landmark_detector = detector
            self._last_landmark_at = 0.0
            self._latest_landmarks = ()
            self._latest_landmark_boxes = []

    @staticmethod
    def _empty_snapshot() -> dict[str, object]:
        return {
            "enabled": False,
            "allowed": False,
            "state": "idle",
            "reason": "未开启",
            "water_side": "auto",
            "resolved_side": "left",
            "left_water": 0.0,
            "center_water": 0.0,
            "right_water": 0.0,
            "total_water": 0.0,
            "shore_x": None,
            "shore_top_x": None,
            "shore_bot_x": None,
            "target_x": None,
            "motion_px": 0.0,
            "yaw_dx": 0,
            "keys": "",
            "sprint": False,
            "landmarks": [],
        }

    def configure(
        self,
        *,
        enabled: bool,
        allowed: bool,
        water_side: str = "auto",
        sprint_enabled: bool = False,
        turn_sensitivity: float = 1.0,
        stuck_timeout_seconds: float = 2.0,
        method: str = "sendinput_scan",
    ) -> None:
        with self._lock:
            was_enabled = self._enabled
            self._enabled = bool(enabled)
            self._allowed = bool(allowed)
            self._water_side = water_side if water_side in {"auto", "left", "right"} else "auto"
            self._sprint_enabled = bool(sprint_enabled)
            self._turn_sensitivity = max(0.2, min(3.0, float(turn_sensitivity)))
            self._stuck_timeout_seconds = max(1.0, min(8.0, float(stuck_timeout_seconds)))
            self._input_method = method

            if not self._enabled:
                self._input.release_movement_inputs()
                self._motion.reset()
                self._planner.reset()
                self._w_held_since = None
                self._sprint_tapped_for_run = False
                self._last_sent_yaw_dx = 0
                self._latest_landmarks = ()
                self._latest_landmark_boxes = []
                self._snapshot = self._empty_snapshot()
                return

            if not was_enabled:
                self._motion.reset()
                self._planner.reset()
                self._w_held_since = None
                self._sprint_tapped_for_run = False
                self._last_sent_yaw_dx = 0
                self._latest_landmarks = ()
                self._latest_landmark_boxes = []

            if not self._allowed:
                self._input.release_movement_inputs()
                self._planner.clear_motion_timer()
                self._w_held_since = None
                self._sprint_tapped_for_run = False
                self._last_sent_yaw_dx = 0
                self._snapshot["enabled"] = True
                self._snapshot["allowed"] = False
                self._snapshot["state"] = "paused"
                self._snapshot["reason"] = "仅识别/未授权"
                self._snapshot["keys"] = ""
                self._snapshot["sprint"] = False
                self._snapshot["yaw_dx"] = 0

    def update(self, frame: np.ndarray, now: float, yield_reason: str = "") -> dict[str, object]:
        with self._lock:
            if not self._enabled:
                return dict(self._snapshot)

            side_hint = self._planner._locked_side or self._water_side
            metrics = analyze_coastline(frame, water_side_hint=side_hint)
            yaw_active = (
                abs(self._last_sent_yaw_dx) >= 20
                and (now - self._last_sent_yaw_at) <= 0.35
            )
            motion_px = self._motion.update(frame, now, yaw_active=yaw_active)
            if (
                self._landmark_detector is not None
                and frame is not None
                and frame.size > 0
                and (now - self._last_landmark_at >= 0.20)
            ):
                self._last_landmark_at = now
                try:
                    raw_dets = self._landmark_detector.detect_multiclass(frame)
                except Exception:
                    raw_dets = []
                fh, fw = frame.shape[:2]
                norm_dets: list[LandmarkDetection] = []
                box_dicts: list[dict[str, object]] = []
                if fw > 0 and fh > 0:
                    for cls_id, x1, y1, x2, y2, conf in raw_dets:
                        label = LANDMARK_CLASS_NAMES.get(int(cls_id))
                        if not label:
                            continue
                        norm_dets.append(
                            LandmarkDetection(
                                label=label,
                                x1=x1 / fw,
                                y1=y1 / fh,
                                x2=x2 / fw,
                                y2=y2 / fh,
                                confidence=float(conf),
                            )
                        )
                        box_dicts.append(
                            {
                                "label": label,
                                "box": (int(x1), int(y1), int(x2), int(y2)),
                                "confidence": float(conf),
                            }
                        )
                self._latest_landmarks = tuple(norm_dets)
                self._latest_landmark_boxes = box_dicts
            obs = CoastlineObservation(
                water_side=self._water_side,
                left_water=float(metrics["left_water"] or 0.0),
                center_water=float(metrics["center_water"] or 0.0),
                right_water=float(metrics["right_water"] or 0.0),
                total_water=float(metrics["total_water"] or 0.0),
                shore_x=metrics["shore_x"],
                shore_angle_deg=metrics["shore_angle_deg"],
                shore_top_x=metrics["shore_top_x"],
                shore_bot_x=metrics["shore_bot_x"],
                target_x=metrics["target_x"],
                motion_px=motion_px,
                valid=frame is not None and frame.size > 0,
                landmarks=self._latest_landmarks,
            )

            resolved_side = self._planner._resolve_side(obs, self._water_side)
            if yield_reason or not self._allowed:
                self._input.release_movement_inputs()
                self._planner.clear_motion_timer()
                self._w_held_since = None
                self._sprint_tapped_for_run = False
                self._last_sent_yaw_dx = 0
                reason = yield_reason or "仅识别/未授权"
                self._snapshot = {
                    "enabled": True,
                    "allowed": self._allowed,
                    "state": "paused",
                    "reason": reason,
                    "water_side": self._water_side,
                    "resolved_side": resolved_side,
                    "left_water": obs.left_water,
                    "center_water": obs.center_water,
                    "right_water": obs.right_water,
                    "total_water": obs.total_water,
                    "shore_x": obs.shore_x,
                    "shore_top_x": obs.shore_top_x,
                    "shore_bot_x": obs.shore_bot_x,
                    "target_x": obs.target_x,
                    "motion_px": round(motion_px, 2),
                    "yaw_dx": 0,
                    "keys": "",
                    "sprint": False,
                    "landmarks": list(self._latest_landmark_boxes),
                }
                return dict(self._snapshot)

            cmd = self._planner.step(
                obs,
                now,
                configured_side=self._water_side,
                turn_sensitivity=self._turn_sensitivity,
                sprint_enabled=self._sprint_enabled,
                stuck_timeout_seconds=self._stuck_timeout_seconds,
            )

            self._input.set_held_keys(cmd.keys, method=self._input_method)
            if WindowsInputController.VK_W in cmd.keys and cmd.state == "patrol":
                if self._w_held_since is None:
                    self._w_held_since = now
                if (
                    cmd.sprint
                    and not self._sprint_tapped_for_run
                    and now - self._w_held_since >= 0.25
                ):
                    if self._input.tap_key(
                        WindowsInputController.VK_SHIFT,
                        method=self._input_method,
                    ):
                        self._sprint_tapped_for_run = True
            else:
                self._w_held_since = None
                self._sprint_tapped_for_run = False

            sent_yaw = 0
            if (cmd.yaw_dx != 0 or cmd.pitch_dy != 0) and now - self._last_yaw_at >= 0.04:
                if self._input.move_mouse_relative(cmd.yaw_dx, cmd.pitch_dy):
                    sent_yaw = cmd.yaw_dx
                    self._last_yaw_at = now
                    if cmd.yaw_dx != 0:
                        self._last_sent_yaw_at = now
                        self._last_sent_yaw_dx = cmd.yaw_dx

            key_names = "+".join(
                name
                for vk, name in (
                    (WindowsInputController.VK_W, "W"),
                    (WindowsInputController.VK_A, "A"),
                    (WindowsInputController.VK_S, "S"),
                    (WindowsInputController.VK_D, "D"),
                )
                if vk in cmd.keys
            )
            self._snapshot = {
                "enabled": True,
                "allowed": True,
                "state": cmd.state,
                "reason": cmd.reason,
                "water_side": self._water_side,
                "resolved_side": self._planner._locked_side or resolved_side,
                "left_water": obs.left_water,
                "center_water": obs.center_water,
                "right_water": obs.right_water,
                "total_water": obs.total_water,
                "shore_x": obs.shore_x,
                "shore_top_x": obs.shore_top_x,
                "shore_bot_x": obs.shore_bot_x,
                "target_x": obs.target_x,
                "motion_px": round(motion_px, 2),
                "yaw_dx": sent_yaw or cmd.yaw_dx,
                "keys": key_names or "-",
                "sprint": cmd.sprint,
                "landmarks": list(self._latest_landmark_boxes),
            }
            return dict(self._snapshot)

    def suspend(self, reason: str = "已暂停") -> None:
        with self._lock:
            self._input.release_movement_inputs()
            self._motion.reset()
            self._planner.clear_motion_timer()
            self._w_held_since = None
            self._sprint_tapped_for_run = False
            self._last_sent_yaw_dx = 0
            if self._enabled:
                self._snapshot["state"] = "paused"
                self._snapshot["reason"] = reason
                self._snapshot["keys"] = ""
                self._snapshot["sprint"] = False
                self._snapshot["yaw_dx"] = 0

    def close(self) -> None:
        with self._lock:
            self._input.release_movement_inputs()
            self._motion.reset()
            self._planner.reset()
            self._w_held_since = None
            self._sprint_tapped_for_run = False
            self._last_sent_yaw_dx = 0
            self._latest_landmarks = ()
            self._latest_landmark_boxes = []
            self._enabled = False
            self._allowed = False
            self._snapshot = self._empty_snapshot()

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return dict(self._snapshot)
