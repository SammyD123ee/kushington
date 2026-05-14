"""play_ball.py – Batted-ball physics and fielder pursuit."""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

import pygame

Vec2 = pygame.math.Vector2

# ── Physics constants ─────────────────────────────────────────────────────────

_GRAVITY     = 900.0   # px/sec² — downward acceleration
_DRAG_60FPS  = 0.985   # horizontal drag per frame at 60 fps
_REST_SPEED  = 30.0    # px/sec — |vel| below this → at_rest

# ── Launch tables ─────────────────────────────────────────────────────────────

_BASE_SPEED: dict[str, float] = {
    "CONTACT": 220.0,
    "REGULAR": 300.0,
    "POWER":   400.0,
}
_BASE_VELZ: dict[str, float] = {
    "CONTACT":  60.0,   # grounder tendency
    "REGULAR": 200.0,   # line drive
    "POWER":   380.0,   # fly ball
}

# ── Fielder constants ─────────────────────────────────────────────────────────

_FIELDER_SPEED   = 220.0   # px/sec
_CATCH_RADIUS    = 20.0    # px — enlarged to prevent frame-timing misses
_CATCH_MAX_H     = 30.0    # px altitude at which fielder can still catch
_CONFIRM_MS      = 1000.0  # ms — green dot lingers after catch
_CATCH_FREEZE_MS = 150.0   # ms — ball freezes at fielder before catch completes


# ── BattedBall ────────────────────────────────────────────────────────────────

class BattedBall:
    """2-D ball with altitude simulation. Created on fair contact."""

    def __init__(self) -> None:
        self.pos:            Vec2             = Vec2(0, 0)
        self.vel:            Vec2             = Vec2(0, 0)   # px/sec, horizontal
        self.height:         float            = 0.0          # px above ground
        self.vel_z:          float            = 0.0          # px/sec vertical
        self.airborne:       bool             = False
        self.at_rest:        bool             = False
        self.caught_by:      Optional[object] = None         # Fielder ref
        self.frozen:         bool             = False        # physics paused during catch freeze
        self.passed_pitcher: bool             = False        # pitcher flinched; ball continues

    def launch(self, swing_type_name: str, timing_t: float,
               hit_angle_deg: float, start_pos: Tuple[int, int]) -> None:
        self.pos            = Vec2(start_pos)
        self.height         = 0.0
        self.airborne       = True
        self.at_rest        = False
        self.caught_by      = None
        self.frozen         = False
        self.passed_pitcher = False

        speed_mult = 0.7 + 0.6 * math.sin(math.pi * timing_t)
        h_speed    = _BASE_SPEED[swing_type_name] * speed_mult

        rad      = math.radians(hit_angle_deg)
        self.vel = Vec2(math.cos(rad), -math.sin(rad)) * h_speed

        z_mult    = 0.6 + 0.8 * math.sin(math.pi * timing_t)
        self.vel_z = _BASE_VELZ[swing_type_name] * z_mult

    def predicted_landing(self) -> Vec2:
        """Estimate where the ball will come to rest (for fielder assignment).

        Uses horizontal drag formula: total remaining distance ≈ speed / (fps*(1-drag)).
        Ignores altitude — good enough for zone selection; exact for grounders,
        a slight underestimate for high fly balls (which travel further in the air).
        """
        vel_len = self.vel.length()
        if vel_len < 1.0:
            return Vec2(self.pos)
        remaining_px = vel_len / (60.0 * (1.0 - _DRAG_60FPS))
        return self.pos + self.vel.normalize() * remaining_px

    def update(self, dt_ms: float) -> None:
        if self.at_rest or self.caught_by is not None or self.frozen:
            return
        dt_s = dt_ms / 1000.0
        drag = _DRAG_60FPS ** (dt_ms / 16.667)
        self.vel *= drag
        if self.airborne:
            self.vel_z -= _GRAVITY * dt_s
            self.height += self.vel_z * dt_s
            if self.height <= 0.0:
                self.height   = 0.0
                self.vel_z    = 0.0
                self.airborne = False
        self.pos += self.vel * dt_s
        if not self.airborne and self.vel.length() < _REST_SPEED:
            self.at_rest = True


# ── Fielder ───────────────────────────────────────────────────────────────────

class Fielder:
    """One defensive player: home position, current position, pursuit logic."""

    def __init__(self, abbr: str, home: Tuple[int, int]) -> None:
        self.abbr          = abbr
        self.home          = Vec2(home)
        self.pos           = Vec2(home)
        self.is_pitcher    = (abbr == "P")
        self._confirm_ms   = 0.0
        self._freeze_ms    = 0.0
        self._freeze_ball: Optional[BattedBall] = None

    @property
    def confirm_visible(self) -> bool:
        return self._confirm_ms > 0.0

    def pursue(self, dt_ms: float, target: Vec2) -> None:
        to   = target - self.pos
        dist = to.length()
        step = _FIELDER_SPEED * dt_ms / 1000.0
        if dist <= step:
            self.pos = Vec2(target)
        else:
            self.pos += to.normalize() * step

    def try_catch(self, ball: BattedBall) -> bool:
        if self._freeze_ball is not None:
            return False   # already in catch-freeze for this ball
        catchable = not ball.airborne or ball.height < _CATCH_MAX_H
        if not catchable or self.pos.distance_to(ball.pos) > _CATCH_RADIUS:
            return False
        if self.is_pitcher:
            if ball.passed_pitcher:
                return False   # already flinched; downstream fielders handle it
            speed = ball.vel.length()
            if random.random() >= max(0.0, 1.0 - speed / 350.0):
                ball.passed_pitcher = True   # hard liner, pitcher flinches
                return False
        # Initiate freeze: stop ball physics, complete catch after delay
        ball.frozen       = True
        ball.vel          = Vec2(0.0, 0.0)
        ball.vel_z        = 0.0
        self._freeze_ms   = _CATCH_FREEZE_MS
        self._freeze_ball = ball
        return False

    def update_confirm(self, dt_ms: float) -> None:
        if self._confirm_ms > 0.0:
            self._confirm_ms = max(0.0, self._confirm_ms - dt_ms)
        if self._freeze_ms > 0.0:
            self._freeze_ms = max(0.0, self._freeze_ms - dt_ms)
            if self._freeze_ms == 0.0 and self._freeze_ball is not None:
                ball              = self._freeze_ball
                self.pos          = Vec2(ball.pos)   # snap fielder to exact catch point
                ball.caught_by    = self
                ball.vel          = Vec2(0.0, 0.0)
                ball.vel_z        = 0.0
                ball.airborne     = False
                ball.at_rest      = True
                ball.frozen       = False
                self._freeze_ball = None
                self._confirm_ms  = _CONFIRM_MS

    def reset(self) -> None:
        self.pos          = Vec2(self.home)
        self._confirm_ms  = 0.0
        self._freeze_ms   = 0.0
        self._freeze_ball = None


# ── Zone logic ────────────────────────────────────────────────────────────────

def responsible_fielder(bx: float, by: float,
                        plate_x: float,
                        mound_x: float, mound_y: float,
                        fence_r: float) -> str:
    """Return the abbreviation of the fielder responsible for this ball position."""
    dist = math.hypot(bx - mound_x, by - mound_y)
    if dist > fence_r * 0.667:
        if bx < plate_x - 50:
            return "LF"
        if bx > plate_x + 50:
            return "RF"
        return "CF"
    if bx < plate_x - 60:
        return "3B"
    if bx > plate_x + 60:
        return "1B"
    if by < mound_y:
        return "SS" if bx <= mound_x else "2B"
    return "P"
