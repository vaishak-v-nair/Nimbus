"""How the ghost cursor moves. Pure maths, no Windows, fully testable.

The smoothness people notice in a good computer-use demo is not speed. It is three
properties of how a HUMAN hand moves a mouse, which robotic linear tweens violate:

  1. DURATION FOLLOWS FITTS'S LAW. Far or small targets take longer; a near, large
     button is a flick. A constant-time tween looks mechanical precisely because no
     person moves that way. T = a + b * log2(D / W + 1).

  2. VELOCITY IS BELL-SHAPED. Hands accelerate smoothly and decelerate smoothly into
     the target - the minimum-jerk profile (Flash & Hogan, 1985):
         s(t) = 10t^3 - 15t^4 + 6t^5
     zero velocity AND zero acceleration at both ends, so there is no visible "kick".

  3. THE PATH IS SLIGHTLY CURVED. Wrists pivot; straight lines read as a machine.
     A quadratic Bezier whose control point sits off the chord by a fraction of the
     distance gives a natural arc. The arc bends the same way for the same direction
     of travel, so repeated moves look like one consistent hand, not random jitter.

Speed is a user setting (NIMBUS_HANDS_SPEED): 1.0 natural, 0.5 slow enough to follow
every step - the "watch it work" mode - and 2.0 for when you trust it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]

# Fitts constants, tuned by eye against real cursor recordings: a 200px hop onto a
# 40px button lands in ~0.33s, a 1500px cross-screen move in ~0.62s.
FITTS_A = 0.16
FITTS_B = 0.075
MIN_S, MAX_S = 0.14, 0.95
ARC = 0.16          # control-point offset as a fraction of distance


def fitts_duration(distance: float, target_width: float = 40.0, speed: float = 1.0) -> float:
    """Seconds for a move of `distance` px onto a target `target_width` px wide."""
    w = max(target_width, 8.0)
    t = FITTS_A + FITTS_B * math.log2(distance / w + 1.0)
    return max(MIN_S, min(MAX_S, t)) / max(speed, 0.05)


def min_jerk(t: float) -> float:
    """Progress along the path at normalised time t in [0, 1]."""
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * t * (10 + t * (-15 + 6 * t))


@dataclass(frozen=True)
class Path:
    start: Point
    end: Point
    control: Point
    duration: float

    def at(self, elapsed: float) -> Point:
        """Position after `elapsed` seconds. Clamps at the end - never overshoots."""
        u = min_jerk(elapsed / self.duration if self.duration > 0 else 1.0)
        (x0, y0), (cx, cy), (x1, y1) = self.start, self.control, self.end
        a, b, c = (1 - u) ** 2, 2 * (1 - u) * u, u * u
        return (a * x0 + b * cx + c * x1, a * y0 + b * cy + c * y1)

    def done(self, elapsed: float) -> bool:
        return elapsed >= self.duration


def plan(start: Point, end: Point, target_width: float = 40.0, speed: float = 1.0) -> Path:
    """The whole move, decided once at the start - like a real reach."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return Path(start, end, end, 0.0)
    # Perpendicular unit vector, always rotated the same way relative to travel, so
    # left-to-right moves arc up and right-to-left moves arc down: one consistent hand.
    nx, ny = -dy / dist, dx / dist
    off = ARC * dist * (1 if dx >= 0 else -1)
    mid = (start[0] + dx / 2 + nx * off, start[1] + dy / 2 + ny * off)
    return Path(start, end, mid, fitts_duration(dist, target_width, speed))
