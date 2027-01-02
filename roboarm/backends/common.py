"""Backend-neutral shared types and motion-gate helpers for simulator backends."""
from __future__ import annotations

from dataclasses import dataclass
import math


def _orientation_error_deg(actual, commanded) -> float:
    """Angle in degrees ([0, 180]) between two xyzw quaternions.

    Both inputs are normalized first (#132): a purely scaled quaternion has
    the same direction, so forgiving scale recovers the true angle (a 0.5x
    60-degree quaternion previously read 128.7 degrees, a 2x one a silent
    0.0) while a direction-changing composition bug still surfaces as a
    real orientation error. Normalization divides by the max-abs component
    before taking the norm (#190): at ~1e200 scale the squares overflow to
    inf and at ~1e-200 they underflow to 0.0, so a sum-of-squares norm
    wrongly reported 180.0 for a well-defined direction; after max-abs
    scaling every component is in [-1, 1] and math.hypot cannot overflow.
    Degenerate input -- wrong length, zero norm, or a nan/inf component --
    has no direction at all and returns the maximum 180.0, which fails
    closed through the caller's 10-degree gate.
    """
    actual, commanded = tuple(actual), tuple(commanded)
    if len(actual) != 4 or len(commanded) != 4:
        return 180.0

    def normalized(quat):
        if not all(math.isfinite(v) for v in quat):
            return None
        scale = max(abs(v) for v in quat)
        if scale == 0:
            return None
        scaled = tuple(v / scale for v in quat)
        norm = math.hypot(*scaled)
        return tuple(v / norm for v in scaled)

    unit_actual = normalized(actual)
    unit_commanded = normalized(commanded)
    if unit_actual is None or unit_commanded is None:
        return 180.0
    dot = abs(sum(a * b for a, b in zip(unit_actual, unit_commanded)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def _move_accepted(position_error_m, orientation_error_deg,
                   position_tolerance_m, orientation_tolerance_deg) -> bool:
    """Both-gate acceptance for a stepped move."""
    return (position_error_m <= position_tolerance_m
            and orientation_error_deg <= orientation_tolerance_deg)


@dataclass
class SimObject:
    object_id: str
    color: str
    body_id: int
    spawn_x_cm: float   # workspace cm at spawn; NEVER updated as the body moves --
    spawn_y_cm: float   # live pose comes from simulator state / perception estimates
    height_cm: float    # static body dimension


__all__ = ["SimObject", "_move_accepted", "_orientation_error_deg"]
