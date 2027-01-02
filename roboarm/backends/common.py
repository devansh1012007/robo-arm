"""Backend-neutral shared types and motion-gate helpers for simulator backends."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import operator


def _is_real_not_bool(value) -> bool:
    """True for real numeric scalars excluding Python ``bool`` and NumPy ``bool_``."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and type(value).__name__ != "bool_"
    )


def _coerce_body_id(body_id) -> int:
    """Validate and coerce an integral body id (excluding bool/float/str) to ``int``."""
    if isinstance(body_id, bool) or type(body_id).__name__ == "bool_":
        raise ValueError(f"unknown body_id {body_id!r}")
    if isinstance(body_id, numbers.Integral):
        return int(body_id)
    try:
        return operator.index(body_id)
    except TypeError:
        raise ValueError(f"unknown body_id {body_id!r}") from None


def _validate_step_count(count) -> int:
    """Validate a physics step count is a non-negative integer (excluding bool)."""
    if isinstance(count, bool) or type(count).__name__ == "bool_":
        raise ValueError(f"step count must be a non-negative integer, got {count!r}")
    if isinstance(count, numbers.Integral):
        value = int(count)
    else:
        try:
            value = operator.index(count)
        except TypeError:
            raise ValueError(f"step count must be a non-negative integer, got {count!r}") from None
    if value < 0:
        raise ValueError(f"step count must be a non-negative integer, got {count!r}")
    return value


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


__all__ = [
    "SimObject",
    "_coerce_body_id",
    "_is_real_not_bool",
    "_move_accepted",
    "_orientation_error_deg",
    "_validate_step_count",
]
