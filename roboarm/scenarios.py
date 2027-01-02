"""Deterministic native task scenes for repeatable manipulation evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .constants import CUBE_SIDE_CM, WORKSPACE_HEIGHT_CM, WORKSPACE_WIDTH_CM
from .verification import CATALOG_PLACEMENT_TOLERANCE_CM, PLACEMENT_SETTLE_STEPS, verify_placement


# Jitter-validity constants (spawn rules only; placement-success tolerances
# such as evaluate_placement's 5 cm are different quantities).
_TABLE_CENTRE_MARGIN_CM = 7.0
_PAIR_CLEARANCE_CM = 0.5
_GOAL_CLEARANCE_CM = 1.0
_GOAL_XY_CM = (54.0, 8.0)
_MAX_ATTEMPTS_PER_SCALE = 32


@dataclass(frozen=True)
class Scenario:
    """A named tabletop scene expressed in TableSim's object-list format."""

    name: str
    objects: tuple[tuple[str, str, float, float, float], ...]
    target_id: str
    goal_xy_cm: tuple[float, float]


_BASE = {
    "two_object_sort": (
        ("blue-cube", "blue", 28, 18, 5), ("red-cube", "red", 46, 43, 7),
    ),
    "four_object_clutter": (
        ("blue-cube", "blue", 20, 17, 5), ("red-cube", "red", 43, 18, 6),
        ("green-cube", "green", 25, 43, 8), ("yellow-cube", "yellow", 47, 44, 4),
    ),
    "tall_and_short": (
        ("green-cube", "green", 19, 40, 10), ("yellow-cube", "yellow", 45, 20, 3),
        ("blue-cube", "blue", 42, 44, 6),
    ),
    # Near-touching bodies make the rear object partly hidden from the top-down camera.
    "occluded_pair": (
        ("blue-cube", "blue", 29, 30, 6), ("yellow-cube", "yellow", 34, 30, 6),
        ("red-cube", "red", 48, 46, 5),
    ),
    # Targets near opposing table edges exercise reach and camera coverage.
    "edge_to_edge": (
        ("yellow-cube", "yellow", 9, 10, 4), ("blue-cube", "blue", 51, 14, 7),
        ("red-cube", "red", 12, 49, 6), ("green-cube", "green", 49, 48, 9),
    ),
    # A compact arrangement creates close neighbors without physical overlap.
    "dense_cluster": (
        ("red-cube", "red", 27, 24, 5), ("green-cube", "green", 34, 24, 8),
        ("blue-cube", "blue", 27, 32, 3), ("yellow-cube", "yellow", 35, 33, 10),
    ),
    "height_variety": (
        ("blue-cube", "blue", 21, 38, 3), ("yellow-cube", "yellow", 40, 18, 10),
        ("red-cube", "red", 48, 42, 4), ("green-cube", "green", 18, 15, 8),
    ),
}


def _aabb_sep_cm(ax: float, ay: float, bx: float, by: float) -> float:
    """Edge-to-edge gap of two axis-aligned 5x5 cm footprints (negative = penetration)."""
    dx = abs(ax - bx)
    dy = abs(ay - by)
    gx = max(dx - CUBE_SIDE_CM, 0.0)
    gy = max(dy - CUBE_SIDE_CM, 0.0)
    if gx > 0 or gy > 0:
        return math.hypot(gx, gy)
    return -min(CUBE_SIDE_CM - dx, CUBE_SIDE_CM - dy)


def _base_scenario(name: str) -> Scenario:
    objs = tuple(
        (obj_id, color, round(x, 3), round(y, 3), height)
        for obj_id, color, x, y, height in _BASE[name]
    )
    return Scenario(name, objs, objs[0][0], _GOAL_XY_CM)


def scenario_names() -> tuple[str, ...]:
    return tuple(_BASE)


def make_scenario(name: str = "two_object_sort", seed: int = 0, variation_cm: float = 0.0) -> Scenario:
    """Create a reproducible scene, optionally applying bounded position jitter.

    Centres are clamped to a 7 cm centre margin from every table edge (so a
    cube edge is at least 4.5 cm from the table edge). Whole scenes are
    resampled until no footprint pair penetrates beyond
    ``min(0.5 cm, authored separation)`` and every footprint keeps at least
    1.0 cm edge-to-edge separation from the goal footprint; a deterministic
    shrink ladder ends at the base layout, which always satisfies these
    rules. ``variation_cm=0`` returns the base layout exactly. Object
    identity, color, dimensions, and goal are stable across calls with the
    same arguments.
    """
    if name not in _BASE:
        raise ValueError(f"unknown scenario {name!r}; choose from {', '.join(_BASE)}")
    if not math.isfinite(variation_cm) or variation_cm < 0 or variation_cm > 6:
        raise ValueError("variation_cm must be between 0 and 6")
    base = _base_scenario(name)
    if variation_cm == 0:
        return base
    required_sep = tuple(
        (
            i,
            j,
            min(
                _PAIR_CLEARANCE_CM,
                _aabb_sep_cm(
                    _BASE[name][i][2], _BASE[name][i][3],
                    _BASE[name][j][2], _BASE[name][j][3],
                ),
            ),
        )
        for i in range(len(base.objects))
        for j in range(i + 1, len(base.objects))
    )
    lo_x = _TABLE_CENTRE_MARGIN_CM
    hi_x = WORKSPACE_WIDTH_CM - _TABLE_CENTRE_MARGIN_CM
    lo_y = _TABLE_CENTRE_MARGIN_CM
    hi_y = WORKSPACE_HEIGHT_CM - _TABLE_CENTRE_MARGIN_CM
    rng = random.Random((seed, name).__repr__())
    for eff_variation in [variation_cm * 0.5**k for k in range(6)] + [0.0]:
        for _attempt in range(_MAX_ATTEMPTS_PER_SCALE):
            objs = []
            for obj_id, color, x, y, height in _BASE[name]:
                nx = round(min(max(x + rng.uniform(-eff_variation, eff_variation), lo_x), hi_x), 3)
                ny = round(min(max(y + rng.uniform(-eff_variation, eff_variation), lo_y), hi_y), 3)
                objs.append((obj_id, color, nx, ny, height))
            if all(
                _aabb_sep_cm(objs[i][2], objs[i][3], objs[j][2], objs[j][3]) >= required
                for i, j, required in required_sep
            ) and all(
                _aabb_sep_cm(obj[2], obj[3], _GOAL_XY_CM[0], _GOAL_XY_CM[1])
                >= _GOAL_CLEARANCE_CM
                for obj in objs
            ):
                return Scenario(name, tuple(objs), objs[0][0], _GOAL_XY_CM)
    # Unreachable at the default attempt budget (the 0.0 scale accepts the
    # base layout); reached only if _MAX_ATTEMPTS_PER_SCALE is patched to 0.
    return base


@dataclass(frozen=True)
class PlacementEvaluation:
    object_id: str
    target_xy_cm: tuple[float, float]
    actual_xy_cm: tuple[float, float]
    distance_cm: float
    success: bool
    released: bool = False
    on_table: bool = False
    stationary: bool = False
    level: str = "catalog"
    # Resolved XY tolerance actually applied (see PlacementVerification).
    tolerance_cm: float = CATALOG_PLACEMENT_TOLERANCE_CM


def evaluate_placement(sim, object_id: str, target_xy_cm: tuple[float, float],
                       tolerance_cm: float = CATALOG_PLACEMENT_TOLERANCE_CM,
                       *, settle_steps: int = PLACEMENT_SETTLE_STEPS) -> PlacementEvaluation:
    """Score final placement via the ``catalog`` level of the shared oracle.

    Thin delegate to ``verification.verify_placement``: success requires
    released, on-table (AABB bottom gap), and stationary after settle, with
    XY distance within ``tolerance_cm`` (5 cm by default; the resolved value
    is recorded on the result alongside the ``catalog`` level, #143).
    Catalog success is not harness-strict success — the levels differ only
    in XY tolerance, and episode success rates across the two harnesses are
    not comparable (see
    the ``verification.py`` module docstring).
    """
    if isinstance(tolerance_cm, bool) or not isinstance(tolerance_cm, (int, float)) or not math.isfinite(tolerance_cm) or tolerance_cm < 0:
        raise ValueError(f"tolerance_cm must be a finite non-negative number, got {tolerance_cm!r}")
    verified = verify_placement(sim, object_id, target_xy_cm, level="catalog",
                                tolerance_cm=tolerance_cm, settle_steps=settle_steps)
    return PlacementEvaluation(object_id, target_xy_cm, verified.actual_xy_cm, verified.distance_cm,
                               verified.success, verified.released, verified.on_table,
                               verified.stationary, verified.level, verified.tolerance_cm)
