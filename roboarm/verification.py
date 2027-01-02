"""Shared placement oracle with strict/catalog levels.

Two levels share every measurement below and differ only in XY tolerance:
``strict`` (3 cm, harness done-claim acceptance — ``harness.py``) and
``catalog`` (5 cm, scripted-baseline scoring — ``scenarios.evaluate_placement``).
Strict success implies catalog success at the same settled state; episode
success *rates* across the two harnesses are still not comparable (different
callers, surrounding predicates, and agents). ``on_table`` is the AABB bottom
gap to the table surface; measurement happens after ``settle_steps`` physics
steps, which advances the whole sim (the arm holds its last motor targets),
so a rejected done-claim replans from the settled state the next observation
shows. The ``released`` definition (no held object and no grasp constraint)
is sound only under the sim's single-grasp-constraint invariant in ``sim.py``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import numbers

import numpy as np

from .constants import WORKSPACE_HEIGHT_CM, WORKSPACE_ORIGIN_M, WORKSPACE_WIDTH_CM


# Default XY window of the strict (harness done-claim) level; created by
# G3/#70 and adopted here as the strict level default — do not redefine.
STRICT_PLACEMENT_TOLERANCE_CM = 3.0
CATALOG_PLACEMENT_TOLERANCE_CM = 5.0
PLACEMENT_SETTLE_STEPS = 120  # 0.5 s at sim's 1/240 timestep, mirrors gripper-open step count

_LEVEL_TOLERANCES_CM = {"strict": STRICT_PLACEMENT_TOLERANCE_CM, "catalog": CATALOG_PLACEMENT_TOLERANCE_CM}


@dataclass(frozen=True)
class PlacementVerification:
    success: bool
    released: bool
    at_target: bool
    on_table: bool
    stationary: bool
    distance_cm: float
    detail: str
    actual_xy_cm: tuple[float, float] = (0.0, 0.0)  # measured centre, workspace cm
    level: str = "strict"                            # level as requested ("strict" | "catalog")
    # Resolved XY tolerance actually applied. ``level`` alone does not imply
    # it when a caller passes an explicit ``tolerance_cm`` override (#143).
    tolerance_cm: float = STRICT_PLACEMENT_TOLERANCE_CM


def _require_non_negative_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def grasp_constraint_active(sim) -> bool:
    """Return whether ``sim`` currently holds an active grasp constraint."""
    if hasattr(sim, "grasp_constraint_active"):
        return bool(sim.grasp_constraint_active)
    return getattr(sim, "_grasp_constraint", None) is not None


def verify_placement(sim, object_id: str, target_xy_cm: tuple[float, float], *, level: str = "strict",
                     tolerance_cm: float | None = None, height_tolerance_cm: float = 1.5,
                     max_linear_speed_m_s: float = 0.03,
                     max_angular_speed_rad_s: float = 0.5,
                     settle_steps: int = PLACEMENT_SETTLE_STEPS) -> PlacementVerification:
    """Verify release and placement from Bullet state, without model-provided claims.

    The target uses the simulator's workspace coordinates. Success requires the
    named object to be released, horizontally near the target, supported at the
    table surface, and moving slowly. ``level`` selects the XY tolerance when
    ``tolerance_cm`` is not given explicitly (strict: ``STRICT_PLACEMENT_TOLERANCE_CM``;
    catalog: ``CATALOG_PLACEMENT_TOLERANCE_CM``). The result records the level
    as requested in ``level`` and the tolerance actually applied (level
    default or explicit override) in ``tolerance_cm``, so log readers need
    not infer the effective window from ``level`` alone (#143).
    ``height_tolerance_cm`` is the tolerance on the AABB bottom gap to the
    table surface. Measurement happens
    after ``settle_steps`` physics steps, which advances the sim; ``settle_steps=0``
    restores pure-snapshot behaviour. A stub sim exposing neither ``_step`` nor
    ``stepSimulation`` skips the settle entirely (the same degradation as the
    ``getAABB`` fallback below) instead of crashing.
    """
    if level not in _LEVEL_TOLERANCES_CM:
        raise ValueError(f"unknown placement level: {level!r}")
    is_valid_container = (
        not isinstance(target_xy_cm, (str, bytes))
        and (
            (isinstance(target_xy_cm, np.ndarray) and target_xy_cm.ndim == 1)
            or (isinstance(target_xy_cm, Sequence) and not isinstance(target_xy_cm, np.ndarray))
        )
        and len(target_xy_cm) == 2
    )
    if not is_valid_container or any(
        isinstance(coord, (bool, np.bool_))
        or not isinstance(coord, numbers.Real)
        or not math.isfinite(float(coord))
        for coord in target_xy_cm
    ):
        raise ValueError(f"target_xy_cm must be a pair of finite numbers, got {target_xy_cm!r}")
    resolved_tolerance_cm = _LEVEL_TOLERANCES_CM[level] if tolerance_cm is None else tolerance_cm
    resolved_tolerance_cm = _require_non_negative_finite("tolerance_cm", resolved_tolerance_cm)
    height_tolerance_cm = _require_non_negative_finite("height_tolerance_cm", height_tolerance_cm)
    max_linear_speed_m_s = _require_non_negative_finite("max_linear_speed_m_s", max_linear_speed_m_s)
    max_angular_speed_rad_s = _require_non_negative_finite("max_angular_speed_rad_s", max_angular_speed_rad_s)
    if isinstance(settle_steps, bool) or not isinstance(settle_steps, int) or settle_steps < 0:
        raise ValueError(f"settle_steps must be a non-negative integer, got {settle_steps!r}")
    obj = next((item for item in sim.objects if item.object_id == object_id), None)
    if obj is None:
        raise ValueError(f"unknown object_id: {object_id!r}")
    p = getattr(sim, "p", None)
    step = getattr(sim, "_step", None)
    if step is not None:
        # Step through the simulator's clock so the settle is counted in
        # read_state().step_count / sim_time_s; only the arm reset may bypass it.
        step(settle_steps)
    elif settle_steps > 0:  # stub sims without _step: step the backend directly, if it can step
        step_simulation = getattr(p, "stepSimulation", None)
        if step_simulation is not None:
            for _ in range(settle_steps):
                step_simulation(physicsClientId=sim.client)
        # else: no stepping surface at all -- skip the settle (snapshot), so a
        # stub sim that worked before the settle existed does not crash (#141).
    get_pose = getattr(sim, "get_body_pose", None)
    if callable(get_pose):
        pos, _ = get_pose(obj.body_id)
    else:
        pos, _ = p.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
    get_velocity = getattr(sim, "get_body_velocity", None)
    if callable(get_velocity):
        linear, angular = get_velocity(obj.body_id)
    else:
        linear, angular = p.getBaseVelocity(obj.body_id, physicsClientId=sim.client)
    origin_m = getattr(sim, "workspace_origin_m", WORKSPACE_ORIGIN_M)
    width_cm = getattr(sim, "width_cm", WORKSPACE_WIDTH_CM)
    height_cm = getattr(sim, "height_cm", WORKSPACE_HEIGHT_CM)
    actual_xy_cm = ((pos[0] - origin_m[0]) * 100, (pos[1] - origin_m[1]) * 100)
    pose_vel_finite = (
        all(math.isfinite(v) for v in pos)
        and all(math.isfinite(v) for v in linear)
        and all(math.isfinite(v) for v in angular)
        and all(math.isfinite(v) for v in actual_xy_cm)
    )
    distance_cm = math.hypot(
        actual_xy_cm[0] - float(target_xy_cm[0]),
        actual_xy_cm[1] - float(target_xy_cm[1]),
    )
    constraint_active = grasp_constraint_active(sim)
    released = sim.held is None and not constraint_active
    at_target = distance_cm <= resolved_tolerance_cm
    get_aabb = getattr(sim, "get_body_aabb", None)
    p_get_aabb = getattr(p, "getAABB", None) if p is not None else None
    if callable(get_aabb):
        aabb_min, _aabb_max = get_aabb(obj.body_id)
        pose_vel_finite = pose_vel_finite and all(math.isfinite(v) for v in aabb_min)
        on_table = abs((aabb_min[2] - sim.table_z) * 100) <= height_tolerance_cm
    elif callable(p_get_aabb):
        try:
            aabb_min, _aabb_max = p_get_aabb(obj.body_id, -1, physicsClientId=sim.client)
            pose_vel_finite = pose_vel_finite and all(math.isfinite(v) for v in aabb_min)
            on_table = abs((aabb_min[2] - sim.table_z) * 100) <= height_tolerance_cm
        except AttributeError:
            # Legacy stub physics exposing a raising getAABB stub: fall back to upright centre-z.
            on_table = abs(pos[2] - (sim.table_z + obj.height_cm / 200)) * 100 <= height_tolerance_cm
    else:
        # Stub sims without get_body_aabb/getAABB: fall back to upright centre-z.
        on_table = abs(pos[2] - (sim.table_z + obj.height_cm / 200)) * 100 <= height_tolerance_cm
    in_workspace_xy = 0.0 <= actual_xy_cm[0] <= width_cm and 0.0 <= actual_xy_cm[1] <= height_cm
    on_table = on_table and in_workspace_xy
    stationary = (math.sqrt(sum(v * v for v in linear)) <= max_linear_speed_m_s and
                  math.sqrt(sum(v * v for v in angular)) <= max_angular_speed_rad_s)
    success = released and at_target and on_table and stationary and pose_vel_finite
    failed = [name for name, passed in (("released", released), ("at target", at_target),
              ("on table", on_table), ("stationary", stationary)) if not passed]
    if not pose_vel_finite:
        failed.insert(0, "non-finite pose/velocity")
    detail = "placement verified" if success else "placement failed: " + ", ".join(failed)
    return PlacementVerification(success, released, at_target, on_table, stationary, distance_cm, detail,
                                 actual_xy_cm, level, resolved_tolerance_cm)
