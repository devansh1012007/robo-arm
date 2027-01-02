"""Small observation/action bridges for comparing RoboArm with common suites.

These bridges intentionally do not import or reimplement benchmark packages.
The upstream suites use different simulators, coordinate frames, and robot
controllers; a caller must provide a calibrated mapping before actions can be
executed in RoboArm.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from roboarm.types import Action, Observation


def _contains_bool(values: Any) -> bool:
    if isinstance(values, (bool, np.bool_)):
        return True
    if isinstance(values, np.ndarray):
        if np.issubdtype(values.dtype, np.bool_):
            return True
        if values.dtype == object:
            return any(_contains_bool(item) for item in values.reshape(-1))
        return False
    if isinstance(values, (list, tuple)):
        return any(_contains_bool(item) for item in values)
    return False


def _as_non_bool_float_array(values: Any, label: str) -> np.ndarray:
    """Convert `values` to a 1-D float array while rejecting boolean entries."""
    if _contains_bool(values):
        raise ValueError(f"{label} must not contain boolean values")
    try:
        return np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric coordinates") from exc


def _finite_triple(values: Any, label: str) -> np.ndarray:
    """Return `values` as a shape-(3,) float array or raise ValueError."""
    arr = _as_non_bool_float_array(values, label)
    if arr.size != 3 or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be three finite coordinates")
    return arr


@dataclass(frozen=True)
class WorkspaceTransform:
    """Affine source-metre to RoboArm workspace-centimetre mapping."""

    origin_m: tuple[float, float, float]
    scale: tuple[float, float, float] = (100.0, 100.0, 100.0)

    def __post_init__(self) -> None:
        _finite_triple(self.origin_m, "workspace transform origin")
        scale = _finite_triple(self.scale, "workspace transform scale")
        if np.any(scale == 0):
            raise ValueError("workspace transform scale must be nonzero in every axis")

    def point(self, xyz_m: Any) -> tuple[float, float, float]:
        xyz = _as_non_bool_float_array(xyz_m, "source-frame coordinates")
        if xyz.size < 3 or not np.isfinite(xyz[:3]).all():
            raise ValueError("expected three finite source-frame coordinates")
        out = (xyz[:3] - np.asarray(self.origin_m)) * np.asarray(self.scale)
        if np.any(out < (0, 0, 0)) or np.any(out > (60, 60, 30)):
            raise ValueError("mapped point falls outside the RoboArm workspace")
        return tuple(float(v) for v in out)


def _rgb(obs: Observation) -> np.ndarray:
    return np.asarray(obs.frame.rgb, dtype=np.uint8).copy()


def libero_observation(obs: Observation) -> dict[str, Any]:
    """Expose the RoboArm camera under LIBERO/robosuite-like sensor keys.

    This is an image and task-summary shim, not a full robosuite observation:
    joint state, end-effector pose, and LIBERO object state are not synthesized.
    """
    return {
        "agentview_image": _rgb(obs),
        "roboarm_depth_m": np.asarray(obs.frame.depth_m, dtype=np.float32).copy(),
        "roboarm_segmentation": np.asarray(obs.frame.segmentation_ids, dtype=np.int32).copy(),
        "roboarm_objects": [vars(item) for item in obs.objects],
    }


def calvin_observation(obs: Observation) -> dict[str, Any]:
    """Expose RoboArm camera channels using CALVIN's static-camera naming."""
    return {
        "rgb_obs": {"rgb_static": _rgb(obs)},
        "depth_obs": {"depth_static": np.asarray(obs.frame.depth_m, dtype=np.float32).copy()},
        "segmentation_static": np.asarray(obs.frame.segmentation_ids, dtype=np.int32).copy(),
        "roboarm_objects": [vars(item) for item in obs.objects],
    }


def maniskill_observation(obs: Observation) -> dict[str, Any]:
    """Expose camera channels in a small ManiSkill sensor_data-shaped wrapper."""
    return {
        "sensor_data": {"base_camera": {
            "rgb": _rgb(obs),
            "depth": np.asarray(obs.frame.depth_m, dtype=np.float32).copy(),
            "segmentation": np.asarray(obs.frame.segmentation_ids, dtype=np.int32).copy(),
        }},
        "extra": {"roboarm_objects": [vars(item) for item in obs.objects]},
    }


def absolute_xyz_action(values: Any, transform: WorkspaceTransform) -> Action:
    """Map a CALVIN-style absolute xyz(+orientation) vector.

    The first three values are interpreted in the benchmark's source metres.
    Orientation is ignored because RoboArm's bounded action contract has no
    orientation. Handle the benchmark's gripper channel separately.
    """
    a = _as_non_bool_float_array(values, "absolute action")
    if a.size < 3:
        raise ValueError("expected at least xyz values")
    x, y, z = transform.point(a[:3])
    return Action(kind="move", x_cm=x, y_cm=y, z_cm=z)


def delta_xyz_action(values: Any, current_cm: tuple[float, float, float]) -> Action:
    """Map a relative xyz controller output (metres) from LIBERO-like APIs."""
    a = _as_non_bool_float_array(values, "delta action")
    if a.size < 3 or not np.isfinite(a[:3]).all():
        raise ValueError("expected three finite delta coordinates")
    current = _finite_triple(current_cm, "current point")
    point = current + 100.0 * a[:3]
    if np.any(point < (0, 0, 0)) or np.any(point > (60, 60, 30)):
        raise ValueError("delta action falls outside the RoboArm workspace")
    return Action(kind="move", x_cm=float(point[0]), y_cm=float(point[1]), z_cm=float(point[2]))


def gripper_action(value: float) -> Action:
    """Convert a scalar gripper command to RoboArm's discrete gripper action."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
        raise ValueError("gripper command must be a finite non-boolean number")
    return Action(kind="gripper", state="open" if value > 0 else "closed")


def observation_summary(obs: Observation) -> Mapping[str, Any]:
    """Benchmark-neutral metrics suitable for a compact rollout record."""
    return {
        "frame_id": obs.frame.frame_id,
        "rgb_shape": tuple(np.asarray(obs.frame.rgb).shape),
        "depth_shape": tuple(np.asarray(obs.frame.depth_m).shape),
        "segmentation_shape": tuple(np.asarray(obs.frame.segmentation_ids).shape),
        "objects": len(obs.objects),
    }
