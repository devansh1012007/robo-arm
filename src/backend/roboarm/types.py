from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Any

from .constants import COLORS

Color = Literal["red", "blue", "green", "yellow"]


@dataclass(frozen=True)
class CameraInfo:
    width: int
    height: int
    near_m: float
    far_m: float
    view_matrix: tuple[float, ...]
    projection_matrix: tuple[float, ...]
    eye_m: tuple[float, float, float]
    target_m: tuple[float, float, float]
    fov_deg: float
    table_z_m: float
    workspace_origin_m: tuple[float, float]
    # Additive backend fields; defaults keep the PyBullet TinyRenderer behaviour
    # and the 11-argument positional constructor.  ``instance_colors`` maps
    # instance id -> scene colour name for schemes whose renderer does not
    # paint objects in the calibrated colours (coded-handle masks); it is a
    # tuple of pairs so the frozen dataclass stays hashable.
    segmentation_scheme: str = "pybullet_body_link"
    instance_colors: tuple[tuple[int, str], ...] = ()

    def __post_init__(self) -> None:
        for field_name, value in (("width", self.width), ("height", self.height)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"CameraInfo.{field_name} must be a positive int, got {value!r}")
        # Fail closed on a malformed map, mirroring ``perception``'s rejection
        # of unknown schemes: each entry is an (instance id, colour) tuple
        # pair with an int id (bool excluded) that names exactly one
        # calibrated scene colour, so ``ObjectEstimate.color`` stays a
        # ``Color`` under every scheme.  Malformed shapes raise a ValueError
        # naming the entry (not the unpacking TypeError) and non-tuple
        # entries are rejected up front because the frozen dataclass is
        # hashable only while the map holds tuples.  The default (empty)
        # map always passes.
        seen: set[int] = set()
        for index, entry in enumerate(self.instance_colors):
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError(
                    f"instance_colors[{index}] must be an (instance id, colour) pair, got {entry!r}")
            instance_id, name = entry
            if isinstance(instance_id, bool) or not isinstance(instance_id, int):
                raise ValueError(
                    f"instance_colors[{index}] instance id must be an int, got {instance_id!r}")
            if instance_id in seen:
                raise ValueError(f"instance_colors maps instance {instance_id!r} more than once")
            if name not in COLORS:
                raise ValueError(f"instance_colors[{instance_id!r}] = {name!r} is not a scene colour "
                                 f"(expected one of {sorted(COLORS)})")
            seen.add(instance_id)


@dataclass(frozen=True)
class CameraFrame:
    frame_id: int
    captured_at: float
    rgb: Any
    depth_m: Any
    segmentation_ids: Any
    camera: CameraInfo
    auxiliary_frames: tuple[CameraFrame, ...] = ()


def grasp_z_for_height(height_cm: float) -> float:
    """Descend-to height for grasping an object of the given top height.

    ``height_cm`` is the estimated object top (see :class:`ObjectEstimate`);
    fingertip tips sit about 3.1 cm below the commanded z, so this keeps
    tips in ``[height_cm / 2, height_cm)`` — below the top and above the
    table.  Single source of truth for intent and the scripted baseline;
    the wider tip/table contract remains #20's (sim guard).
    """
    return max(height_cm, height_cm / 2 + 3.1)


@dataclass(frozen=True)
class ObjectEstimate:
    """One segmented scene object in a single frame.

    ``color`` is always a calibrated scene colour: classified from the
    rendered RGB under ``pybullet_body_link``, or read from
    ``CameraInfo.instance_colors`` under ``coded_handle``.

    Semantics (audit #19): ``x_cm``/``y_cm`` are the median unprojected
    point of the object's valid-depth pixels in the source frame, in
    workspace cm.  ``height_cm`` is the visible top height: the highest
    valid point above the table (point-cloud top from segmentation+depth,
    never a ground-truth body AABB).  It equals the object's current top
    whenever any top pixel is visible; otherwise it is a lower bound
    (side-only views).  Max-z cannot exceed the true top while
    segmentation/depth are renderer-exact (#29 oracle sensing); if noisy
    depth is ever modelled, revisit max-z in favour of a percentile.
    ``median_surface_height_cm`` (appended last, default ``None``) is the
    median visible-surface height, retained as a diagnostic: a large
    ``height_cm - median_surface_height_cm`` gap indicates an oblique or
    side view.  ``None`` iff there are no valid points.  ``width_cm`` is
    the largest visible horizontal extent (max world x/y span of valid
    points, 0.0 with fewer than 2 valid points); for slivers it is a
    lower bound and for yawed/tipped bodies it overestimates (AABB
    diagonal).  ``visible_px`` is the valid-depth pixel count in
    ``source_frame`` ("primary" or "wrist"), ``bbox_px`` is the inclusive
    ``(min_col, min_row, max_col, max_row)`` of those pixels in the source
    frame (``None`` iff no valid points), and
    ``depth_valid_fraction`` is the fraction of the object's segmented
    pixels with usable depth.  Emission requires >= 5 segmented pixels;
    ``depth_valid`` is ``visible_px >= 5 and depth_valid_fraction >= 0.5``
    (objects with 0-4 valid pixels are emitted flagged, with 0.0
    placeholder coordinates when there are no valid points).
    """

    object_id: str
    color: Color
    x_cm: float
    y_cm: float
    height_cm: float
    width_cm: float
    confidence: float
    depth_valid: bool
    segmentation_id: int
    # Diagnostics added for close-approach wrist fusion (#18/#19).  Defaults
    # keep existing 9-field constructors (tests, benchmark fakes) valid.
    visible_px: int = 0
    source_frame: Literal["primary", "wrist"] = "primary"
    bbox_px: tuple[int, int, int, int] | None = None
    depth_valid_fraction: float = 1.0
    median_surface_height_cm: float | None = None


@dataclass(frozen=True)
class Observation:
    frame: CameraFrame
    objects: tuple[ObjectEstimate, ...]


@dataclass(frozen=True)
class Action:
    kind: Literal["move", "gripper", "done"]
    x_cm: float | None = None
    y_cm: float | None = None
    z_cm: float | None = None
    state: Literal["open", "closed"] | None = None
    object_id: str | None = None
    goal_xy_cm: tuple[float, float] | None = None


@dataclass(frozen=True)
class ActionResult:
    accepted: bool
    detail: str
