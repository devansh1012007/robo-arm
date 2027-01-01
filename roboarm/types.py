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
        # Fail closed on a malformed map, mirroring ``perception``'s rejection
        # of unknown schemes: each id names exactly one calibrated scene
        # colour, so ``ObjectEstimate.color`` stays a ``Color`` under every
        # scheme.  The default (empty) map always passes.
        seen: set[int] = set()
        for instance_id, name in self.instance_colors:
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


@dataclass(frozen=True)
class ObjectEstimate:
    """One segmented scene object in a single frame.

    ``color`` is always a calibrated scene colour: classified from the
    rendered RGB under ``pybullet_body_link``, or read from
    ``CameraInfo.instance_colors`` under ``coded_handle``.

    Semantics (audit #19): ``x_cm``/``y_cm``/``height_cm`` are the median
    unprojected point of the object's valid-depth pixels in the source
    frame, expressed in workspace cm / above-table cm.  ``height_cm`` is
    therefore the median visible-surface height: it equals the object's
    top height when the top face dominates (top-down primary and
    close-approach wrist views), but can sit below the top for oblique
    side views.  ``width_cm`` is the visible pixel-bbox width at median
    depth, not a measured footprint.  ``visible_px`` is the valid-depth
    pixel count in ``source_frame`` ("primary" or "wrist"), ``bbox_px``
    is the inclusive ``(min_col, min_row, max_col, max_row)`` of those
    pixels in the source frame, and ``depth_valid_fraction`` is the
    fraction of the object's segmented pixels with usable depth.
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
