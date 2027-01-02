"""Object estimates derived from camera segmentation and metric depth.

Perception is stateless per capture: the primary frame and every
auxiliary (wrist) frame are estimated independently, then fused per
body id.  At close approach the arm covers the primary view (target
pixels collapse to a sliver or vanish) while the wrist view shows
thousands of target pixels, so a degraded primary must not win over a
healthy wrist estimate (#18).  Conversely, at healthy poses the
top-down primary is the reliable estimate: wrist views there are
oblique side views whose visible surface is biased, even when they
contain more pixels (measured 2027-01-01: initial-view wrist red
median surface 2.74 cm, visible top 5.01 cm, vs true top 8 cm; the
top is out of the wrist frame).  Fusion rule, per body id:

* only one frame sees the object -> that estimate;
* primary is healthy (>= 100 valid px, bbox aspect >= 0.5, depth
  valid) -> primary, regardless of wrist pixel count;
* otherwise -> the frame with more valid-depth pixels, primary on tie.

Estimate semantics (#19): x/y are medians of the visible surface
points, ``height_cm`` is the visible top (max world z of valid points
above the table; a lower bound when only a side face is visible, with
the median surface height kept as ``median_surface_height_cm`` so the
gap is observable), and ``width_cm`` is the largest visible horizontal
extent (max world x/y span; measured within 0.08 cm of the true 5 cm
footprint where a full face is visible, vs +22%/+49% for the old
bbox-at-median-depth width).  Colour-matched objects with >= 5
segmented pixels are always emitted, even with 0-4 valid-depth pixels
(flagged via ``depth_valid``/``visible_px``; 0.0 placeholders when no
valid points), so a seen-but-unmeasurable object is distinguishable
from absent.  Confidence is ``min(1, visible_px / 100) *
depth_valid_fraction * min(1, bbox_aspect / 0.5)``: 100 px saturates
the count factor (catalog full primary views measure 169-344 px, so
~100 px is a half view; the old 30 px saturation reported confidence
1.0 for a 37 px sliver already biased ~2.6 cm), the depth factor
discounts segmented pixels without usable depth, and the aspect
factor penalises degenerate sliver bboxes (no penalty at aspect
>= 0.5).  ``depth_valid`` is computed, not assumed: at least 5 valid
pixels and a majority (>= 50%) of the object's segmented pixels must
have finite depth strictly between the near and far planes (depths
clamped at either plane are not usable measurements).

Segmentation schemes (``CameraInfo.segmentation_scheme``) decide how a
mask id is turned into a scene object.  ``"pybullet_body_link"`` (the
default) keeps the TinyRenderer behaviour: the id is the low 24 bits of
the PyBullet body id and an instance is kept only when the median RGB of
its pixels matches one of the saturated scene materials within
``COLOR_MATCH_MAX_SQDIST`` (table, robot links, and floor fail that
gate).  ``"coded_handle"`` is for renderers whose mask carries backend
instance handles instead (Coppelia coded-handle passes): identity is the
mask id, the colour name comes from ``CameraInfo.instance_colors``, the
RGB gate is not applied, and ids missing from the map (robot, table,
floor) are skipped.  ``"sam2"`` is like ``"pybullet_body_link"`` except
the masks are RGB proposals from SAM 2.1 (``roboarm.perception_sam2``)
instead of renderer instance ids.  Any other scheme raises
``ValueError``.  The estimate semantics above are the same under all
schemes; only the
gate that decides whether an instance is a scene object differs.
"""
import math
from typing import Literal

import numpy as np

from .constants import COLOR_MATCH_MAX_SQDIST, COLORS
from .types import ObjectEstimate, Observation

BACKGROUND_SEGMENTATION_ID = (1 << 24) - 1
_MIN_SEGMENTED_PX = 5
_MIN_VALID_PX = 5
_FULL_VIEW_PX = 100
_MIN_DEPTH_VALID_FRACTION = 0.5
_SQUARE_ASPECT = 0.5


def _bbox_aspect(estimate: ObjectEstimate) -> float:
    if estimate.bbox_px is None:
        return 1.0
    x0, y0, x1, y1 = estimate.bbox_px
    span_x, span_y = x1 - x0 + 1, y1 - y0 + 1
    return min(span_x, span_y) / max(span_x, span_y)


def _estimates_from_frame(frame, source_frame: Literal["primary", "wrist"]) -> dict[int, ObjectEstimate]:
    """Per-frame estimates keyed by segmentation id, read per the camera's scheme."""
    rgb = np.asarray(frame.rgb)
    depth = np.asarray(frame.depth_m)
    seg_raw = np.asarray(frame.segmentation_ids)
    if not np.issubdtype(seg_raw.dtype, np.integer):
        raise ValueError(
            f"segmentation_ids must have an integer dtype, got {seg_raw.dtype}"
        )
    seg = seg_raw.astype(np.int32, copy=False)
    if (
        seg.ndim != 2
        or depth.shape != seg.shape
        or rgb.ndim != 3
        or rgb.shape[:2] != seg.shape
        or rgb.shape[2] < 3
    ):
        raise ValueError(
            f"frame shape mismatch: rgb={rgb.shape}, depth={depth.shape}, seg={seg.shape}"
        )
    h, w = seg.shape
    info = frame.camera
    view = np.asarray(info.view_matrix).reshape((4, 4), order="F")
    projection = np.asarray(info.projection_matrix).reshape((4, 4), order="F")
    try:
        inverse = np.linalg.inv(projection @ view)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"singular camera projection-view matrix: {exc}") from exc
    near, far = info.near_m, info.far_m
    if (
        isinstance(near, bool)
        or isinstance(far, bool)
        or not (math.isfinite(near) and math.isfinite(far) and 0 < near < far)
    ):
        raise ValueError(
            f"camera depth range must be finite with 0 < near < far, got near={near!r}, far={far!r}"
        )
    safe_depth = np.where(np.isfinite(depth) & (depth > near) & (depth < far), depth, far)
    zbuf = (far - far * near / safe_depth) / (far - near)
    rows, cols = np.indices((h, w))
    clip = np.stack((2 * (cols + .5) / w - 1, 1 - 2 * (rows + .5) / h, 2 * zbuf - 1, np.ones_like(zbuf)), axis=-1)
    world = clip @ inverse.T
    w_comp = world[..., 3]
    valid_w = np.isfinite(w_comp) & (np.abs(w_comp) > 1e-12)
    safe_w = np.where(valid_w, w_comp, 1.0)[..., np.newaxis]
    world = np.where(valid_w[..., np.newaxis], world[..., :3] / safe_w, np.nan)
    world_finite = valid_w & np.all(np.isfinite(world), axis=-1)
    instances = seg & ((1 << 24) - 1)
    estimates: dict[int, ObjectEstimate] = {}
    scheme = info.segmentation_scheme
    if scheme in ("pybullet_body_link", "sam2"):
        # "sam2" masks come from an RGB segmentation model (see
        # roboarm.perception_sam2.apply_sam2): instance ids are proposal
        # indices, so identity comes from the same rendered-colour gate as
        # the PyBullet scheme, never from simulator state.
        color_rgb = {name: rgb_value for name, (_, rgb_value) in COLORS.items()}
    elif scheme == "coded_handle":
        # A coded-handle pass paints every object in its handle code rather
        # than its material colour, so the backend's map supplies the name.
        instance_colors = dict(info.instance_colors)
    else:
        raise ValueError(f"unknown segmentation_scheme: {scheme!r}")
    for body_id in np.unique(instances):
        # Background (-1) masks to 16777215, never < 0; skip it explicitly.
        # Any other id is kept only if it passes the scheme's gate below
        # (table/robot/plane are rejected: by the rendered-colour match
        # under "pybullet_body_link", by the instance map under
        # "coded_handle").
        if int(body_id) == BACKGROUND_SEGMENTATION_ID:
            continue
        mask = instances == body_id
        total_px = int(mask.sum())
        if total_px < _MIN_SEGMENTED_PX:
            continue
        if scheme == "coded_handle":
            # Ids absent from the map (robot, table, floor) are not scene objects.
            name = instance_colors.get(int(body_id))
            if name is None:
                continue
        else:
            # Classify the visual material from the rendered pixels, while keeping
            # the segmentation ID as the stable instance identity.
            color = tuple(np.median(rgb[mask], axis=0).astype(int).tolist())
            name = min(color_rgb, key=lambda known: sum((a-b) ** 2 for a, b in zip(color, color_rgb[known])))
            # Ignore table, robot links, and background by requiring a close match
            # to one of the deliberately saturated scene-object materials.
            if sum((a-b) ** 2 for a, b in zip(color, color_rgb[name])) > COLOR_MATCH_MAX_SQDIST:
                continue
        # Strictly inside (near, far): depths clamped at a plane are not
        # measurements of this object.  Emitted even when count is 0-4
        # (flagged below), so an object that passed the gate never vanishes.
        valid = mask & world_finite & np.isfinite(depth) & (depth > near) & (depth < far)
        count = int(valid.sum())
        depth_fraction = count / total_px if total_px else 0.0
        depth_valid = count >= _MIN_VALID_PX and depth_fraction >= _MIN_DEPTH_VALID_FRACTION
        if count == 0:
            estimates[int(body_id)] = ObjectEstimate(
                f"body-{body_id}", name, 0.0, 0.0, 0.0, 0.0,
                0.0, depth_valid, int(body_id),
                visible_px=0, source_frame=source_frame, bbox_px=None,
                depth_valid_fraction=float(depth_fraction),
                median_surface_height_cm=None,
            )
            continue
        ys, xs = np.nonzero(valid)
        points = world[valid]
        center = np.median(points, axis=0)
        x_cm = (center[0] - info.workspace_origin_m[0]) * 100
        y_cm = (center[1] - info.workspace_origin_m[1]) * 100
        median_surface_height_cm = max(0.0, (center[2] - info.table_z_m) * 100)
        height_cm = max(0.0, (points[:, 2].max() - info.table_z_m) * 100)
        if count < 2:
            width_cm = 0.0
        else:
            span_m = max(points[:, 0].max() - points[:, 0].min(),
                         points[:, 1].max() - points[:, 1].min())
            width_cm = float(span_m * 100)
        bbox_px = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        span_x, span_y = bbox_px[2] - bbox_px[0] + 1, bbox_px[3] - bbox_px[1] + 1
        aspect = min(span_x, span_y) / max(span_x, span_y)
        confidence = (
            min(1.0, count / _FULL_VIEW_PX)
            * depth_fraction
            * min(1.0, aspect / _SQUARE_ASPECT)
        )
        estimates[int(body_id)] = ObjectEstimate(
            f"body-{body_id}", name, float(x_cm), float(y_cm), float(height_cm), width_cm,
            float(confidence), depth_valid, int(body_id),
            visible_px=count, source_frame=source_frame, bbox_px=bbox_px,
            depth_valid_fraction=float(depth_fraction),
            median_surface_height_cm=float(median_surface_height_cm),
        )
    return estimates


def _primary_is_healthy(estimate: ObjectEstimate) -> bool:
    return (
        estimate.visible_px >= _FULL_VIEW_PX
        and estimate.depth_valid
        and _bbox_aspect(estimate) >= _SQUARE_ASPECT
    )


def perceive(frame) -> Observation:
    primary = _estimates_from_frame(frame, "primary")
    auxiliary: dict[int, list[ObjectEstimate]] = {}
    for aux_frame in getattr(frame, "auxiliary_frames", ()) or ():
        for body_id, estimate in _estimates_from_frame(aux_frame, "wrist").items():
            auxiliary.setdefault(body_id, []).append(estimate)
    def _fusion_rank(item: ObjectEstimate) -> tuple[bool, bool, int]:
        return (item.depth_valid, _primary_is_healthy(item), item.visible_px)

    fused = []
    for body_id in sorted(set(primary) | set(auxiliary)):
        primary_estimate = primary.get(body_id)
        aux_estimates = auxiliary.get(body_id, [])
        if primary_estimate is None:
            fused.append(max(aux_estimates, key=_fusion_rank))
        elif not aux_estimates or _primary_is_healthy(primary_estimate):
            fused.append(primary_estimate)
        else:
            best_auxiliary = max(aux_estimates, key=_fusion_rank)
            fused.append(
                best_auxiliary
                if _fusion_rank(best_auxiliary) > _fusion_rank(primary_estimate)
                else primary_estimate
            )
    return Observation(frame, tuple(fused))
