"""Object estimates derived from camera segmentation and metric depth.

Perception is stateless per capture: the primary frame and every
auxiliary (wrist) frame are estimated independently, then fused per
body id.  At close approach the arm covers the primary view (target
pixels collapse to a sliver or vanish) while the wrist view shows
thousands of target pixels, so a degraded primary must not win over a
healthy wrist estimate (#18).  Conversely, at healthy poses the
top-down primary median is the reliable estimate: wrist views there
are oblique side views whose median surface point is biased, even
when they contain more pixels (measured 2027-01-01: initial-view
wrist red height 2.74 cm vs true 8 cm).  Fusion rule, per body id:

* only one frame sees the object -> that estimate;
* primary is healthy (>= 100 valid px, bbox aspect >= 0.5, depth
  valid) -> primary, regardless of wrist pixel count;
* otherwise -> the frame with more valid-depth pixels, primary on tie.

Estimate semantics (#19): x/y/height are medians of the visible
surface points (height equals the top only when the top face
dominates) and width is the visible bbox width at median depth.
Confidence is ``min(1, visible_px / 100) * depth_valid_fraction *
min(1, bbox_aspect / 0.5)``: 100 px saturates the count factor
(catalog full primary views measure 169-344 px, so ~100 px is a
half view; the old 30 px saturation reported confidence 1.0 for a
37 px sliver already biased ~2.6 cm), the depth factor discounts
segmented pixels without usable depth, and the aspect factor
penalises degenerate sliver bboxes (no penalty at aspect >= 0.5).
``depth_valid`` is computed, not assumed: a majority (>= 50%) of the
object's segmented pixels must have finite depth strictly between
the near and far planes (depths clamped at either plane are not
usable measurements).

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
floor) are skipped.  Any other scheme raises ``ValueError``.
"""
from typing import Literal

import numpy as np

from .constants import COLOR_MATCH_MAX_SQDIST, COLORS
from .types import ObjectEstimate, Observation

BACKGROUND_SEGMENTATION_ID = (1 << 24) - 1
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
    seg = np.asarray(frame.segmentation_ids, dtype=np.int32)
    h, w = seg.shape
    info = frame.camera
    view = np.asarray(info.view_matrix).reshape((4, 4), order="F")
    projection = np.asarray(info.projection_matrix).reshape((4, 4), order="F")
    inverse = np.linalg.inv(projection @ view)
    near, far = info.near_m, info.far_m
    zbuf = (far - far * near / depth) / (far - near)
    rows, cols = np.indices((h, w))
    clip = np.stack((2 * (cols + .5) / w - 1, 1 - 2 * (rows + .5) / h, 2 * zbuf - 1, np.ones_like(zbuf)), axis=-1)
    world = clip @ inverse.T
    world = world[..., :3] / world[..., 3:4]
    instances = seg & ((1 << 24) - 1)
    estimates: dict[int, ObjectEstimate] = {}
    scheme = info.segmentation_scheme
    if scheme == "pybullet_body_link":
        color_rgb = {name: rgb_value for name, (_, rgb_value) in COLORS.items()}
    elif scheme == "coded_handle":
        # A coded-handle pass paints every object in its handle code rather
        # than its material colour, so the backend's map supplies the name.
        instance_colors = dict(info.instance_colors)
    else:
        raise ValueError(f"unknown segmentation_scheme: {scheme!r}")
    for body_id in np.unique(instances):
        # Background (-1) masks to 16777215, never < 0; skip it explicitly.
        if int(body_id) == BACKGROUND_SEGMENTATION_ID:
            continue
        mask = instances == body_id
        total_px = int(mask.sum())
        # Strictly inside (near, far): depths clamped at a plane are not
        # measurements of this object.
        valid = mask & np.isfinite(depth) & (depth > near) & (depth < far)
        count = int(valid.sum())
        if count < _MIN_VALID_PX:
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
        ys, xs = np.nonzero(valid)
        points = world[valid]
        center = np.median(points, axis=0)
        x_cm = (center[0] - info.workspace_origin_m[0]) * 100
        y_cm = (center[1] - info.workspace_origin_m[1]) * 100
        height_cm = max(0.0, (center[2] - info.table_z_m) * 100)
        focal_px = h / (2 * np.tan(np.deg2rad(info.fov_deg) / 2))
        width_cm = float((xs.max() - xs.min() + 1) * np.median(depth[valid]) / focal_px * 100)
        bbox_px = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        span_x, span_y = bbox_px[2] - bbox_px[0] + 1, bbox_px[3] - bbox_px[1] + 1
        aspect = min(span_x, span_y) / max(span_x, span_y)
        depth_fraction = count / total_px if total_px else 0.0
        confidence = (
            min(1.0, count / _FULL_VIEW_PX)
            * depth_fraction
            * min(1.0, aspect / _SQUARE_ASPECT)
        )
        estimates[int(body_id)] = ObjectEstimate(
            f"body-{body_id}", name, float(x_cm), float(y_cm), float(height_cm), width_cm,
            float(confidence), depth_fraction >= _MIN_DEPTH_VALID_FRACTION, int(body_id),
            visible_px=count, source_frame=source_frame, bbox_px=bbox_px,
            depth_valid_fraction=float(depth_fraction),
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
    fused = []
    for body_id in sorted(set(primary) | set(auxiliary)):
        primary_estimate = primary.get(body_id)
        aux_estimates = auxiliary.get(body_id, [])
        if primary_estimate is None:
            fused.append(max(aux_estimates, key=lambda item: item.visible_px))
        elif not aux_estimates or _primary_is_healthy(primary_estimate):
            fused.append(primary_estimate)
        else:
            best_auxiliary = max(aux_estimates, key=lambda item: item.visible_px)
            fused.append(
                best_auxiliary if best_auxiliary.visible_px > primary_estimate.visible_px
                else primary_estimate
            )
    return Observation(frame, tuple(fused))
