"""Perception v2: tracker-owned sessions over pluggable detector providers.

Implements the P0/P1 slice of ``docs/PERCEPTION_V2_DESIGN.md``: a
``PerceptionSession`` that turns per-view detector regions into persistent
``S#`` tracks with robust lifting (top95 height, MAD-trimmed xy centre,
both-row-ends-band ``bottom_cm`` per §7.1/#232/#233), a deterministic
referring-expression resolver (§6.3), NDJSON-free annotated receipts
(§6.4), and the scoring-side GT association (§7.3) that is the only path
from an ``S#`` back to a simulator body. The v1 ``perceive()`` in
``src/backend/roboarm/perception.py`` is untouched: with ``perception_mode="oracle"``
(default through P1) every existing consumer keeps its exact behaviour,
and the oracle *provider* here reuses the same segmentation/palette
semantics as v1 so the session path is labelled, never silent.

Real detector tiers are lazy: nothing in this module imports torch or
transformers at module import (CI runs weightless, R10). Selecting an
unavailable tier raises an informative error naming
``requirements-perception.txt``.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .constants import COLOR_MATCH_MAX_SQDIST, COLORS
from .perception import BACKGROUND_SEGMENTATION_ID
from .settings import (
    PERCEPTION_ASSOC_CENTRE_MARGIN_CM,
    PERCEPTION_ASSOC_CENTRE_MAX_CM,
    PERCEPTION_ASSOC_MIN_IOU,
    PERCEPTION_ASSOC_MIN_MARGIN,
    PERCEPTION_BOTTOM_MAX_CM,
    PERCEPTION_CARRIED_GATE_CM,
    PERCEPTION_MAX_POSE_UNCERTAINTY_CM,
    PERCEPTION_MIN_THICKNESS_CM,
    PERCEPTION_MODES,
    PERCEPTION_MOVE_THRESHOLD_CM,
    PERCEPTION_STALE_TURNS,
    PERCEPTION_STATIC_GATE_CAP_CM,
    PERCEPTION_TABLE_SUSPECT_MAX_HEIGHT_CM,
    PERCEPTION_TABLE_SUSPECT_SPAN_CM,
    PERCEPTION_EE_SUPPRESS_FRACTION,
    PERCEPTION_UNKNOWN_DISPLAY_CAP,
)
from .types import grasp_z_for_height

_MIN_SEGMENTED_PX = 5
_MIN_VALID_PX = 5
_FULL_VIEW_PX = 100
_MIN_DEPTH_VALID_FRACTION = 0.5
_SQUARE_ASPECT = 0.5
_MAD_FLOOR_CM = 0.5
_TRIM_MIN_POINTS = 20
_RTOL = 1e-9

# Extended display-only colour names (§6.2: attribute, never a gate).
_EXTENDED_COLORS = {
    "blue": (30, 80, 235), "red": (235, 45, 40), "green": (30, 200, 70),
    "yellow": (240, 210, 25), "purple": (140, 25, 140), "orange": (242, 128, 13),
    "pink": (243, 140, 190), "brown": (140, 90, 50), "grey": (128, 128, 128),
    "black": (25, 25, 25), "white": (240, 240, 240), "teal": (20, 160, 160),
    "magenta": (220, 30, 180), "cyan": (30, 200, 220),
}
_COLOR_ATTR_MAX_SQDIST = 20000


# --------------------------------------------------------------------------
# Schema (§7.1)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Region:
    """One detector proposal: a mask plus its (possibly ``unknown``) label."""

    label: str
    label_score: float
    mask: np.ndarray
    color_attr: str | None = None
    detector: str = ""
    mask_quality: str = "mask"
    oracle_segmentation_id: int | None = None  # scoring side only; never serialised

    @property
    def bbox_px(self) -> tuple[int, int, int, int] | None:
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


@dataclass(frozen=True)
class PerceptionQuery:
    task_text: str = ""
    focus: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObjectEstimateV2:
    id: str
    label: str
    label_score: float
    detector: str
    color_attr: str | None
    workspace_cm: tuple[float, float]
    centre_source: str  # "aabb" | "median"
    geometry_quality: float
    height_cm: float
    bottom_cm: float | None
    thickness_cm: float | None
    size_cm: tuple[float, float]
    yaw_deg: float | None
    grasp_z_cm: float | None
    pose_uncertainty_cm: float
    height_uncertainty_cm: float
    geometry_valid: bool
    visibility: str  # "visible" | "occluded" | "stale"
    last_seen_turns_ago: int
    source_frame: str  # "primary" | "wrist" | "fused"
    image_xy_1000: tuple[int, int] | None
    bbox_px: tuple[int, int, int, int] | None
    visible_px: int
    depth_valid_fraction: float
    median_surface_cm: float | None

    @property
    def object_id(self) -> str:  # compat with v1 consumers (intent done gate)
        return self.id

    @property
    def x_cm(self) -> float:
        return self.workspace_cm[0]

    @property
    def y_cm(self) -> float:
        return self.workspace_cm[1]

    @property
    def depth_valid(self) -> bool:
        return self.geometry_valid

    @property
    def confidence(self) -> float:
        return self.geometry_quality

    @property
    def width_cm(self) -> float:
        return max(self.size_cm) if self.size_cm else 0.0


@dataclass(frozen=True)
class RelationV2:
    subject_id: str
    predicate: str
    object_id: str
    frame: str
    delta_cm: float | None
    confidence: float
    inferred: bool


@dataclass(frozen=True)
class ChangeV2:
    kind: str  # appeared|moved|carried|disappeared|occluded_now
    id: str
    delta_cm: float | None = None


@dataclass(frozen=True)
class AnnotatedFrame:
    view: str  # "primary" | "wrist"
    rgb: np.ndarray


@dataclass(frozen=True)
class ObservationV2:
    frame: object
    objects: tuple[ObjectEstimateV2, ...]
    relations: tuple[RelationV2, ...] = ()
    changes: tuple[ChangeV2, ...] = ()
    annotated_frames: tuple[AnnotatedFrame, ...] = ()
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Resolution:
    id: str | None
    rule_fired: str
    candidates: tuple[str, ...] = ()
    unresolved_reason: str | None = None


@dataclass(frozen=True)
class ScoringView:
    """Scoring-side only (§7.3 barrier): never serialised to the model."""

    internal_masks: dict  # track_id -> {view_name: bool mask} (visible tracks, current turn)
    oracle_seg: dict  # view_name -> segmentation array
    sim_body_centres: dict  # body_id -> (x_cm, y_cm), filled by the harness/evaluator
    track_centres: dict  # track_id -> (x_cm, y_cm) for every session track


@dataclass(frozen=True)
class AssociationEntry:
    track_id: str
    body_id: int | None
    method: str  # mask_iou | centre | unresolved
    score: float
    margin: float
    reason: str = ""


@dataclass(frozen=True)
class AssociationResult:
    entries: tuple[AssociationEntry, ...]

    def for_track(self, track_id: str) -> AssociationEntry | None:
        for entry in self.entries:
            if entry.track_id == track_id:
                return entry
        return None

    def body_for(self, track_id: str) -> int | None:
        entry = self.for_track(track_id)
        return entry.body_id if entry else None


# --------------------------------------------------------------------------
# Geometry helpers (§6.2/§7.1)
# --------------------------------------------------------------------------

def bottom_band_p1(valid_rows: np.ndarray, z_cm: np.ndarray) -> float | None:
    """Per-view both-row-ends band p1(z) (§7.1/#233 exact definition).

    ``valid_rows``/``z_cm`` are the raw range-valid points of one object in
    one view. Bands are the first and last ``ceil(H/4)`` image rows of the
    valid-point row bbox; the per-view value is the min of the contributing
    band p1s (empty bands contribute nothing).
    """
    if len(valid_rows) == 0:
        return None
    y0, y1 = int(valid_rows.min()), int(valid_rows.max())
    height = y1 - y0 + 1
    k = max(1, math.ceil(height / 4))
    values = []
    for band in (valid_rows < y0 + k, valid_rows > y1 - k):
        if band.any():
            values.append(float(np.percentile(z_cm[band], 1)))
    return min(values) if values else None


def eligible_grasp_z(height_cm, bottom_cm, thickness_cm, pose_uncertainty_cm,
                     geometry_valid, visibility) -> float | None:
    """§7.1 geometry-derived eligibility: grasp_z only for supported cubes."""
    if not geometry_valid or visibility != "visible":
        return None
    if bottom_cm is None or bottom_cm > PERCEPTION_BOTTOM_MAX_CM:
        return None
    if thickness_cm is None or thickness_cm < PERCEPTION_MIN_THICKNESS_CM:
        return None
    if pose_uncertainty_cm > PERCEPTION_MAX_POSE_UNCERTAINTY_CM:
        return None
    return grasp_z_for_height(height_cm)


def is_table_suspect(bottom_cm, height_cm, size_cm) -> bool:
    """§6.2 layer (3): flat, table-hugging, very wide regions are the table."""
    if bottom_cm is None:
        return False
    span = max(size_cm) if size_cm else 0.0
    return bottom_cm <= 0.5 and height_cm < PERCEPTION_TABLE_SUSPECT_MAX_HEIGHT_CM \
        and span > PERCEPTION_TABLE_SUSPECT_SPAN_CM


def _color_attr(rgb: np.ndarray, mask: np.ndarray) -> str | None:
    if int(mask.sum()) == 0:
        return None
    median = tuple(np.median(rgb[mask], axis=0).astype(int).tolist())
    name = min(_EXTENDED_COLORS,
               key=lambda known: sum((a - b) ** 2 for a, b in zip(median, _EXTENDED_COLORS[known])))
    dist = sum((a - b) ** 2 for a, b in zip(median, _EXTENDED_COLORS[name]))
    return name if dist <= _COLOR_ATTR_MAX_SQDIST else "unknown"


def _world_points(frame) -> np.ndarray:
    """Unproject a whole frame to world metres (same math as v1 perceive)."""
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    info = frame.camera
    h, w = depth.shape
    view = np.asarray(info.view_matrix).reshape((4, 4), order="F")
    projection = np.asarray(info.projection_matrix).reshape((4, 4), order="F")
    inverse = np.linalg.inv(projection @ view)
    near, far = info.near_m, info.far_m
    safe = np.where(np.isfinite(depth) & (depth > 0), depth, near)
    zbuf = (far - far * near / safe) / (far - near)
    rows, cols = np.indices((h, w))
    clip = np.stack((2 * (cols + .5) / w - 1, 1 - 2 * (rows + .5) / h, 2 * zbuf - 1,
                     np.ones_like(zbuf)), axis=-1)
    world = clip @ inverse.T
    return world[..., :3] / world[..., 3:4]


@dataclass
class _ViewEstimate:
    region: Region
    view_name: str
    frame: object
    centre_cm: tuple[float, float]
    centre_source: str
    size_cm: tuple[float, float]
    height_cm: float
    bottom_cm: float | None
    median_surface_cm: float | None
    yaw_deg: float | None
    pose_uncertainty_cm: float
    height_uncertainty_cm: float
    geometry_quality: float
    geometry_valid: bool
    bbox_px: tuple[int, int, int, int] | None
    visible_px: int
    depth_valid_fraction: float
    image_xy_1000: tuple[int, int] | None


def _lift(region: Region, frame, view_name: str) -> _ViewEstimate:
    info = frame.camera
    origin = info.workspace_origin_m
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    mask = np.asarray(region.mask, dtype=bool)
    total = int(mask.sum())
    valid = mask & np.isfinite(depth) & (depth > info.near_m) & (depth < info.far_m)
    count = int(valid.sum())
    dvf = count / total if total else 0.0
    geometry_valid = count >= _MIN_VALID_PX and dvf >= _MIN_DEPTH_VALID_FRACTION
    rgb = np.asarray(frame.rgb)
    if count == 0:
        return _ViewEstimate(
            region=region, view_name=view_name, frame=frame, centre_cm=(0.0, 0.0),
            centre_source="median", size_cm=(0.0, 0.0), height_cm=0.0, bottom_cm=None,
            median_surface_cm=None, yaw_deg=None, pose_uncertainty_cm=999.0,
            height_uncertainty_cm=999.0, geometry_quality=0.0,
            geometry_valid=False, bbox_px=None, visible_px=0, depth_valid_fraction=dvf,
            image_xy_1000=None)
    world = _world_points(frame)
    ys, xs = np.nonzero(valid)
    points = world[valid]
    xy = (points[:, :2] - np.asarray(origin)) * 100.0
    z_cm = (points[:, 2] - info.table_z_m) * 100.0
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    span_x, span_y = bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1
    aspect = min(span_x, span_y) / max(span_x, span_y)
    # MAD trim, xy-centre statistics only (§6.2); skipped below 20 points.
    inliers = np.ones(count, dtype=bool)
    if count >= _TRIM_MIN_POINTS:
        for axis in range(2):
            values = xy[:, axis]
            med = np.median(values)
            scale = 1.4826 * np.median(np.abs(values - med))
            threshold = max(3.0 * float(scale), _MAD_FLOOR_CM)
            inliers &= np.abs(values - med) <= threshold
        if not inliers.any():
            inliers = np.ones(count, dtype=bool)
    inlier_xy = xy[inliers]
    full_view = aspect >= _SQUARE_ASPECT and dvf >= 0.9 and count >= _FULL_VIEW_PX
    lo = np.percentile(inlier_xy, 5, axis=0)
    hi = np.percentile(inlier_xy, 95, axis=0)
    size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    if full_view:
        centre = ((lo + hi) / 2.0)
        centre_source = "aabb"
    else:
        centre = np.median(inlier_xy, axis=0)
        centre_source = "median"
    # Robust spreads from inliers (uncalibrated, documented as such).
    med_xy = np.median(inlier_xy, axis=0)
    robust_std = 1.4826 * np.median(np.abs(inlier_xy - med_xy), axis=0)
    # Centre uncertainty: quarter of the inlier spread (the centre estimator
    # averages the spread down; the raw spread is the footprint, not the
    # centre error) plus a sliver penalty for non-full views. Uncalibrated.
    pose_unc = float(np.mean(robust_std)) / 4.0
    if not full_view:
        pose_unc += 0.5
    height = float(max(0.0, np.percentile(z_cm, 95)))
    height_unc = float(max(0.0, np.percentile(z_cm, 75) - np.percentile(z_cm, 25)) / 2.0)
    bottom = bottom_band_p1(ys, z_cm)
    # yaw: principal axis of inlier xy; None for near-square footprints.
    yaw = None
    if len(inlier_xy) >= 10:
        cov = np.cov((inlier_xy - inlier_xy.mean(axis=0)).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[-1] > 0 and eigvals[0] / max(eigvals[-1], _RTOL) < 0.6:
            axis = eigvecs[:, -1]
            yaw = float(np.degrees(np.arctan2(axis[1], axis[0])))
    inlier_fraction = float(inliers.mean()) if count else 0.0
    quality = (inlier_fraction * dvf * min(1.0, aspect / _SQUARE_ASPECT)
               * (1.0 - min(0.5, pose_unc / 10.0)))
    mask_ys, mask_xs = np.nonzero(mask)
    image_xy = None
    if len(mask_xs):
        image_xy = (int(round(float(mask_xs.mean()) / max(frame.rgb.shape[1] - 1, 1) * 1000)),
                    int(round(float(mask_ys.mean()) / max(frame.rgb.shape[0] - 1, 1) * 1000)))
    return _ViewEstimate(
        region=region, view_name=view_name, frame=frame,
        centre_cm=(float(centre[0]), float(centre[1])), centre_source=centre_source,
        size_cm=size, height_cm=height, bottom_cm=bottom,
        median_surface_cm=float(max(0.0, np.median(z_cm))), yaw_deg=yaw,
        pose_uncertainty_cm=pose_unc, height_uncertainty_cm=height_unc,
        geometry_quality=float(quality), geometry_valid=geometry_valid,
        bbox_px=bbox, visible_px=count, depth_valid_fraction=dvf,
        image_xy_1000=image_xy)


# --------------------------------------------------------------------------
# Providers (§6.1)
# --------------------------------------------------------------------------

class DetectorProvider:
    name = "base"

    @property
    def mode(self) -> str:
        """Manifest/report tier name: always the provider actually used (#257)."""
        return self.name

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        raise NotImplementedError


# Oracle scene-object gate (squared RGB distance to the nearest palette
# colour). Deliberately looser than v1's COLOR_MATCH_MAX_SQDIST=12000: the
# §7.1/#233 probe measured the estimator on ungated oracle masks, and shaded
# wrist side faces (e.g. yellow at 14518 on four_object_clutter s0) must
# reach the fused bottom estimator. Robot/table/background measure >= 22994
# on the same probes, so the gate still excludes them. v1 ``perceive()``
# keeps its exact 12000 gate (parity pin); only this provider differs.
_ORACLE_PALETTE_MAX_SQDIST = 20000


class OracleProvider(DetectorProvider):
    """Renderer-segmentation provider (design §6.1 oracle tier).

    Masks come from ``segmentation_ids`` (the only consumer of them in the
    perception package besides scoring). Labelled ``oracle`` everywhere —
    never a silent fallback inside a detector run. Colour is an extended-
    palette display attribute (§6.2), never an identity gate beyond the
    loose scene-object gate above.
    """

    name = "oracle"

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        rgb = np.asarray(frame.rgb)
        seg = np.asarray(frame.segmentation_ids, dtype=np.int32)
        info = frame.camera
        instances = seg & ((1 << 24) - 1)
        scheme = info.segmentation_scheme
        regions = []
        if scheme == "pybullet_body_link":
            color_rgb = {name: value for name, (_, value) in COLORS.items()}
            for body_id in np.unique(instances):
                if int(body_id) == BACKGROUND_SEGMENTATION_ID:
                    continue
                mask = instances == body_id
                if int(mask.sum()) < _MIN_SEGMENTED_PX:
                    continue
                color = tuple(np.median(rgb[mask], axis=0).astype(int).tolist())
                name = min(color_rgb,
                           key=lambda known: sum((a - b) ** 2 for a, b in zip(color, color_rgb[known])))
                if sum((a - b) ** 2 for a, b in zip(color, color_rgb[name])) > _ORACLE_PALETTE_MAX_SQDIST:
                    continue
                # Saturated renders only: grey robot/table/background medians
                # can fall inside the loose distance gate but have ~no chroma.
                if max(color) - min(color) < 60:
                    continue
                attr = _color_attr(rgb, mask) or name
                regions.append(Region(f"{attr} cube", 0.0, mask, color_attr=attr,
                                      detector="oracle", oracle_segmentation_id=int(body_id)))
        elif scheme == "coded_handle":
            instance_colors = dict(info.instance_colors)
            for body_id in np.unique(instances):
                if int(body_id) == BACKGROUND_SEGMENTATION_ID:
                    continue
                name = instance_colors.get(int(body_id))
                if name is None:
                    continue
                mask = instances == body_id
                if int(mask.sum()) < _MIN_SEGMENTED_PX:
                    continue
                regions.append(Region(f"{name} cube", 0.0, mask, color_attr=name,
                                      detector="oracle", oracle_segmentation_id=int(body_id)))
        else:
            raise ValueError(f"unknown segmentation_scheme: {scheme!r}")
        return tuple(regions)


class FakeProvider(DetectorProvider):
    """Scripted regions per view; the CI workhorse (design §6.1)."""

    name = "fake"

    def __init__(self, regions=None):
        self.regions = dict(regions or {})

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        return tuple(self.regions.get(view_name, ()))


class RecordedProvider(DetectorProvider):
    """Deterministic replay of recorded bbox fixtures (JSON).

    Format: ``{"primary": [{"label", "label_score", "color_attr"?,
    "bbox_px": [x0,y0,x1,y1]}], "wrist": [...]}``. Masks are the recorded
    rectangles — recorded characterisation, not live detection.
    """

    name = "recorded"

    def __init__(self, path):
        self.path = str(path)
        with open(path, encoding="utf-8") as fh:
            self._data = json.load(fh)

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        rgb = np.asarray(frame.rgb)
        h, w = rgb.shape[:2]
        regions = []
        for entry in self._data.get(view_name, ()):
            x0, y0, x1, y1 = (int(v) for v in entry["bbox_px"])
            mask = np.zeros((h, w), dtype=bool)
            mask[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = True
            if not mask.any():
                continue
            regions.append(Region(
                str(entry.get("label", "unknown")), float(entry.get("label_score", 0.0)), mask,
                color_attr=entry.get("color_attr") or _color_attr(rgb, mask),
                detector="recorded", mask_quality=entry.get("mask_quality", "box")))
        return tuple(regions)


class StubDetectorProvider(DetectorProvider):
    """A real tier selected without its stack: informative, never silent."""

    def __init__(self, tier: str):
        self.name = tier
        self.tier = tier

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        raise RuntimeError(
            f"perception tier {self.tier!r} is not available in this environment: "
            "install the optional detector stack with "
            "`pip install -r requirements-perception.txt` (and download its "
            "weights), or select perception_mode=oracle/fake/recorded")


class GroundingDinoProvider(DetectorProvider):
    """Grounding DINO boxes (+ depth-trimmed box masks); NO SAM 2 stage (#261).

    The mode is named ``groundingdino_box`` after what it actually does —
    the design's ``groundingdino_sam2`` tier (GDINO -> SAM2 masks) is NOT
    implemented, and no run may claim it via this provider. Lazy by
    construction: no torch/transformers/PIL import until the first
    ``detect`` call, and failure names the optional requirements file.
    Unspiked (spike download never completed, PR #252); compatibility with
    any specific transformers version is UNKNOWN (residual #268).
    """

    name = "groundingdino_box"
    _MODEL_ID = "IDEA-Research/grounding-dino-tiny"

    def __init__(self, model_id=None, *, box_threshold=0.25, text_threshold=0.25):
        self.model_id = model_id or self._MODEL_ID
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                f"{self.name} provider needs the optional detector stack: "
                "pip install -r requirements-perception.txt "
                f"(missing: {exc.name})") from exc
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).eval()

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        try:
            import torch
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                f"{self.name} provider needs the optional detector stack: "
                "pip install -r requirements-perception.txt "
                f"(missing: {exc.name})") from exc
        self._load()
        prompts = _prompt_set(query)
        rgb = np.asarray(frame.rgb)
        image = Image.fromarray(rgb.astype(np.uint8))
        inputs = self._processor(images=image, text=[[f"{p}." for p in prompts]],
                                 return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        h, w = rgb.shape[:2]
        target = {"target_sizes": torch.tensor([[h, w]]).to(device)}
        results = self._processor.post_process_grounded_object_detection(
            outputs, threshold=self.box_threshold, text_threshold=self.text_threshold, **target)[0]
        regions = []
        depth = np.asarray(frame.depth_m, dtype=np.float64)
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            x0, y0, x1, y1 = (float(v) for v in box.tolist())
            mask = np.zeros((h, w), dtype=bool)
            mask[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))] = True
            # Trim box interior by depth discontinuity (§6.2 box tier): the
            # object is nearer than the table/background behind it.
            inside = depth[mask]
            usable = inside[np.isfinite(inside) & (inside > 0)]
            if len(usable) >= 20:
                threshold = float(np.percentile(usable, 30)) * 1.25
                trimmed = mask & (depth <= threshold)
                if int(trimmed.sum()) >= _MIN_SEGMENTED_PX:
                    mask = trimmed
            if int(mask.sum()) < _MIN_SEGMENTED_PX:
                continue
            regions.append(Region(str(label), float(score), mask,
                                  color_attr=_color_attr(rgb, mask),
                                  detector=self.name, mask_quality="box"))
        return tuple(regions)


class Sam2Provider(DetectorProvider):
    """SAM 2.1 automatic RGB masks (no text prompting); NO simulator GT.

    Proposals come from pixels alone via ``roboarm.perception_sam2``; the
    label is the extended-palette colour attribute, never an identity gate.
    Lazy by construction: no torch/sam2 import until the first ``detect``
    (the segmenter itself lazy-loads and names ``requirements-sam2.txt``).
    Geometry still comes from metric depth in the session estimator, so
    replacing coded-handle masks changes only where masks originate.
    """

    name = "sam2"

    def __init__(self, checkpoint=None, *, model_size="small", device="cpu",
                 min_area_px=100, segmenter=None):
        self.checkpoint = checkpoint
        self.model_size = model_size
        self.device = device
        self.min_area_px = min_area_px
        self._segmenter = segmenter

    def _get_segmenter(self):
        if self._segmenter is None:
            from .perception_sam2 import Sam2Segmenter

            self._segmenter = Sam2Segmenter(
                self.checkpoint, model_size=self.model_size, device=self.device,
                min_area_px=self.min_area_px)
        return self._segmenter

    def detect(self, frame, query, view_name="primary") -> tuple[Region, ...]:
        rgb = np.asarray(frame.rgb)
        segmenter = self._get_segmenter()
        regions = []
        for proposal in segmenter.segment(rgb):
            mask = np.asarray(proposal.mask).astype(bool)
            if mask.ndim != 2 or mask.shape != rgb.shape[:2]:
                raise ValueError(
                    f"SAM 2.1 mask shape {mask.shape} does not match RGB frame {rgb.shape[:2]}"
                )
            if int(mask.sum()) < _MIN_SEGMENTED_PX:
                continue
            color = _color_attr(rgb, mask)
            label = f"{color} object" if color else "object"
            regions.append(Region(label, float(proposal.score), mask,
                                  color_attr=color, detector=self.name,
                                  mask_quality="mask"))
        return tuple(regions)


_PROMPT_COLORS = ("red", "blue", "green", "yellow", "purple", "orange", "pink",
                  "brown", "grey", "gray", "black", "white", "teal", "magenta", "cyan")


def _prompt_set(query) -> list[str]:
    """Detector prompts: focus phrases + colour-object phrases + generics (#261).

    Single task words ("move", "the", …) are never fed to the detector;
    colour words present in the task become ``"<colour> cube"`` phrases.
    """
    prompts: list[str] = []
    for phrase in getattr(query, "focus", ()) or ():
        if phrase and phrase not in prompts:
            prompts.append(phrase)
    task = (getattr(query, "task_text", "") or "").lower()
    words = [w.strip(".,;:()[]\"'") for w in task.split()]
    for colour in _PROMPT_COLORS:
        if colour in words and f"{colour} cube" not in prompts:
            prompts.append(f"{colour} cube")
    for generic in ("object", "cube", "box"):
        if generic not in prompts:
            prompts.append(generic)
    return prompts


def provider_for_mode(mode: str, *, recorded_path=None, fake_regions=None) -> DetectorProvider:
    if mode == "oracle":
        return OracleProvider()
    if mode == "fake":
        return FakeProvider(fake_regions or {})
    if mode == "recorded":
        if not recorded_path:
            raise ValueError("recorded perception mode needs recorded_path "
                             "(a JSON fixture of boxes per view)")
        return RecordedProvider(recorded_path)
    if mode == "groundingdino_box":
        return GroundingDinoProvider()
    if mode == "sam2":
        return Sam2Provider()
    if mode in PERCEPTION_MODES:
        return StubDetectorProvider(mode)
    raise ValueError(f"unknown perception mode {mode!r}; expected one of {PERCEPTION_MODES}")


# --------------------------------------------------------------------------
# Annotation (§6.4): numpy-only S# chips (CI has no PIL)
# --------------------------------------------------------------------------

_FONT = {
    "S": ("011", "100", "010", "001", "110"),
    "0": ("111", "101", "101", "101", "111"), "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"), "3": ("111", "001", "011", "001", "111"),
    "4": ("101", "101", "111", "001", "001"), "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"), "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"), "9": ("111", "101", "111", "001", "111"),
    "+": ("000", "010", "111", "010", "000"), "Y": ("101", "101", "010", "010", "010"),
    "#": ("101", "111", "101", "111", "101"), "-": ("000", "000", "111", "000", "000"),
    " ": ("000", "000", "000", "000", "000"),
}


def _draw_text(img, text, x, y, fg=(0, 0, 0), scale=2):
    h, w = img.shape[:2]
    for ci, ch in enumerate(text):
        glyph = _FONT.get(ch.upper(), _FONT[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    yy, xx = y + gy * scale, x + (ci * 4 + gx) * scale
                    img[max(0, yy):min(h, yy + scale), max(0, xx):min(w, xx + scale)] = fg
    return img


def annotate_frame(rgb, objects_with_boxes) -> np.ndarray:
    """Draw bbox outlines + S# chips; ``objects_with_boxes`` = (id, bbox) pairs."""
    img = np.array(rgb, dtype=np.uint8, copy=True)
    h, w = img.shape[:2]
    for track_id, bbox in objects_with_boxes:
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        t = 2
        img[max(0, y0):min(h, y0 + t), max(0, x0):min(w, x1 + 1)] = (255, 255, 255)
        img[max(0, y1 - t + 1):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = (255, 255, 255)
        img[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x0 + t)] = (255, 255, 255)
        img[max(0, y0):min(h, y1 + 1), max(0, x1 - t + 1):min(w, x1 + 1)] = (255, 255, 255)
        label = str(track_id)
        chip_w, chip_h = (len(label) * 4 + 1) * 2 + 4, 5 * 2 + 4
        cx, cy = max(0, x0), max(0, y0 - chip_h)
        if cy + chip_h > h:
            cy = max(0, y0)
        img[cy:min(h, cy + chip_h), cx:min(w, cx + chip_w)] = (255, 220, 0)
        _draw_text(img, label, cx + 2, cy + 2)
    # +y north arrow (workspace +y), top-right corner.
    ax, ay = w - 14, 8
    img[ay:ay + 12, ax:ax + 2] = (255, 255, 255)
    _draw_text(img, "+Y", max(0, w - 34), ay + 14, fg=(255, 255, 255), scale=1)
    return img


# --------------------------------------------------------------------------
# Tracking (§6.3)
# --------------------------------------------------------------------------

@dataclass
class _Track:
    num: int
    centre_cm: tuple[float, float]
    label: str
    label_score: float
    color_attr: str | None
    size_cm: tuple[float, float]
    last_seen_turn: int
    was_visible_last_turn: bool = False
    was_stale: bool = False

    @property
    def id(self) -> str:
        return f"S{self.num}"

    @property
    def footprint_diag(self) -> float:
        return math.hypot(*self.size_cm) if self.size_cm else 0.0


def _static_gate(footprint_diag: float) -> float:
    return min(PERCEPTION_STATIC_GATE_CAP_CM, max(4.0, 0.6 * footprint_diag))


def aux_view_name(index: int) -> str:
    """Canonical auxiliary view names: wrist, wrist1, … (#265)."""
    return "wrist" if index == 0 else f"wrist{index}"


def source_label(view_name: str) -> str:
    """Schema source_frame label for a view name (primary|wrist)."""
    return "primary" if view_name == "primary" else "wrist"


@dataclass
class _Fused:
    chosen: _ViewEstimate
    views: dict  # view_name -> _ViewEstimate
    bottom_cm: float | None


class PerceptionSession:
    """Stateful per-episode perception: owns the tracker (§6.3/§7.2)."""

    def __init__(self, provider: DetectorProvider, *,
                 unknown_display_cap: int = PERCEPTION_UNKNOWN_DISPLAY_CAP):
        self.provider = provider
        self.unknown_display_cap = unknown_display_cap
        self._tracks: dict[int, _Track] = {}
        self._next_num = 1
        self._turn = 0
        self._ee_xy: tuple[float, float] | None = None
        self._ee_z_cm: float | None = None
        self._prev_ee_xy: tuple[float, float] | None = None
        self._ee_delta: tuple[float, float] = (0.0, 0.0)
        self._gripper_closed = False
        self._last_masks: dict[str, dict[str, np.ndarray]] = {}
        self._last_frame = None
        self._last_objects: tuple[ObjectEstimateV2, ...] = ()
        self._last_all_objects: tuple[ObjectEstimateV2, ...] = ()
        self._last_views_by_track: dict[str, dict[str, _ViewEstimate]] = {}
        self._last_view_estimates: tuple[_ViewEstimate, ...] = ()

    # -- ego motion ---------------------------------------------------------
    def update_ego_motion(self, ee_delta_cm=None, gripper_closed=False, ee_xy_cm=None, ee_z_cm=None):
        if ee_xy_cm is not None:
            ee_xy_cm = (float(ee_xy_cm[0]), float(ee_xy_cm[1]))
            if ee_delta_cm is None and self._ee_xy is not None:
                ee_delta_cm = (ee_xy_cm[0] - self._ee_xy[0], ee_xy_cm[1] - self._ee_xy[1])
            self._prev_ee_xy = self._ee_xy
            self._ee_xy = ee_xy_cm
        if ee_delta_cm is not None:
            self._ee_delta = (float(ee_delta_cm[0]), float(ee_delta_cm[1]))
        if ee_z_cm is not None:
            self._ee_z_cm = float(ee_z_cm)
        self._gripper_closed = bool(gripper_closed)

    def _is_gripping(self, track: _Track) -> bool:
        if not self._gripper_closed:
            return False
        if self._ee_xy is not None:
            predicted = (track.centre_cm[0] + self._ee_delta[0],
                         track.centre_cm[1] + self._ee_delta[1])
            if math.dist(predicted, self._ee_xy) <= 5.0:
                return True
        if self._prev_ee_xy is not None and math.dist(track.centre_cm, self._prev_ee_xy) <= 5.0:
            return True
        return False

    # -- main entry ---------------------------------------------------------
    def perceive(self, frame, query=None) -> ObservationV2:
        query = query or PerceptionQuery()
        self._turn += 1
        started = time.perf_counter()
        views = [("primary", frame)]
        for index, aux in enumerate(getattr(frame, "auxiliary_frames", ()) or ()):
            views.append((aux_view_name(index), aux))
        per_view: dict[str, list[_ViewEstimate]] = {}
        detect_s = time.perf_counter()
        for view_name, view_frame in views:
            estimates = []
            for region in self.provider.detect(view_frame, query, view_name):
                if int(np.asarray(region.mask).sum()) < 1:
                    continue
                estimates.append(_lift(region, view_frame, view_name))
            per_view[view_name] = estimates
        detector_s = time.perf_counter() - detect_s
        region_count = sum(len(v) for v in per_view.values())

        fused = self._fuse(per_view)
        diagnostics = {
            "perception_mode": self.provider.name,
            "detector_latency_s": round(detector_s, 4),
            "region_count": region_count,
            "prompt_set": list(_prompt_set(query)),
            "robot_suspect_count": 0,
            "table_suspect_count": 0,
            "unknown_overflow_count": 0,
            "unknown_overflow_ids": [],
        }
        # Suppression layers (§6.2): robot-suspect then table-suspect.
        kept = []
        for item in fused:
            est = item.chosen
            if is_table_suspect(item.bottom_cm, est.height_cm, est.size_cm):
                diagnostics["table_suspect_count"] += 1
                continue
            if self._ee_xy is not None and not self._any_gripping_near(est.centre_cm) \
                    and not self._ee_target_exempt(est) \
                    and self._robot_overlap(est) > PERCEPTION_EE_SUPPRESS_FRACTION:
                diagnostics["robot_suspect_count"] += 1
                continue
            kept.append(item)
        fused = kept

        objects, changes, masks_now, views_by_track = self._track(fused)
        relations = self._relations(objects, frame)
        # Display cap for unknowns (§6.4, #262): task-relevant unknowns first
        # and bypassing the cap; tracks always retained (resolver searches
        # _last_all_objects, overflow is counted here).
        query_text = " ".join([query.task_text or "", *(query.focus or ())]).lower()

        def _relevant(obj) -> bool:
            if obj.label != "unknown":
                return True
            if obj.color_attr and obj.color_attr.lower() in query_text:
                return True
            return any(tok in query_text for tok in obj.label.lower().split())

        shown = []
        unknowns = []
        for obj in objects:
            (unknowns if obj.label == "unknown" else shown).append(obj)
        relevant = [o for o in unknowns if _relevant(o)]
        rest = sorted((o for o in unknowns if not _relevant(o)), key=lambda o: -o.label_score)
        shown_unknowns = relevant + rest[:max(0, self.unknown_display_cap - len(relevant))]
        overflow = rest[max(0, self.unknown_display_cap - len(relevant)):]
        shown.extend(shown_unknowns)
        diagnostics["unknown_overflow_count"] = len(overflow)
        diagnostics["unknown_overflow_ids"] = [o.id for o in overflow]
        shown.sort(key=lambda o: int(o.id[1:]) if o.id[1:].isdigit() else 0)

        # Annotation (#256): each view's image carries only boxes computed in
        # THAT view's pixels — primary boxes from primary-view estimates,
        # wrist boxes from wrist-view estimates; never cross-drawn.
        def _boxes_for(view_name):
            boxes = []
            for o in shown:
                ve = views_by_track.get(o.id, {}).get(view_name)
                if ve is not None and ve.bbox_px:
                    boxes.append((o.id, ve.bbox_px))
            return boxes

        annotated = [AnnotatedFrame("primary", annotate_frame(
            np.asarray(frame.rgb), _boxes_for("primary")))]
        for index, aux in enumerate(getattr(frame, "auxiliary_frames", ()) or ()):
            vname = aux_view_name(index)
            if per_view.get(vname) or _boxes_for(vname):
                annotated.append(AnnotatedFrame(vname, annotate_frame(
                    np.asarray(aux.rgb), _boxes_for(vname))))
        self._last_masks = masks_now
        self._last_frame = frame
        self._last_objects = tuple(shown)
        self._last_all_objects = tuple(objects)
        self._last_views_by_track = views_by_track
        self._last_view_estimates = tuple(e for v in per_view.values() for e in v)
        return ObservationV2(frame=frame, objects=tuple(shown), relations=tuple(relations),
                             changes=tuple(changes), annotated_frames=tuple(annotated),
                             diagnostics=diagnostics)

    def _any_gripping_near(self, centre_cm) -> bool:
        if not self._gripper_closed or self._ee_xy is None:
            return False
        return math.dist(centre_cm, self._ee_xy) <= 5.0

    def _ee_target_exempt(self, est: _ViewEstimate) -> bool:
        """Grasp-target exemption from robot-suspect suppression (#255).

        An object centred under the EE (approach target, gripper open or
        closed) is never the robot. When the EE height is known, the
        exemption also requires the object's top at/below the EE plane —
        the gripper itself rides at/above the EE plane and stays
        suppressible. Without a known EE height the xy-centred exemption
        applies alone (harness always passes z; tests may omit it).
        """
        if self._ee_xy is None:
            return False
        if math.dist(est.centre_cm, self._ee_xy) > 6.0:
            return False
        if self._ee_z_cm is not None and est.height_cm > self._ee_z_cm + 2.0:
            return False
        return True

    def _robot_overlap(self, est: _ViewEstimate) -> float:
        """Fraction of the winning mask inside a 24px disc at projected EE."""
        if self._ee_xy is None:
            return 0.0
        info = est.frame.camera
        origin = info.workspace_origin_m
        # EE world point at its last lifted height-ish plane: use table + 10cm.
        world = np.array([(self._ee_xy[0] / 100.0 + origin[0]),
                          (self._ee_xy[1] / 100.0 + origin[1]),
                          info.table_z_m + 0.10, 1.0])
        view = np.asarray(info.view_matrix).reshape((4, 4), order="F")
        proj = np.asarray(info.projection_matrix).reshape((4, 4), order="F")
        clip = proj @ view @ world
        if abs(clip[3]) < _RTOL:
            return 0.0
        ndc = clip[:3] / clip[3]
        h, w = np.asarray(est.frame.rgb).shape[:2]
        cx, cy = (ndc[0] + 1) / 2 * w, (1 - ndc[1]) / 2 * h
        ys, xs = np.nonzero(np.asarray(est.region.mask))
        if len(xs) == 0:
            return 0.0
        inside = (xs - cx) ** 2 + (ys - cy) ** 2 <= 24.0 ** 2
        return float(inside.mean())

    def _fuse(self, per_view) -> list[_Fused]:
        primary = list(per_view.get("primary", ()))
        # All auxiliary estimates (wrist, wrist1, …) pair against primary;
        # greedy nearest-first keeps dense scenes correct (#265).
        aux = [est for name, ests in per_view.items() if name != "primary" for est in ests]
        pairs = []
        for i, p in enumerate(primary):
            for j, wst in enumerate(aux):
                d = math.dist(p.centre_cm, wst.centre_cm)
                # Cross-view centres of one body differ by the wrist view's
                # visible-surface bias (several cm); greedy nearest-first
                # pairing keeps dense scenes correct at the wider gate.
                gate = PERCEPTION_STATIC_GATE_CAP_CM
                if d <= gate:
                    pairs.append((d, i, j))
        used_p, used_w, matched = set(), set(), {}
        for _d, i, j in sorted(pairs):
            if i not in used_p and j not in used_w:
                used_p.add(i); used_w.add(j)
                matched[i] = j
        fused = []
        for i, p in enumerate(primary):
            views = {"primary": p}
            if i in matched:
                west = aux[matched[i]]
                views[west.view_name] = west
            fused.append(self._fuse_one(views))
        for j, wst in enumerate(aux):
            if j not in used_w:
                fused.append(self._fuse_one({wst.view_name: wst}))
        return fused

    @staticmethod
    def _fuse_one(views) -> _Fused:
        primary = views.get("primary")
        if primary is not None and primary.geometry_valid \
                and primary.geometry_quality >= 0.7 and primary.pose_uncertainty_cm <= 2.0:
            chosen = primary
        else:
            chosen = max(views.values(), key=lambda v: v.geometry_quality)
        bottoms = [v.bottom_cm for v in views.values() if v.bottom_cm is not None]
        return _Fused(chosen=chosen, views=dict(views),
                      bottom_cm=min(bottoms) if bottoms else None)

    def _track(self, fused: list[_Fused]):
        changes: list[ChangeV2] = []
        masks_now: dict[str, dict[str, np.ndarray]] = {}
        views_by_track: dict[str, dict[str, _ViewEstimate]] = {}
        # Candidate pairs with ByteTrack-style two stages (§6.3).
        remaining_dets = list(range(len(fused)))
        assignments: dict[int, int] = {}  # det index -> track num
        used_tracks: set[int] = set()
        for stage in ("confident", "all"):
            candidates = []
            for di in remaining_dets:
                det = fused[di].chosen
                if stage == "confident" and det.region.label_score < 0.5:
                    continue
                for track in self._tracks.values():
                    if track.num in used_tracks:
                        continue
                    gripping = self._is_gripping(track)
                    predicted = track.centre_cm
                    if gripping:
                        predicted = (track.centre_cm[0] + self._ee_delta[0],
                                     track.centre_cm[1] + self._ee_delta[1])
                    dist = math.dist(predicted, det.centre_cm)
                    gate = PERCEPTION_CARRIED_GATE_CM if gripping else _static_gate(track.footprint_diag)
                    if dist > gate:
                        continue
                    penalty = 2.0 if (track.label != det.region.label
                                      and "unknown" not in (track.label, det.region.label)) else 0.0
                    candidates.append((dist + penalty, dist, di, track.num, gripping))
            for _cost, _dist, di, tnum, _grip in sorted(candidates):
                if di in assignments or tnum in used_tracks:
                    continue
                assignments[di] = tnum
                used_tracks.add(tnum)
            remaining_dets = [di for di in remaining_dets if di not in assignments]

        objects: list[ObjectEstimateV2] = []
        seen_tracks: set[int] = set()
        for di, item in enumerate(fused):
            est = item.chosen
            tnum = assignments.get(di)
            carried = False
            if tnum is None:
                tnum = self._next_num
                self._next_num += 1
                track = _Track(tnum, est.centre_cm, est.region.label, est.region.label_score,
                               est.region.color_attr, est.size_cm, self._turn)
                self._tracks[tnum] = track
                changes.append(ChangeV2("appeared", track.id))
            else:
                track = self._tracks[tnum]
                carried = self._is_gripping(track)
                moved_dist = math.dist(track.centre_cm, est.centre_cm)
                if carried:
                    changes.append(ChangeV2("carried", track.id, round(moved_dist, 2)))
                elif moved_dist > PERCEPTION_MOVE_THRESHOLD_CM:
                    changes.append(ChangeV2("moved", track.id, round(moved_dist, 2)))
                track.centre_cm = est.centre_cm
                track.label = est.region.label
                track.label_score = est.region.label_score
                track.color_attr = est.region.color_attr or track.color_attr
                track.size_cm = est.size_cm
                track.last_seen_turn = self._turn
            seen_tracks.add(tnum)
            track_masks = {}
            for view_name, ve in item.views.items():
                track_masks[view_name] = np.asarray(ve.region.mask, dtype=bool)
            masks_now[track.id] = track_masks
            views_by_track[track.id] = dict(item.views)
            objects.append(self._to_object(track, item, age=0))
        for track in self._tracks.values():
            if track.num in seen_tracks:
                track.was_visible_last_turn = True
                track.was_stale = False
                continue
            age = self._turn - track.last_seen_turn
            if track.was_visible_last_turn:
                changes.append(ChangeV2("occluded_now", track.id))
            stale_now = age > PERCEPTION_STALE_TURNS
            if stale_now and not track.was_stale:
                changes.append(ChangeV2("disappeared", track.id))
            track.was_visible_last_turn = False
            track.was_stale = stale_now
            objects.append(self._to_stale_object(track, age))
        objects.sort(key=lambda o: int(o.id[1:]) if o.id[1:].isdigit() else 0)
        return objects, changes, masks_now, views_by_track

    def _to_object(self, track: _Track, item: _Fused, age: int) -> ObjectEstimateV2:
        est = item.chosen
        bottom = item.bottom_cm
        thickness = (est.height_cm - bottom) if bottom is not None else None
        primary = item.views.get("primary")
        return ObjectEstimateV2(
            id=track.id, label=est.region.label, label_score=float(est.region.label_score),
            detector=est.region.detector or self.provider.name,
            color_attr=est.region.color_attr, workspace_cm=est.centre_cm,
            centre_source=est.centre_source, geometry_quality=est.geometry_quality,
            height_cm=est.height_cm, bottom_cm=bottom, thickness_cm=thickness,
            size_cm=est.size_cm, yaw_deg=est.yaw_deg,
            grasp_z_cm=eligible_grasp_z(est.height_cm, bottom, thickness,
                                        est.pose_uncertainty_cm, est.geometry_valid, "visible"),
            pose_uncertainty_cm=est.pose_uncertainty_cm,
            height_uncertainty_cm=est.height_uncertainty_cm,
            geometry_valid=est.geometry_valid, visibility="visible",
            last_seen_turns_ago=age,
            source_frame=("fused" if len(item.views) > 1 else source_label(est.view_name)),
            image_xy_1000=(primary.image_xy_1000 if primary else None),
            bbox_px=est.bbox_px, visible_px=est.visible_px,
            depth_valid_fraction=est.depth_valid_fraction,
            median_surface_cm=est.median_surface_cm)

    def _to_stale_object(self, track: _Track, age: int) -> ObjectEstimateV2:
        visibility = "stale" if age > PERCEPTION_STALE_TURNS else "occluded"
        return ObjectEstimateV2(
            id=track.id, label=track.label, label_score=float(track.label_score),
            detector=self.provider.name, color_attr=track.color_attr,
            workspace_cm=track.centre_cm, centre_source="median", geometry_quality=0.0,
            height_cm=0.0, bottom_cm=None, thickness_cm=None, size_cm=track.size_cm,
            yaw_deg=None, grasp_z_cm=None, pose_uncertainty_cm=999.0,
            height_uncertainty_cm=999.0, geometry_valid=False, visibility=visibility,
            last_seen_turns_ago=age, source_frame="primary", image_xy_1000=None,
            bbox_px=None, visible_px=0, depth_valid_fraction=0.0, median_surface_cm=None)

    # -- scene graph ---------------------------------------------------------
    def _relations(self, objects, frame) -> list[RelationV2]:
        visible = [o for o in objects if o.visibility == "visible"]
        info = frame.camera
        eye_cm = ((info.eye_m[0] - info.workspace_origin_m[0]) * 100,
                  (info.eye_m[1] - info.workspace_origin_m[1]) * 100)
        relations = []
        for i, a in enumerate(visible):
            for b in visible[i + 1:]:
                # One frame per comparison (#263): both primary image_xy ->
                # camera frame; otherwise both workspace x -> workspace frame.
                # Never mix 0-1000 image units with workspace cm, and
                # delta_cm is always the workspace centre distance (cm).
                pair_dist = math.dist(a.workspace_cm, b.workspace_cm)
                if a.image_xy_1000 and b.image_xy_1000:
                    cmp_frame, ua, ub = "camera", a.image_xy_1000[0], b.image_xy_1000[0]
                else:
                    cmp_frame, ua, ub = "workspace", a.workspace_cm[0], b.workspace_cm[0]
                if ua != ub:
                    left, right = (a, b) if ua < ub else (b, a)
                    relations.append(RelationV2(left.id, "left_of", right.id, cmp_frame,
                                                pair_dist, 0.8, False))
                    relations.append(RelationV2(right.id, "right_of", left.id, cmp_frame,
                                                pair_dist, 0.8, False))
                da, db = math.dist(a.workspace_cm, eye_cm), math.dist(b.workspace_cm, eye_cm)
                if abs(da - db) > 1.0:
                    behind, front = (a, b) if da > db else (b, a)
                    relations.append(RelationV2(behind.id, "behind", front.id, "camera",
                                                abs(da - db), 0.7, False))
                dist = math.dist(a.workspace_cm, b.workspace_cm)
                if dist <= 10.0:
                    relations.append(RelationV2(a.id, "near", b.id, "workspace", dist, 0.8, False))
                for top, sup in ((a, b), (b, a)):
                    if top.bottom_cm is None:
                        continue
                    if sup.height_cm - 1.5 <= top.bottom_cm <= sup.height_cm + 2.5 \
                            and abs(top.workspace_cm[0] - sup.workspace_cm[0]) < (top.size_cm[0] + sup.size_cm[0]) / 2 \
                            and abs(top.workspace_cm[1] - sup.workspace_cm[1]) < (top.size_cm[1] + sup.size_cm[1]) / 2:
                        relations.append(RelationV2(top.id, "on_top_of", sup.id, "workspace",
                                                    top.bottom_cm, 0.7, False))
                # Inferred containment: centre inside the other's footprint.
                for inner, outer in ((a, b), (b, a)):
                    if abs(inner.workspace_cm[0] - outer.workspace_cm[0]) < outer.size_cm[0] / 2 \
                            and abs(inner.workspace_cm[1] - outer.workspace_cm[1]) < outer.size_cm[1] / 2 \
                            and inner.bottom_cm is not None and outer.bottom_cm is not None \
                            and inner.bottom_cm > outer.bottom_cm + 1.0:
                        relations.append(RelationV2(inner.id, "inside", outer.id, "workspace",
                                                    None, 0.5, True))
        return relations

    # -- resolver (§6.3 R2) --------------------------------------------------
    def resolve(self, expr: str) -> Resolution:
        # Search ALL tracks (incl. cap-overflow unknowns), visible only (#262).
        pool_all = self._last_all_objects or self._last_objects
        objects = [o for o in pool_all if o.visibility == "visible"]
        text = " ".join(str(expr).lower().split())
        if not text:
            return Resolution(None, "none", (), "empty-expression")
        # Strip a leading article so design R2 phrasings resolve (#258).
        bare = re.sub(r"^(the|a|an)\s+", "", text)
        superlatives = ("leftmost", "rightmost", "tallest", "nearest", "farthest")
        for word in superlatives:
            if bare.startswith(f"{word} ") or bare == word:
                rest = bare[len(word):].strip()
                if any(w in text for w in (" between ", "second")):
                    return Resolution(None, "none", (), "outside-grammar")
                pool = [o for o in objects if self._matches(o, rest)] if rest else list(objects)
                if not pool:
                    return Resolution(None, f"superlative:{word}", (), "no-match")
                if word in ("leftmost", "rightmost"):
                    # Single frame for the whole pool (#263): image u only
                    # when every candidate has it, else workspace x.
                    use_image = all(o.image_xy_1000 for o in pool)
                    keyfn = (lambda o: o.image_xy_1000[0]) if use_image else (lambda o: o.workspace_cm[0])
                    chosen = (min if word == "leftmost" else max)(pool, key=keyfn)
                elif word == "tallest":
                    chosen = max(pool, key=lambda o: o.height_cm)
                else:
                    eye = (0.0, 0.0)
                    if self._last_frame is not None:
                        info = self._last_frame.camera
                        eye = ((info.eye_m[0] - info.workspace_origin_m[0]) * 100,
                               (info.eye_m[1] - info.workspace_origin_m[1]) * 100)
                    chosen = (min if word == "nearest" else max)(pool, key=lambda o: math.dist(o.workspace_cm, eye))
                return Resolution(chosen.id, f"superlative:{word}", tuple(o.id for o in pool))
        if any(w in text for w in (" between ", "second ", "taller than", " than ")):
            return Resolution(None, "none", (), "outside-grammar")
        relation_words = ((" in front of ", "front_of"), (" left of ", "left_of"),
                          (" right of ", "right_of"), (" behind ", "behind"),
                          (" next to ", "near"), (" on top of ", "on_top_of"))
        for needle, predicate in relation_words:
            if needle in text:
                head, anchor_label = text.split(needle, 1)
                subjects = [o for o in objects if self._matches(o, head)]
                anchors = [o for o in objects if self._matches(o, anchor_label)]
                valid = []
                for s in subjects:
                    for a in anchors:
                        if s.id == a.id:
                            continue
                        if self._satisfies(s, a, predicate):
                            valid.append(s)
                            break
                if not valid:
                    return Resolution(None, f"relation:{predicate}", (), "no-candidate-satisfies-relation")
                if len(valid) == 1:
                    return Resolution(valid[0].id, f"relation:{predicate}", (valid[0].id,))
                # Deterministic tie-break: nearest satisfying subject to its anchor.
                def anchor_dist(s):
                    return min(math.dist(s.workspace_cm, a.workspace_cm) for a in anchors)
                chosen = min(valid, key=anchor_dist)
                return Resolution(chosen.id, f"relation:{predicate}", tuple(o.id for o in valid))
        matches = [o for o in objects if self._matches(o, text)]
        if not matches:
            return Resolution(None, "label", (), "no-match")
        if len(matches) == 1:
            return Resolution(matches[0].id, "label", (matches[0].id,))
        return Resolution(None, "label", tuple(o.id for o in matches), f"ambiguous:{len(matches)}")

    def _matches(self, obj: ObjectEstimateV2, phrase: str) -> bool:
        phrase = phrase.strip()
        if not phrase:
            return True
        tokens = [t for t in phrase.split() if t not in ("the", "a", "an")]
        if not tokens:
            return True
        label = obj.label.lower()
        colour = (obj.color_attr or "").lower()
        for token in tokens:
            if token == colour or token in label.split() or token == label:
                continue
            if token in ("cube", "cubes", "object", "objects", "box") and ("cube" in label or "box" in label):
                continue
            return False
        return True

    def _satisfies(self, subj: ObjectEstimateV2, anchor: ObjectEstimateV2, predicate: str) -> bool:
        if predicate in ("left_of", "right_of"):
            # One frame per comparison (#263): image u iff both have it.
            if subj.image_xy_1000 and anchor.image_xy_1000:
                su, au = subj.image_xy_1000[0], anchor.image_xy_1000[0]
            else:
                su, au = subj.workspace_cm[0], anchor.workspace_cm[0]
            return su < au if predicate == "left_of" else su > au
        if predicate in ("behind", "front_of"):
            eye = (0.0, 0.0)
            if self._last_frame is not None:
                info = self._last_frame.camera
                eye = ((info.eye_m[0] - info.workspace_origin_m[0]) * 100,
                       (info.eye_m[1] - info.workspace_origin_m[1]) * 100)
            ds = math.dist(subj.workspace_cm, eye)
            da = math.dist(anchor.workspace_cm, eye)
            return ds > da if predicate == "behind" else ds < da
        if predicate == "near":
            return math.dist(subj.workspace_cm, anchor.workspace_cm) <= 15.0
        if predicate == "on_top_of":
            return subj.bottom_cm is not None and anchor.height_cm - 1.5 <= subj.bottom_cm <= anchor.height_cm + 2.5
        return False

    # -- scoring view --------------------------------------------------------
    def scoring_view(self) -> ScoringView:
        oracle_seg = {}
        if self._last_frame is not None:
            oracle_seg["primary"] = np.asarray(self._last_frame.segmentation_ids)
            for i, aux in enumerate(getattr(self._last_frame, "auxiliary_frames", ()) or ()):
                oracle_seg[aux_view_name(i)] = np.asarray(aux.segmentation_ids)
        # All tracks incl. cap-overflow unknowns (#262); pre-first-perceive
        # this is empty and association trivially resolves nothing.
        centres = {o.id: o.workspace_cm for o in (self._last_all_objects or self._last_objects)}
        return ScoringView(internal_masks={k: dict(v) for k, v in self._last_masks.items()},
                           oracle_seg=oracle_seg, sim_body_centres={}, track_centres=centres)


# --------------------------------------------------------------------------
# Scoring-side association (§7.3/#221)
# --------------------------------------------------------------------------

def associate_tracks_to_bodies(view: ScoringView) -> AssociationResult:
    """Resolve S# tracks to sim bodies by mask IoU, then centre fallback.

    Occluded/stale tracks (no fresh mask) are unresolved by construction.
    One-to-one greedy by descending IoU, then ascending centre distance.
    """
    bodies = sorted(view.sim_body_centres)
    seg_by_view = {name: np.asarray(seg) for name, seg in view.oracle_seg.items()}
    body_masks: dict[tuple[int, str], np.ndarray] = {}
    for name, seg in seg_by_view.items():
        instances = seg & ((1 << 24) - 1)
        for body in bodies:
            body_masks[(body, name)] = instances == body

    def iou_score(track_id, body):
        total_w, weighted = 0.0, 0.0
        for view_name, mask in view.internal_masks.get(track_id, {}).items():
            bm = body_masks.get((body, view_name))
            if bm is None or not bm.any():
                continue
            track_mask = np.asarray(mask, dtype=bool)
            union = int((track_mask | bm).sum())
            if union == 0:
                continue
            iou = int((track_mask & bm).sum()) / union
            weight = int(bm.sum())
            weighted += iou * weight
            total_w += weight
        return weighted / total_w if total_w else 0.0

    entries: dict[str, AssociationEntry] = {}
    iou_pairs = []  # (iou, -centre_dist, track, body, margin)
    for track_id in sorted(view.track_centres):
        if not view.internal_masks.get(track_id):
            entries[track_id] = AssociationEntry(track_id, None, "unresolved", 0.0, 0.0, "occluded-or-no-mask")
            continue
        scores = sorted(((iou_score(track_id, b), b) for b in bodies), reverse=True)
        if not scores:
            entries[track_id] = AssociationEntry(track_id, None, "unresolved", 0.0, 0.0, "no-bodies")
            continue
        best_iou, best_body = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        margin = best_iou - second
        if best_iou >= PERCEPTION_ASSOC_MIN_IOU and margin >= PERCEPTION_ASSOC_MIN_MARGIN:
            cdist = math.dist(view.track_centres[track_id], view.sim_body_centres[best_body])
            iou_pairs.append((-best_iou, cdist, track_id, best_body, margin))
    assigned_bodies: set[int] = set()
    for neg_iou, _cd, track_id, body, margin in sorted(iou_pairs):
        if body in assigned_bodies or track_id in entries:
            continue
        entries[track_id] = AssociationEntry(track_id, body, "mask_iou", -neg_iou, margin)
        assigned_bodies.add(body)
    # Centre fallback for still-unresolved visible tracks.
    for track_id in sorted(view.track_centres):
        if track_id in entries and entries[track_id].body_id is not None:
            continue
        if not view.internal_masks.get(track_id):
            continue
        centre = view.track_centres[track_id]
        ranked = sorted((math.dist(centre, view.sim_body_centres[b]), b)
                        for b in bodies if b not in assigned_bodies)
        if len(ranked) >= 1 and ranked[0][0] <= PERCEPTION_ASSOC_CENTRE_MAX_CM:
            second_d = ranked[1][0] if len(ranked) > 1 else float("inf")
            if second_d - ranked[0][0] >= PERCEPTION_ASSOC_CENTRE_MARGIN_CM:
                entries[track_id] = AssociationEntry(track_id, ranked[0][1], "centre",
                                                     ranked[0][0], second_d - ranked[0][0])
                assigned_bodies.add(ranked[0][1])
                continue
        if track_id not in entries:
            entries[track_id] = AssociationEntry(track_id, None, "unresolved", 0.0, 0.0,
                                                 "below-iou-threshold-and-centre-fallback-failed")
    return AssociationResult(tuple(entries[t] for t in sorted(view.track_centres)))


# --------------------------------------------------------------------------
# Spike metrics (§9 gate computations, synthetic-fixture friendly)
# --------------------------------------------------------------------------

def spike_metrics(gt_centres, est_centres, *, gt_heights=None, est_heights=None,
                  match_radius_cm=2.5) -> dict:
    """Greedy nearest matching of estimates to GT centres + error summaries."""
    pairs = []
    for gi, g in enumerate(gt_centres):
        for ei, e in enumerate(est_centres):
            d = math.dist(tuple(g), tuple(e))
            if d <= match_radius_cm:
                pairs.append((d, gi, ei))
    used_g, used_e, matched = set(), set(), []
    for d, gi, ei in sorted(pairs):
        if gi not in used_g and ei not in used_e:
            used_g.add(gi); used_e.add(ei); matched.append((gi, ei, d))
    centre_errs = [d for _gi, _ei, d in matched]
    height_errs = []
    if gt_heights and est_heights:
        for gi, ei, _d in matched:
            if gi < len(gt_heights) and ei < len(est_heights) \
                    and gt_heights[gi] is not None and est_heights[ei] is not None:
                height_errs.append(abs(float(gt_heights[gi]) - float(est_heights[ei])))

    def _stat(values, fn):
        return float(fn(values)) if values else None

    return {
        "recall": len(matched) / len(gt_centres) if gt_centres else 0.0,
        "precision": len(matched) / len(est_centres) if est_centres else 0.0,
        "matched": len(matched),
        "centre_median_cm": _stat(centre_errs, np.median),
        "centre_p90_cm": _stat(centre_errs, lambda v: np.percentile(v, 90)),
        "height_median_cm": _stat(height_errs, np.median),
        "height_p90_cm": _stat(height_errs, lambda v: np.percentile(v, 90)),
    }


# §9 spike-gate rows (#259): each row reads its OWN metric key (catalog and
# probe recall are distinct slices, never one number passing both). Legacy
# single-key `recall` from spike_metrics feeds ONLY the catalog row.
_SPIKE_GATES = (
    ("recall_catalog", "recall_catalog", 0.90, True),
    ("recall_probe", "recall_probe", 0.80, True),
    ("precision", "precision", 0.85, True),
    ("centre_median", "centre_median_cm", 1.0, False),
    ("centre_p90", "centre_p90_cm", 2.5, False),
    ("height_median", "height_median_cm", 0.7, False),
    ("height_p90_clean", "height_p90_cm", 1.5, False),
    ("height_p90_noise_sigma1", "height_noise_p90_cm", 2.5, False),
    ("identity_switches_max", "identity_switches_max", 2.0, False),
    ("resolver_correct_rate", "resolver_correct_rate", 0.90, True),
    ("latency_p95_s", "latency_p95_s", 2.0, False),
    ("peak_vram_gib", "peak_vram_gib", 12.0, False),
)


def spike_gate_report(metrics: dict) -> dict:
    """§9 numeric threshold table (#259): every row always present.

    A row passes iff its own metric key is present, measured, and in bound;
    missing keys report ``measured: False`` (never silently omitted, never
    borrowed from a sibling slice). ``recall`` (legacy spike_metrics key)
    maps to the catalog row only.
    """
    resolved = dict(metrics)
    if "recall_catalog" not in resolved and "recall" in resolved:
        resolved["recall_catalog"] = resolved["recall"]
    report = {}
    for row, key, threshold, at_least in _SPIKE_GATES:
        if key not in resolved or resolved[key] is None:
            report[row] = {"value": None, "threshold": threshold, "pass": False, "measured": False}
            continue
        value = float(resolved[key])
        ok = value >= threshold if at_least else value <= threshold
        report[row] = {"value": value, "threshold": threshold, "pass": bool(ok), "measured": True}
    return report
