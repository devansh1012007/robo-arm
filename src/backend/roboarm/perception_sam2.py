"""Optional SAM 2.1 RGB segmentation backend (``requirements-sam2.txt``).

Replaces simulator segmentation ground truth (``coded_handle`` renderer
passes) with RGB mask proposals from Meta's SAM 2.1: the automatic mask
generator proposes instances from pixels alone, this module rasterises them
into a label image, and the existing metric-depth unprojection in
``roboarm.perception`` turns each mask into an ``ObjectEstimate``. Simulator
coordinates are never read here — they remain only the offline scoring
oracle (``roboarm.verification`` / tests).

Lazy by construction, mirroring ``GroundingDinoProvider``: importing this
module never imports torch or sam2, and the default suite/CI need neither.
Missing stack or checkpoint raises an informative ``RuntimeError`` naming
``requirements-sam2.txt`` and the checkpoint download.

Checkpoint: set ``ROBOARM_SAM2_CHECKPOINT`` or place
``sam2.1_hiera_<size>.pt`` under ``.cache/sam2/`` in the repo root
(both git-ignored). Default size is ``small`` (CPU-viable on this host).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

CHECKPOINT_ENV = "ROBOARM_SAM2_CHECKPOINT"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CACHE_DIR = _REPO_ROOT / ".cache" / "sam2"
_DOWNLOAD_HINT = (
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
    "sam2.1_hiera_small.pt"
)

MODEL_CONFIGS = {
    # (checkpoint filename, Hydra config) per SAM 2.1 release assets.
    "tiny": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    "small": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "base_plus": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "large": ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
}


@dataclass(frozen=True)
class SamMask:
    """One SAM 2.1 proposal: boolean mask at frame resolution plus its score."""

    mask: np.ndarray
    score: float = 1.0
    area: int = 0

    @property
    def bbox_px(self):
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _model_config(model_size: str) -> tuple[str, str]:
    if model_size not in MODEL_CONFIGS:
        raise ValueError(
            f"unknown SAM 2.1 model_size {model_size!r}; "
            f"expected one of: {', '.join(sorted(MODEL_CONFIGS))}"
        )
    return MODEL_CONFIGS[model_size]


def _validate_rgb(rgb) -> np.ndarray:
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"rgb frame must be non-empty HxWx3 (or HxWx4), got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"rgb frame must have dtype uint8, got {image.dtype}")
    return image


def find_checkpoint(explicit=None, *, model_size="small") -> Path:
    """Resolve the SAM 2.1 checkpoint path (explicit > env > repo cache)."""
    filename, _ = _model_config(model_size)
    if explicit:
        return Path(explicit).expanduser()
    env_value = os.environ.get(CHECKPOINT_ENV, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return _DEFAULT_CACHE_DIR / filename


def _coerce_mask(item, shape) -> SamMask:
    """Normalise a SAM generator dict (or SamMask-like object) to SamMask."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"target mask shape must be positive (H, W), got {shape!r}")
    if isinstance(item, dict):
        mask = np.asarray(item["segmentation"]).astype(bool)
        score = float(item.get("predicted_iou", item.get("score", 1.0)))
        area = item.get("area")
    else:
        mask = np.asarray(item.mask).astype(bool)
        score = float(getattr(item, "score", 1.0))
        area = getattr(item, "area", None)
    if mask.ndim != 2 or mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError(f"SAM mask must be a non-empty 2D array, got shape {mask.shape}")
    resized = False
    if mask.shape != shape:
        # Nearest-neighbour resize via index sampling (generator already
        # returns frame-sized masks; this only guards mismatched inputs).
        rows = (np.arange(shape[0]) * mask.shape[0] // shape[0]).astype(int)
        cols = (np.arange(shape[1]) * mask.shape[1] // shape[1]).astype(int)
        mask = mask[np.ix_(rows, cols)]
        resized = True
    computed_area = int(mask.sum()) if (resized or area is None) else int(area)
    return SamMask(mask=mask, score=score, area=computed_area)


class Sam2Segmenter:
    """SAM 2.1 automatic mask generation over RGB frames (lazy real stack)."""

    def __init__(self, checkpoint=None, *, model_size="small", device="cpu",
                 points_per_side=32, pred_iou_thresh=0.86,
                 stability_score_thresh=0.92, min_mask_region_area=0,
                 min_area_px=100):
        self.checkpoint = find_checkpoint(checkpoint, model_size=model_size)
        self.model_size = model_size
        self.device = device
        self.points_per_side = points_per_side
        self.pred_iou_thresh = pred_iou_thresh
        self.stability_score_thresh = stability_score_thresh
        self.min_mask_region_area = min_mask_region_area
        self.min_area_px = int(min_area_px)
        self._generator = None

    def _load(self):
        if self._generator is not None:
            return
        if not self.checkpoint.is_file():
            raise RuntimeError(
                "SAM 2.1 checkpoint not found at "
                f"{self.checkpoint}; download it (e.g. {_DOWNLOAD_HINT}) "
                f"or set {CHECKPOINT_ENV}, and install the optional stack "
                "with `pip install -r requirements-sam2.txt`")
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2
        except ImportError as exc:
            raise RuntimeError(
                "SAM 2.1 segmentation needs the optional stack: "
                "pip install -r requirements-sam2.txt "
                f"(missing: {exc.name})") from exc
        _, config = _model_config(self.model_size)
        model = build_sam2(config, str(self.checkpoint), device=self.device)
        # sam2 1.1: the automatic generator takes the SAM2Base model itself
        # (it builds its SAM2ImagePredictor internally), not a predictor.
        self._generator = SAM2AutomaticMaskGenerator(
            model,
            points_per_side=self.points_per_side,
            pred_iou_thresh=self.pred_iou_thresh,
            stability_score_thresh=self.stability_score_thresh,
            min_mask_region_area=self.min_mask_region_area,
        )

    def segment(self, rgb) -> tuple[SamMask, ...]:
        """Automatic RGB mask proposals for one HxWx3 (or HxWx4) uint8 frame."""
        image = _validate_rgb(rgb)
        self._load()
        raw = self._generator.generate(np.ascontiguousarray(image[:, :, :3]))
        masks = [_coerce_mask(item, image.shape[:2]) for item in raw]
        kept = [m for m in masks if m.area >= self.min_area_px and m.mask.any()]
        kept.sort(key=lambda m: m.score, reverse=True)
        return tuple(kept)

    def label_image(self, rgb):
        """Rasterise proposals into an int32 label image (-1 = background).

        Painted highest-score first on unpainted pixels only, so overlaps
        belong to the most confident mask. Ids are 1..N proposal indices.
        """
        image = _validate_rgb(rgb)
        masks = tuple(sorted(
            (_coerce_mask(m, image.shape[:2]) for m in self.segment(image)),
            key=lambda m: m.score,
            reverse=True,
        ))
        labels = np.full(image.shape[:2], -1, dtype=np.int32)
        for index, proposal in enumerate(masks, start=1):
            region = proposal.mask & (labels < 0)
            labels[region] = index
        return labels, masks


def apply_sam2(frame, segmenter=None, *, checkpoint=None, model_size="small",
               device="cpu", min_area_px=100):
    """Return a copy of ``frame`` segmented by SAM 2.1 instead of the simulator.

    The returned frame's ``segmentation_ids`` are SAM proposal labels and its
    camera scheme is ``"sam2"``, so ``roboarm.perception.perceive`` estimates
    objects from RGB masks + metric depth with no simulator segmentation.
    Auxiliary (wrist) frames are segmented the same way. Any object with a
    ``segment(rgb)`` method returning SamMask/dict proposals can be injected
    (tests use fakes; production uses :class:`Sam2Segmenter`).
    """
    seg = segmenter
    if seg is None:
        seg = Sam2Segmenter(checkpoint, model_size=model_size, device=device,
                            min_area_px=min_area_px)

    def _converted(item):
        labels, _masks = _label_image_for(seg, np.asarray(item.rgb))
        camera = replace(item.camera, segmentation_scheme="sam2",
                         instance_colors=())
        return replace(item, segmentation_ids=labels, camera=camera)

    converted = _converted(frame)
    aux = tuple(_converted(a) for a in (getattr(frame, "auxiliary_frames", ()) or ()))
    return replace(converted, auxiliary_frames=aux)


def _label_image_for(segmenter, rgb):
    """Label image from any segmenter exposing segment() (or label_image())."""
    image = _validate_rgb(rgb)
    if hasattr(segmenter, "label_image"):
        return segmenter.label_image(image)
    masks = tuple(sorted(
        (_coerce_mask(m, image.shape[:2]) for m in segmenter.segment(image)),
        key=lambda m: m.score,
        reverse=True,
    ))
    labels = np.full(image.shape[:2], -1, dtype=np.int32)
    for index, proposal in enumerate(masks, start=1):
        labels[proposal.mask & (labels < 0)] = index
    return labels, masks
