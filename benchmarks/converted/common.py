"""Small helpers shared by RoboArm-translated benchmark probes."""
from __future__ import annotations

import json
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable, Mapping

from benchmarks.live_evaluation import IMAGE_INPUT_MODALITY
from benchmarks.model_catalog import discover_free_models
from roboarm.settings import MODEL, supports_image


def write_golden_sidecars(report: Any, golden_for_episode: Callable[[Any], Mapping[str, Any]]) -> None:
    """Persist each translated case's expected RoboArm outcome beside artifacts."""
    for episode in report.episodes:
        golden = dict(golden_for_episode(episode))
        Path(episode.artifact_dir, "golden.json").write_text(
            json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def validate_image_model(model_id: str, *, discover=None) -> str:
    """Return the canonical image modality label for a verified image-capable model.

    Raises ValueError for text-only, unknown, or unverifiable models.
    `discover` defaults to benchmarks.model_catalog.discover_free_models
    (looked up at call time so tests can patch common.discover_free_models).
    """
    if model_id == MODEL:
        if supports_image(MODEL):
            return IMAGE_INPUT_MODALITY
        raise ValueError(
            f"model {model_id!r} is text-only; image input is required for VLA evaluation")
    discover_models = discover if discover is not None else discover_free_models
    try:
        discovered = discover_models()
    except (OSError, ValueError, HTTPException) as exc:
        raise ValueError(
            f"model {model_id!r} cannot be verified: live catalog unavailable "
            f"({type(exc).__name__}: {exc}); use the configured default {MODEL!r} "
            "or retry when the catalog is reachable") from exc
    by_id = {candidate.model_id: candidate for candidate in discovered}
    candidate = by_id.get(model_id)
    if candidate is None:
        raise ValueError(
            f"model {model_id!r} is not a current free model and is not the configured "
            f"default {MODEL!r}; use the configured default or a free catalog vision model")
    if not candidate.supports_image:
        raise ValueError(
            f"model {model_id!r} is text-only; image input is required for VLA evaluation")
    return IMAGE_INPUT_MODALITY
