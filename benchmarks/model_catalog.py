"""OpenCode Go catalog discovery for live RoboArm evaluation.

The catalog is fetched without authentication because the public endpoint lists
public model metadata. Model calls still use the locally configured Go key.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import urllib.request
import warnings


CATALOG_URL = "https://opencode.ai/inference/go/v1/models"


@dataclass(frozen=True)
class ModelCandidate:
    model_id: str
    name: str
    input_modalities: tuple[str, ...]
    structured_output: bool
    input_price: float
    output_price: float

    @property
    def supports_image(self) -> bool:
        return any(item == "image" or item.startswith("image/") for item in self.input_modalities)


def parse_catalog(payload) -> tuple[ModelCandidate, ...]:
    """Parse a catalog payload defensively.

    Malformed entries are skipped (valid siblings are kept) and one summary
    warning reports the skip count; policy filters (non-chat, deprecated,
    paid, no text modality) skip uncounted, exactly as before.
    """
    skipped = 0

    def warn() -> None:
        if skipped:
            warnings.warn(
                f"skipped {skipped} malformed catalog entr{'y' if skipped == 1 else 'ies'}",
                UserWarning, stacklevel=3,
            )

    if not isinstance(payload, Mapping):
        skipped = 1
        warn()
        return ()
    data = payload.get("data", ())
    if not isinstance(data, (list, tuple)):
        skipped = 1
        warn()
        return ()

    candidates = []
    for item in data:
        if not isinstance(item, Mapping):
            skipped += 1
            continue
        # Policy filters first (Mapping.get only, cannot crash): uncounted.
        if item.get("type") != "chat":
            continue
        if str(item.get("status", "")).lower() in {"deprecated", "retired", "disabled"}:
            continue
        # Shape-validate every dereferenced nested field; any deviation is a
        # counted malformed skip and must not affect valid siblings.
        cost = item.get("cost", {})
        if not isinstance(cost, Mapping):
            skipped += 1
            continue
        cost_text = cost.get("text", {})
        if not isinstance(cost_text, Mapping):
            skipped += 1
            continue
        cost_input = cost_text.get("input", {})
        cost_output = cost_text.get("output", {})
        if not isinstance(cost_input, Mapping) or not isinstance(cost_output, Mapping):
            skipped += 1
            continue
        input_price = cost_input.get("price")
        output_price = cost_output.get("price")
        if any(price is not None and (isinstance(price, bool) or not isinstance(price, (int, float)))
               for price in (input_price, output_price)):
            skipped += 1
            continue
        modalities_obj = item.get("modalities", {})
        if not isinstance(modalities_obj, Mapping):
            skipped += 1
            continue
        modalities_input = modalities_obj.get("input", ())
        if not isinstance(modalities_input, (list, tuple)) or not all(
                isinstance(value, str) for value in modalities_input):
            skipped += 1
            continue
        modalities = tuple(modalities_input)
        capabilities = item.get("capabilities", {})
        if not isinstance(capabilities, Mapping):
            skipped += 1
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id:
            skipped += 1
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            name = model_id
        if input_price != 0 or output_price != 0 or "text" not in modalities:
            continue
        candidates.append(ModelCandidate(
            model_id=model_id,
            name=name,
            input_modalities=modalities,
            structured_output=bool(capabilities.get("structured_output", False)),
            input_price=float(input_price),
            output_price=float(output_price),
        ))
    warn()
    return tuple(sorted(candidates, key=lambda candidate: candidate.model_id))


def discover_free_models(*, timeout_seconds: float = 15.0) -> tuple[ModelCandidate, ...]:
    request = urllib.request.Request(CATALOG_URL, headers={"User-Agent": "roboarm-eval/1.0"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return parse_catalog(json.loads(response.read()))
