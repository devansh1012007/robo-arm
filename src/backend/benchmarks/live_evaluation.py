"""Artifact recorder and paired-run orchestration for live RoboArm episodes.

The runner deliberately accepts an episode callback rather than owning the
model/simulator loop. The callback protocol is documented in
``run_live_matrix`` and can be implemented by ``roboarm.harness.run_episode``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import platform
import math
import subprocess
import sys
import time
import uuid
from http.client import HTTPException
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import urlparse

import numpy as np

from roboarm.backends import package_version, resolve_sim_backend, simulator_metadata
from roboarm.intent import PROMPT_VERSION
from roboarm.run_logging.chat_history import (
    reasoning_format,
    reasoning_present,
    reasoning_readable,
)
from roboarm.run_logging.sanitize import redact_text, sanitize
from roboarm.settings import (
    BASE_URL,
    MODEL,
    MODEL_INPUT_MODALITIES,
    MODEL_INPUT_PRICE,
    MODEL_NAME,
    MODEL_OUTPUT_PRICE,
    MODEL_STRUCTURED_OUTPUT,
    REQUIRE_IMAGE_INPUT,
    SIM_BACKENDS,
    SIM_BACKEND_DEFAULT,
    SIM_BACKEND_ENV,
    model_request_policy,
)

IMAGE_INPUT_MODALITY = "rgb+sensor_summary"
TEXT_INPUT_MODALITIES = frozenset({"text", "sensor_summary_only"})
_KNOWN_INPUT_MODALITIES = TEXT_INPUT_MODALITIES | {IMAGE_INPUT_MODALITY}


def _json_default(value: Any) -> Any:
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any, *, fsync: bool = False) -> None:
    text = json.dumps(sanitize(value), indent=2, sort_keys=True, default=_json_default, allow_nan=False) + "\n"
    with path.open("w", encoding="utf-8") as stream:
        stream.write(text)
        if fsync:
            # Flush + fsync before close so the bytes are durable before
            # any atomic rename onto the destination (#170.1).
            stream.flush()
            os.fsync(stream.fileno())


def _fsync_directory(directory: Path) -> None:
    """Best-effort fsync of a directory so a rename inside it survives power loss (#170.1, #200).

    Some platforms/filesystems reject directory fsync; that must never fail
    an otherwise successful run whose ``summary.json`` was already written
    correctly (mirrors the G5 ``_sync_events`` best-effort precedent). The
    temp-file fsync in ``_write_json`` stays strict — durability of the
    bytes is the contract; the directory entry is best-effort metadata.
    """
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _git_revision() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _safe_component(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    return cleaned.strip(".")[:96] or "unnamed"


def _termination_category(error: str | None, success: bool, *, outcome_kind=None, attempt_outcome=None) -> str:
    if success:
        return "verified_success"
    if outcome_kind == "max_turns_exhausted":
        return "action_budget_exhausted"
    if outcome_kind == "timeout":
        return "inference_timeout"
    if outcome_kind in ("transport_error", "http_error"):
        return "provider_transport_error"
    if attempt_outcome == "timeout":
        return "inference_timeout"
    if attempt_outcome in ("transport_error", "http_error"):
        return "provider_transport_error"
    text = (error or "").lower()
    # F1: budget prefix first, before any feedback term in a trailing
    # "; last rejected decision: ..." tail. Strip leading "<type>: "
    # prefixes (the live runner prepends "RuntimeError: "; #129: repeat
    # so a doubly-prefixed budget string still reaches this check).
    stripped = text
    while True:
        prefix, separator, remainder = stripped.partition(": ")
        if separator and prefix and " " not in prefix \
                and all(char.isalnum() or char == "_" for char in prefix):
            stripped = remainder
        else:
            break
    if stripped.startswith("model did not complete within"):
        return "action_budget_exhausted"
    # Check explicit feedback branches before generic timeout/transport tokens so
    # mixed messages like "completion claim rejected: placement timeout" or
    # "InvalidModelActionError: invalid JSON (http error 500)" classify accurately.
    if "invalid action" in text or "invalid json" in text:
        return "invalid_model_action"
    if "completion claim" in text:
        return "verification_failure"
    # F2: strip the budget parenthetical, then verb/transport terms. The
    # parenthetical embeds "per-attempt timeout ..." for every exhausted
    # request, so strip it before matching. Ordering (#129): the
    # "timed out" verb phrase (the intent producer's timeout verb) wins
    # first; transport tokens next, so a mixed custom string such as an
    # HTTP 400 message with "gateway timeout exceeded" body text, or a
    # gaierror detail mentioning "timeout", classifies as transport; a
    # bare "timeout" word counts as inference_timeout only when no
    # transport signal is present.
    without_parenthetical = text
    start = text.find("(per-attempt timeout")
    if start >= 0:
        end = text.find(")", start)
        if end >= 0:
            without_parenthetical = text[:start] + text[end + 1:]
    if "timed out" in without_parenthetical:
        return "inference_timeout"
    transport_tokens = (
        "http ", "urlopen", "connection", "gaierror", "name or service not known",
        "nodename nor servname", "temporary failure in name resolution",
        "connection reset", "broken pipe", "[errno",
    )
    if "transport_error" in without_parenthetical or any(token in without_parenthetical for token in transport_tokens):
        return "provider_transport_error"
    if "timeout" in without_parenthetical:
        return "inference_timeout"
    if "max_turns" in text:
        return "action_budget_exhausted"
    # F3: explicit feedback branches run before bare "grasp" so messages like
    # "invalid action: grasp ..." or "completion claim ... grasp ..." classify
    # accurately rather than falling into simulator_action_failure.
    if "invalid action" in text or "invalid json" in text or "json object" in text or "expecting value" in text:
        return "invalid_model_action"
    if "completion claim" in text or "verification" in text or "placement" in text:
        return "verification_failure"
    if "move failed" in text or "grasp" in text or "simulator" in text:
        return "simulator_action_failure"
    return "episode_error"


def _read_outcome_kind(exc: BaseException) -> tuple[str | None, BaseException | None]:
    """Structured ``outcome_kind`` on ``exc`` plus any property failure.

    Guarded (#169/#128): a raising ``outcome_kind`` property must not mask
    the terminal exception or drop the episode being recorded. An ordinary
    ``Exception`` from the property degrades to the string fallback
    (#169). A ``BaseException`` failure (``KeyboardInterrupt`` /
    ``SystemExit`` / custom subclass) is returned as ``pending`` rather
    than swallowed: callers classify via the string fallback, record the
    episode, then re-raise — the original terminal exception on the
    ``BaseException`` path, or ``pending`` on the ``Exception`` path — so
    an interrupt is never converted into a tolerated episode failure.
    """
    try:
        raw_outcome_kind = getattr(exc, "outcome_kind", None)
    except Exception:
        return None, None
    except BaseException as property_exc:
        return None, property_exc
    if not isinstance(raw_outcome_kind, str):
        return None, None
    return raw_outcome_kind, None


def _observation_summary(observation: Any) -> dict[str, Any]:
    frame = observation.frame
    cam = frame.camera

    def camera_details(info: Any) -> dict[str, Any]:
        return {
            "width": info.width,
            "height": info.height,
            "near_m": info.near_m,
            "far_m": info.far_m,
            "eye_m": info.eye_m,
            "target_m": info.target_m,
            "view_matrix": info.view_matrix,
            "projection_matrix": info.projection_matrix,
            "fov_deg": info.fov_deg,
            "table_z_m": info.table_z_m,
            "workspace_origin_m": info.workspace_origin_m,
        }

    return {
        "frame_id": frame.frame_id,
        "captured_at": frame.captured_at,
        "camera": camera_details(cam),
        "auxiliary_cameras": [
            {
                "frame_id": auxiliary.frame_id,
                "captured_at": auxiliary.captured_at,
                "camera": camera_details(auxiliary.camera),
            }
            for auxiliary in getattr(frame, "auxiliary_frames", ()) or ()
        ],
        "objects": [asdict(item) for item in observation.objects],
    }


class EpisodeArtifacts:
    """Writes observation, model, simulator, and terminal events for one run."""

    def __init__(self, directory: Path, manifest: Mapping[str, Any]):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=False)
        self.events_path = self.directory / "events.jsonl"
        self.manifest = sanitize(dict(manifest))
        _write_json(self.directory / "manifest.json", self.manifest)
        self._event_count = 0
        self._frame_turn: dict[int, int] = {}
        self.model_requests = 0
        self.request_retries = 0
        self.accepted_actions = 0
        self.last_attempt_outcome: str | None = None

    def _append_event(self, kind: str, turn: int | None, payload: Mapping[str, Any]) -> None:
        event = {"event_index": self._event_count, "kind": kind, "turn": turn,
                 "recorded_at_utc": datetime.now(timezone.utc).isoformat(), **dict(payload)}
        self._event_count += 1
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sanitize(event), sort_keys=True, default=_json_default, allow_nan=False) + "\n")

    def record_observation(self, turn: int, observation: Any, *, stage: str = "pre_action") -> Path:
        """Save the exact RGB/depth/segmentation buffers and metadata."""
        frame = observation.frame
        self._frame_turn[frame.frame_id] = turn
        stem = f"turn-{turn:03d}-{_safe_component(stage)}"
        sensor_path = self.directory / f"{stem}.npz"
        sensor_arrays = {
            "rgb": np.asarray(frame.rgb, dtype=np.uint8),
            "depth_m": np.asarray(frame.depth_m, dtype=np.float32),
            "segmentation_ids": np.asarray(frame.segmentation_ids, dtype=np.int32),
        }
        for index, auxiliary in enumerate(getattr(frame, "auxiliary_frames", ()) or ()):
            prefix = f"auxiliary_{index}"
            sensor_arrays[f"{prefix}_rgb"] = np.asarray(auxiliary.rgb, dtype=np.uint8)
            sensor_arrays[f"{prefix}_depth_m"] = np.asarray(auxiliary.depth_m, dtype=np.float32)
            sensor_arrays[f"{prefix}_segmentation_ids"] = np.asarray(auxiliary.segmentation_ids, dtype=np.int32)
        np.savez_compressed(sensor_path, **sensor_arrays)
        summary_path = self.directory / f"{stem}.json"
        summary = _observation_summary(observation)
        _write_json(summary_path, summary)
        self._append_event("observation", turn, {"stage": stage, "frame_id": frame.frame_id,
                                                   "sensor_file": sensor_path.name,
                                                   "summary_file": summary_path.name})
        return sensor_path

    def record_model_event(self, turn: int | None, event: Mapping[str, Any]) -> None:
        """Save model telemetry with credential material redacted; never raises
        for credential-shaped content (issue #58: ``_append_event`` sanitizes
        the assembled event, so secret-keyed values persist only as
        ``[REDACTED]`` and counters below read the original event).

        Reasoning labelling (issue #34): every recorded event carries
        ``reasoning_present``/``reasoning_format``/``reasoning_readable`` derived
        from the raw ``response_message`` via the run-logging chat-history
        helpers -- the same names/semantics as run-logging chat + event rows --
        before ``_append_event`` sanitizes the payload (labels included). The
        reasoning payload itself is not replaced by a reference (single copy
        in this artifact layout); only its classification is added.
        ``reasoning_present`` mirrors chat/session exactly (#139): the trace
        ``reasoning_present`` flag OR the message-derived label; the
        ``response_reasoning_present`` spelling is not consulted.
        """
        self.model_requests += 1
        self.request_retries += max(0, int(event.get("retry_count", max(0, int(event.get("attempts", 1)) - 1))))
        attempt_records = event.get("attempt_records")
        if isinstance(attempt_records, (list, tuple)) and attempt_records:
            last_record = attempt_records[-1]
            if isinstance(last_record, Mapping):
                retained_outcome = last_record.get("outcome")
                if isinstance(retained_outcome, str):
                    self.last_attempt_outcome = retained_outcome
        payload = dict(event)
        response_message = event.get("response_message")
        payload["reasoning_present"] = bool(
            event.get("reasoning_present")
        ) or reasoning_present(response_message)
        payload["reasoning_format"] = reasoning_format(response_message)
        payload["reasoning_readable"] = reasoning_readable(response_message)
        self._append_event("model_request", turn, payload)

    def on_request(self, event: Mapping[str, Any]) -> None:
        """Callback adapter for CLI request events, which carry ``frame_id``."""
        frame_id = event.get("frame_id")
        turn = self._frame_turn.get(frame_id) if isinstance(frame_id, int) else None
        self.record_model_event(turn, event)

    def record_action_event(self, turn: int, event: Mapping[str, Any]) -> None:
        if event.get("accepted"):
            self.accepted_actions += 1
        self._append_event("action_result", turn, event)

    def on_action_result(self, turn: int, action: Any, result: Any) -> None:
        """Callback adapter for ``roboarm.harness.run_episode`` events."""
        self.record_action_event(turn, {
            "action": action,
            "accepted": result.accepted,
            "detail": result.detail,
        })

    def record_simulator_metadata(self, outcome: Mapping[str, Any]) -> dict[str, str]:
        """Reconcile manifest simulator fields with live metadata reported in ``outcome``."""
        source: Mapping[str, Any] = (
            outcome["simulator"]
            if isinstance(outcome.get("simulator"), Mapping)
            else outcome
        )
        updates: dict[str, str] = {}
        for key in ("sim_backend", "physics_engine", "simulator_version"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                normalized = value.strip()
                if self.manifest.get(key) != normalized:
                    self.manifest[key] = normalized
                    updates[key] = normalized
        if updates:
            _write_json(self.directory / "manifest.json", self.manifest)
        return updates

    def finish(self, *, success: bool, outcome: Mapping[str, Any] | Any,
               error: str | None = None, wall_seconds: float | None = None) -> None:
        summary = {
            "success": bool(success), "error": error, "outcome": outcome,
            "wall_seconds": wall_seconds, "model_requests": self.model_requests,
            "request_retries": self.request_retries, "accepted_actions": self.accepted_actions,
        }
        _write_json(self.directory / "result.json", summary)
        self._append_event("episode_end", None, summary)


@dataclass(frozen=True)
class LiveEpisodeResult:
    model: str
    model_id: str
    scenario: str
    seed: int
    modality: str
    success: bool
    artifact_dir: str
    error: str | None
    wall_seconds: float
    model_requests: int = 0
    request_retries: int = 0
    accepted_actions: int = 0
    final_distance_cm: float | None = None
    termination: str | None = None


@dataclass(frozen=True)
class LiveMatrixReport:
    run_id: str
    episodes: tuple[LiveEpisodeResult, ...]

    @property
    def success_rate_by_model(self) -> dict[str, float]:
        result = {}
        for model in sorted({item.model for item in self.episodes}):
            rows = [item for item in self.episodes if item.model == model]
            result[model] = sum(item.success for item in rows) / len(rows)
        return result

    @property
    def metrics_by_model_scenario(self) -> dict[str, dict[str, dict[str, float | int]]]:
        result: dict[str, dict[str, dict[str, float | int]]] = {}
        for model in sorted({item.model for item in self.episodes}):
            result[model] = {}
            for scenario in sorted({item.scenario for item in self.episodes if item.model == model}):
                rows = [item for item in self.episodes if item.model == model and item.scenario == scenario]
                successes = sum(item.success for item in rows)
                n = len(rows)
                p = successes / n
                z = 1.96
                denominator = 1 + z * z / n
                center = (p + z * z / (2 * n)) / denominator
                half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
                result[model][scenario] = {
                    "episodes": n,
                    "successes": successes,
                    "success_rate": p,
                    "wilson_95_low": max(0.0, center - half_width),
                    "wilson_95_high": min(1.0, center + half_width),
                    "mean_wall_seconds": sum(row.wall_seconds for row in rows) / n,
                    "model_requests": sum(row.model_requests for row in rows),
                    "request_retries": sum(row.request_retries for row in rows),
                    "accepted_actions": sum(row.accepted_actions for row in rows),
                }
        return result


def _summary_payload(run_id, models, scenarios, seeds, results, *, complete, interrupted_by):
    """Build the ``(report, payload)`` pair for ``summary.json`` from episodes so far."""
    report = LiveMatrixReport(run_id, tuple(results))
    return report, {
        "run_id": run_id,
        "models": models,
        "scenarios": scenarios,
        "seeds": seeds,
        "episode_count": len(results),
        "success_rate_by_model": report.success_rate_by_model,
        "metrics_by_model_scenario": report.metrics_by_model_scenario,
        "episodes": report.episodes,
        "complete": complete,
        "interrupted_by": interrupted_by,
    }


def _write_summary(run_dir: Path, payload) -> None:
    """Write ``summary.json`` atomically and durably (#170.1).

    The temp file is flushed and fsynced before the same-directory
    rename, and the directory is fsynced after it, so the renamed
    summary survives a power loss as well as a process crash.
    """
    tmp_path = run_dir / "summary.json.tmp"
    _write_json(tmp_path, payload, fsync=True)
    tmp_path.replace(run_dir / "summary.json")
    _fsync_directory(run_dir)


def run_live_matrix(
    *,
    models: Iterable[str],
    scenarios: Iterable[str],
    seeds: Iterable[int],
    artifact_root: str | Path,
    episode_runner: Callable[..., Any] | None = None,
    task_factory: Callable[[str, int], str],
    modality_by_model: Mapping[str, str],
    structured_output_by_model: Mapping[str, bool] | None = None,
    variation_cm: float = 0.0,
    max_turns: int = 12,
    endpoint: str = BASE_URL,
    model_ids_by_label: Mapping[str, str] | None = None,
    continue_after_error: bool = True,
    sim_backend: str | None = None,
    coppelia_settings=None,
) -> LiveMatrixReport:
    """Run paired model/scenario/seed episodes and preserve every artifact.

    ``episode_runner`` callback contract::

        episode_runner(*, model_id, task, scenario, seed, variation_cm,
                       max_turns, include_image, structured_output, session_id,
                       on_observation, on_request, on_action_result,
                       sim_backend)

    It returns a mapping/dataclass with ``success`` and optional outcome data.
    The same scenario, seed, variation, and task are passed to every model.
    ``task_factory`` is called exactly once per (scenario, seed) pair, before the first
    episode, and the resulting string is reused for every model.
    Each pair receives a fresh session ID. Exceptions are recorded as failed
    episodes and, by default, do not prevent the remaining matrix from running.
    ``modality_by_model`` values must be exact known labels: the canonical
    ``rgb+sensor_summary`` image label or a known text label (``text`` /
    ``sensor_summary_only``); unknown labels are always rejected and text
    labels are rejected when ``REQUIRE_IMAGE_INPUT``. ``include_image`` is
    derived by exact equality with the canonical image label.
    ``sim_backend`` selects the simulator (``None``: the
    ``ROBOARM_SIM_BACKEND`` setting, PyBullet by default); every runner
    receives the resolved name, the default runner forwards it to
    ``roboarm.harness.run_episode``, and each episode manifest records the
    static simulator keys: the backend, the engine and the remote API client
    version, plus ``simulator_version`` (the PyBullet package version;
    ``None`` for a backend that does not report one). An unknown backend is
    rejected before any artifact is written.

    Termination classification prefers structured ``outcome_kind`` signals
    over error-string fallback, in this precedence: an ``outcome_kind``
    attribute on the terminal exception, then an ``outcome_kind`` key in a
    returned mapping, then the last ``attempt_records`` outcome retained
    from ``on_request`` events (see ``EpisodeArtifacts.last_attempt_outcome``),
    then the fixed string rules in ``_termination_category``.

    A ``BaseException`` from the runner (e.g. ``KeyboardInterrupt``) finishes
    the in-flight episode as aborted, records it as a non-success (counted in
    the denominator), writes a partial summary, and re-raises — interrupts are
    never converted into tolerated episode failures. ``summary.json`` is
    rewritten after each episode and once more in a ``finally`` block, with
    additive ``complete``/``interrupted_by`` keys.
    """
    model_list, scenario_list, seed_list = tuple(models), tuple(scenarios), tuple(seeds)
    if not model_list or not scenario_list or not seed_list:
        raise ValueError("models, scenarios, and seeds must be non-empty")
    if len(set(model_list)) != len(model_list) or len(set(scenario_list)) != len(scenario_list):
        raise ValueError("models and scenarios must not contain duplicates")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("seeds must be integers")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must not contain duplicates")
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError("max_turns must be a positive integer")
    if (isinstance(variation_cm, bool) or not isinstance(variation_cm, (int, float))
            or not math.isfinite(variation_cm) or not 0 <= variation_cm <= 6):
        raise ValueError("variation_cm must be a finite number in [0, 6]")
    missing = [model for model in model_list if model not in modality_by_model]
    if missing:
        raise ValueError(f"missing input modality for models: {missing}")
    unknown = [(model, modality_by_model[model]) for model in model_list
               if not isinstance(modality_by_model[model], str)
               or modality_by_model[model] not in _KNOWN_INPUT_MODALITIES]
    if unknown:
        raise ValueError(
            f"unsupported input modality for models: {unknown}; "
            f"allowed input modalities: {sorted(_KNOWN_INPUT_MODALITIES)}")
    if REQUIRE_IMAGE_INPUT:
        text_only = [model for model in model_list
                     if modality_by_model[model] in TEXT_INPUT_MODALITIES]
        if text_only:
            raise ValueError(f"RGB image input is required for VLA evaluation; text-only models: {text_only}")
    structured = structured_output_by_model or {}
    model_ids = model_ids_by_label or {}
    if any(model in structured and not isinstance(structured[model], bool) for model in model_list):
        raise ValueError("structured_output_by_model values must be booleans")
    backend = resolve_sim_backend(sim_backend)
    simulator = simulator_metadata(backend, settings=coppelia_settings)

    if episode_runner is None:
        def episode_runner(**kwargs):
            from roboarm.harness import run_episode
            return run_episode(
                kwargs["task"], gui=False, max_turns=kwargs["max_turns"],
                scenario=kwargs["scenario"], seed=kwargs["seed"],
                variation_cm=kwargs["variation_cm"], model_id=kwargs["model_id"],
                model_supports_image=kwargs["include_image"],
                structured_output=kwargs["structured_output"],
                session_id=kwargs["session_id"], on_request=kwargs["on_request"],
                on_observation=kwargs["on_observation"],
                on_action_result=kwargs["on_action_result"],
                sim_backend=kwargs["sim_backend"],
            )

    root = Path(artifact_root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    results: list[LiveEpisodeResult] = []
    python_packages = {"python": platform.python_version(), "numpy": np.__version__}
    pb_ver = package_version("pybullet")
    python_packages["pybullet"] = pb_ver if pb_ver is not None else "not-importable"

    def _episode_result(*, model, scenario, seed, modality, episode_dir, success, error,
                        episode_started, artifacts, outcome, exception_outcome_kind):
        raw_distance = outcome.get("distance_cm") if isinstance(outcome, Mapping) else None
        distance = (
            float(raw_distance)
            if isinstance(raw_distance, (int, float))
            and not isinstance(raw_distance, bool)
            and math.isfinite(raw_distance)
            else None
        )
        returned_outcome_kind = outcome.get("outcome_kind") if isinstance(outcome, Mapping) else None
        if not isinstance(returned_outcome_kind, str):
            returned_outcome_kind = None
        termination = _termination_category(
            error, success, outcome_kind=exception_outcome_kind or returned_outcome_kind,
            attempt_outcome=artifacts.last_attempt_outcome)
        return LiveEpisodeResult(
            model, model_ids.get(model, model), scenario, seed, modality, success, str(episode_dir), error,
            time.perf_counter() - episode_started, artifacts.model_requests, artifacts.request_retries,
            artifacts.accepted_actions, distance, termination)

    complete = False
    interrupted_by: str | None = None
    try:
        tasks = {
            (scenario, seed): task_factory(scenario, seed)
            for scenario in scenario_list
            for seed in seed_list
        }
        for model in model_list:
            for scenario in scenario_list:
                for seed in seed_list:
                    episode_started = time.perf_counter()
                    modality = modality_by_model[model]
                    episode_dir = run_dir / _safe_component(model) / _safe_component(scenario) / f"seed-{seed}"
                    manifest = {
                        "run_id": run_id,
                        "started_at_utc": datetime.now(timezone.utc).isoformat(),
                        "model": model,
                        "model_id": model_ids.get(model, model),
                        "input_modality": modality,
                        "task": tasks[(scenario, seed)],
                        "scenario": scenario,
                        "seed": seed,
                        "variation_cm": variation_cm,
                        "max_turns": max_turns,
                        "structured_output": structured.get(model, True),
                        "prompt_version": PROMPT_VERSION,
                        "endpoint_host": urlparse(endpoint).hostname,
                        "git_revision": _git_revision(),
                        "versions": python_packages,
                        "sim_backend": backend,
                        "simulator_version": simulator["simulator_version"],
                        "physics_engine": simulator["physics_engine"],
                        "remote_api_version": simulator["remote_api_version"],
                    }
                    artifacts = EpisodeArtifacts(episode_dir, manifest)
                    outcome: Mapping[str, Any] = {}
                    success = False
                    error: str | None = None
                    exception_outcome_kind = None
                    finished = False
                    recorded = False
                    try:
                        returned = episode_runner(
                            model_id=model_ids.get(model, model),
                            task=manifest["task"],
                            scenario=scenario,
                            seed=seed,
                            variation_cm=variation_cm,
                            max_turns=max_turns,
                            include_image=modality == IMAGE_INPUT_MODALITY,
                            structured_output=structured.get(model, True),
                            session_id=f"roboarm-eval-{run_id}-{uuid.uuid4().hex}",
                            on_observation=artifacts.record_observation,
                            on_request=artifacts.on_request,
                            on_action_result=artifacts.on_action_result,
                            sim_backend=backend,
                        )
                        if isinstance(returned, Mapping):
                            outcome = returned
                        elif hasattr(returned, "__dataclass_fields__"):
                            outcome = asdict(returned)
                        else:
                            outcome = {"value": returned}
                        success = bool(outcome.get("success", False))
                        error = None
                        artifacts.record_simulator_metadata(outcome)
                        artifacts.finish(success=success, outcome=outcome,
                                         wall_seconds=time.perf_counter() - episode_started)
                        finished = True
                    except Exception as exc:
                        exception_outcome_kind, pending = _read_outcome_kind(exc)
                        error_outcome = {"outcome_kind": exception_outcome_kind} if exception_outcome_kind else {}
                        success = False
                        error = redact_text(f"{type(exc).__name__}: {exc}")
                        if pending is not None or not continue_after_error:
                            # #201: append before finish (mirroring the
                            # interrupt path) so a finish failure cannot
                            # mask a #128 pending interrupt or drop the
                            # episode record.
                            results.append(_episode_result(
                                model=model, scenario=scenario, seed=seed, modality=modality,
                                episode_dir=episode_dir, success=success, error=error,
                                episode_started=episode_started, artifacts=artifacts, outcome=outcome,
                                exception_outcome_kind=exception_outcome_kind))
                            recorded = True
                            try:
                                artifacts.finish(success=False, outcome=error_outcome, error=error,
                                                 wall_seconds=time.perf_counter() - episode_started)
                            except Exception:
                                if pending is None:
                                    raise  # no interrupt to protect: surface the finish failure
                                # finish failed, but the pending interrupt
                                # wins below — never mask it, never drop
                                # the (already appended) episode.
                            finished = True
                            if pending is not None:
                                # #128: the outcome_kind property raised a
                                # BaseException (e.g. KeyboardInterrupt);
                                # the episode is recorded above, so
                                # re-raise it instead of swallowing it.
                                raise pending
                            raise
                        # #205: the continue_after_error=True (default)
                        # branch gets the same append-before-finish
                        # ordering as #201 above. The episode is recorded
                        # first, so a finish failure cannot drop it or
                        # abort the matrix; it is swallowed here (the
                        # runner error is already the recorded error)
                        # and the remaining episodes still run. A
                        # BaseException from finish is not swallowed: it
                        # propagates with the episode already recorded.
                        results.append(_episode_result(
                            model=model, scenario=scenario, seed=seed, modality=modality,
                            episode_dir=episode_dir, success=success, error=error,
                            episode_started=episode_started, artifacts=artifacts, outcome=outcome,
                            exception_outcome_kind=exception_outcome_kind))
                        recorded = True
                        try:
                            artifacts.finish(success=False, outcome=error_outcome, error=error,
                                             wall_seconds=time.perf_counter() - episode_started)
                        except Exception:
                            pass  # episode already recorded; never abort the matrix for it
                        finished = True
                    except BaseException as exc:
                        # #169: structured precedence applies to interrupts
                        # too, not only the Exception path above. #128: a
                        # property-raised BaseException is discarded in
                        # favour of the original interrupt, which the bare
                        # ``raise`` below re-raises after recording.
                        exception_outcome_kind, _property_exc = _read_outcome_kind(exc)
                        success = False
                        error = redact_text(f"{type(exc).__name__}: {exc}")
                        # #170.3: append before finish -- the Exception
                        # guard below cannot catch a second interrupt
                        # landing inside finish, and it must not drop
                        # the in-flight episode from the summary.
                        results.append(_episode_result(
                            model=model, scenario=scenario, seed=seed, modality=modality,
                            episode_dir=episode_dir, success=success, error=error,
                            episode_started=episode_started, artifacts=artifacts, outcome=outcome,
                            exception_outcome_kind=exception_outcome_kind))
                        recorded = True
                        if not finished:
                            aborted_outcome: dict[str, Any] = {"aborted": True}
                            if exception_outcome_kind:
                                aborted_outcome["outcome_kind"] = exception_outcome_kind
                            try:
                                artifacts.finish(success=False, outcome=aborted_outcome, error=error,
                                                 wall_seconds=time.perf_counter() - episode_started)
                            except Exception:
                                pass  # never mask the interrupt with a recording failure
                        raise
                    if not recorded:
                        results.append(_episode_result(
                            model=model, scenario=scenario, seed=seed, modality=modality,
                            episode_dir=episode_dir, success=success, error=error,
                            episode_started=episode_started, artifacts=artifacts, outcome=outcome,
                            exception_outcome_kind=exception_outcome_kind))
                    _, payload = _summary_payload(
                        run_id, model_list, scenario_list, seed_list, results,
                        complete=False, interrupted_by=None)
                    _write_summary(run_dir, payload)
        complete = True
    except BaseException as exc:
        interrupted_by = type(exc).__name__
        raise
    finally:
        try:
            _, payload = _summary_payload(
                run_id, model_list, scenario_list, seed_list, results,
                complete=complete, interrupted_by=interrupted_by)
            _write_summary(run_dir, payload)
        except Exception:
            if interrupted_by is None:
                raise  # normal path: surface summary-write IO errors
    return LiveMatrixReport(run_id, tuple(results))


def _matrix_estimate(*, model_count, scenario_count, seed_count, max_turns, policy) -> dict:
    """Worst-case pre-run estimate from the resolved model-request policy.

    ``policy.worst_case_seconds`` is nominal (every attempt times out at its
    per-attempt timeout plus backoff ceilings; the socket timeout is not a
    total deadline) and excludes simulator overhead. No dollar total is
    computed: tokens-per-call and price units are unknown pre-run, so a
    future cost estimate would be
    ``Σ_models calls_m × (in_tokens × input_price + out_tokens × out_price) / unit``
    once units/token expectations exist; per-candidate prices are instead
    printed verbatim in ``main()``.
    """
    episodes_per_model = scenario_count * seed_count
    episodes = model_count * episodes_per_model
    calls = episodes * max_turns
    return {
        "episodes_per_model": episodes_per_model,
        "episodes": episodes,
        "max_policy_calls": calls,
        "max_attempts": calls * policy.max_attempts,
        "worst_case_seconds_per_turn": policy.worst_case_seconds,
        "worst_case_seconds": calls * policy.worst_case_seconds,
    }


def main() -> None:
    """Paired image-conditioned pilot using catalog-discovered free vision models."""
    from benchmarks.model_catalog import ModelCandidate, discover_free_models
    from roboarm.scenarios import make_scenario, scenario_names

    parser = argparse.ArgumentParser(description="Paired live OpenCode Go model evaluation in RoboArm")
    parser.add_argument("--scenario", action="append", choices=scenario_names(),
                        help="scenario to evaluate; repeat as needed")
    parser.add_argument("--repeats", type=int, default=3,
                        help="number of paired seeds per scenario (default: 3)")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--variation-cm", type=float, default=2.0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/live-evaluation"))
    parser.add_argument("--include-muse", action="store_true",
                        help="add image-capable Muse Ember 1.1 (may use paid allowance)")
    parser.add_argument("--model", action="append",
                        help="run an explicit image-capable model ID instead of catalog-discovered free image models")
    parser.add_argument("--max-models", type=int, default=3,
                        help="maximum models enrolled from catalog discovery when no --model is given; "
                             "explicit --model selections are unaffected (default: 3)")
    parser.add_argument("--yes", action="store_true",
                        help="acknowledge the printed estimate and run a default enrollment larger than --max-models")
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS),
                        help=f"simulator backend for every episode (default: {SIM_BACKEND_DEFAULT}, "
                             f"or the {SIM_BACKEND_ENV} environment variable when set)")
    args = parser.parse_args()
    if args.repeats < 1 or args.max_turns < 1 or not 0 <= args.variation_cm <= 6:
        parser.error("repeats/max-turns must be positive and variation-cm must be in [0, 6]")
    if args.max_models < 1:
        parser.error("--max-models must be positive")

    def _duplicate_values(values: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        duplicates: list[str] = []
        for value in values:
            if value in seen and value not in duplicates:
                duplicates.append(value)
            seen.add(value)
        return duplicates

    # #147: repeated --model values are a parser error, not a matrix
    # ValueError traceback after the estimate has printed.
    if args.model:
        duplicate_models = _duplicate_values(args.model)
        if duplicate_models:
            parser.error(f"duplicate --model values: {', '.join(duplicate_models)}")

    # Preflight: the catalog fetch doubles as the endpoint reachability probe
    # (DNS/TCP/TLS/HTTP + parseable JSON on the provider host, no extra call).
    # It does not prove the authenticated inference path accepts calls.
    # VLA capability evaluation requires an image-capable endpoint. Keep the
    # catalog parser broad for reporting, but exclude text-only candidates from
    # every runnable matrix.
    try:
        discovered = discover_free_models()
    except (OSError, ValueError, HTTPException) as exc:
        discovery_error = exc
        discovered = ()
    else:
        discovery_error = None
    free_models = tuple(item for item in discovered if item.supports_image)
    # Unfiltered map for explicit-model verdicts: a known text-only free
    # model must report "text-only", not "not a current free model".
    by_id = {item.model_id: item for item in discovered}
    if discovery_error is not None:
        if not args.model and not args.include_muse:
            parser.error(
                f"live model catalog unavailable ({type(discovery_error).__name__}: {discovery_error}); "
                f"infrastructure unavailable — retry when the provider is reachable, "
                f"or use --include-muse to run {MODEL}")
        print(f"warning: live catalog discovery failed ({type(discovery_error).__name__}: {discovery_error}); "
              "continuing with explicit models only — catalog preflight did not pass, "
              "inference calls may fail while the provider is unreachable", file=sys.stderr)
    if args.model:
        candidates = []
        for model_id in args.model:
            if model_id == MODEL:
                candidates.append(ModelCandidate(
                    model_id, MODEL_NAME, tuple(MODEL_INPUT_MODALITIES), MODEL_STRUCTURED_OUTPUT,
                    MODEL_INPUT_PRICE, MODEL_OUTPUT_PRICE,
                ))
            elif discovery_error is not None:
                parser.error(
                    f"model {model_id!r} cannot be verified: live catalog unavailable "
                    f"({type(discovery_error).__name__}: {discovery_error}); "
                    f"use --include-muse for {MODEL} or retry when the catalog is reachable")
            elif model_id in by_id:
                candidate = by_id[model_id]
                if not candidate.supports_image:
                    parser.error(f"model {model_id!r} is text-only; image input is required for VLA evaluation")
                candidates.append(candidate)
            else:
                parser.error(f"model {model_id!r} is not a current free model; use --include-muse for Muse")
    else:
        candidates = list(free_models)
    if args.include_muse and MODEL not in {item.model_id for item in candidates}:
        candidates.append(ModelCandidate(
            MODEL, MODEL_NAME, tuple(MODEL_INPUT_MODALITIES), MODEL_STRUCTURED_OUTPUT,
            MODEL_INPUT_PRICE, MODEL_OUTPUT_PRICE,
        ))
    if not candidates:
        parser.error(f"the live Go catalog returned no active free image-capable chat models; use --include-muse to run {MODEL}")

    # #147: duplicate catalog ids flow into default enrollment the same way
    # repeated --model values do; reject both before estimate/matrix.
    duplicate_candidate_ids = _duplicate_values(item.model_id for item in candidates)
    if duplicate_candidate_ids:
        parser.error(f"duplicate model ids in enrollment: {', '.join(duplicate_candidate_ids)}")

    labels: list[str] = []
    model_ids: dict[str, str] = {}
    modalities: dict[str, str] = {}
    structured: dict[str, bool] = {}
    prices: dict[str, tuple[float, float]] = {}
    for candidate in candidates:
        model_id = candidate.model_id
        if model_id == MODEL:
            label = f"{model_id}:rgb"
            labels.append(label)
            model_ids[label] = model_id
            modalities[label] = IMAGE_INPUT_MODALITY
            structured[label] = candidate.structured_output
            prices[label] = (candidate.input_price, candidate.output_price)
        else:
            labels.append(model_id)
            model_ids[model_id] = model_id
            modalities[model_id] = IMAGE_INPUT_MODALITY
            structured[model_id] = candidate.structured_output
            prices[model_id] = (candidate.input_price, candidate.output_price)

    duplicate_labels = _duplicate_values(labels)
    if duplicate_labels:
        parser.error(f"duplicate model labels in enrollment: {', '.join(duplicate_labels)}")

    scenarios = tuple(args.scenario or scenario_names())
    seeds = tuple(range(args.seed_start, args.seed_start + args.repeats))
    policy = model_request_policy()
    estimate = _matrix_estimate(
        model_count=len(labels), scenario_count=len(scenarios), seed_count=len(seeds),
        max_turns=args.max_turns, policy=policy)
    enrollment = "explicit" if args.model else "default"
    catalog_status = "unavailable-degraded" if discovery_error is not None else "ok"
    print(f"models={len(labels)} scenarios={len(scenarios)} seeds={len(seeds)} "
          f"episodes_per_model={estimate['episodes_per_model']} episodes={estimate['episodes']} "
          f"max_policy_calls={estimate['max_policy_calls']} max_turns={args.max_turns} "
          f"max_models={args.max_models} enrollment={enrollment} catalog_status={catalog_status}")
    print(f"estimate_attempts={estimate['max_attempts']} "
          f"worst_case_seconds_per_turn={estimate['worst_case_seconds_per_turn']:g} "
          f"worst_case_time_s={estimate['worst_case_seconds']:g} "
          f"worst_case_time_h={estimate['worst_case_seconds'] / 3600:g} "
          "(nominal: every turn exhausts all attempts; excludes sim overhead)")
    for label in labels:
        paid_flag = " paid_allowance_tokens_unknown=true" if model_ids[label] == MODEL else ""
        print(f"candidate={label} api_model={model_ids[label]} input={modalities[label]} "
              f"structured_output={structured[label]} "
              f"input_price={prices[label][0]:g} output_price={prices[label][1]:g}{paid_flag}")

    if not args.model and len(candidates) > args.max_models and not args.yes:
        parser.error(
            f"default enrollment is {len(candidates)} models, exceeding "
            f"--max-models={args.max_models}: {', '.join(c.model_id for c in candidates)}. "
            "Re-run with explicit --model <id> per model, a larger --max-models, "
            "or --yes to acknowledge the estimate above")

    def task_factory(scenario: str, seed: int) -> str:
        scene = make_scenario(scenario, seed, args.variation_cm)
        target = next(item for item in scene.objects if item[0] == scene.target_id)
        return (f"Pick up the {target[1]} cube named {target[0]} and place it at "
                f"x={scene.goal_xy_cm[0]:.1f} cm, y={scene.goal_xy_cm[1]:.1f} cm. "
                "Use the camera and metric sensor summary; verify completion after release.")

    report = run_live_matrix(
        models=labels,
        scenarios=scenarios,
        seeds=seeds,
        artifact_root=args.artifact_root,
        task_factory=task_factory,
        modality_by_model=modalities,
        structured_output_by_model=structured,
        model_ids_by_label=model_ids,
        variation_cm=args.variation_cm,
        max_turns=args.max_turns,
        sim_backend=args.sim_backend,
    )
    for model, rate in sorted(report.success_rate_by_model.items()):
        print(f"model={model} success_rate={rate:.3f}")
        for scenario, metrics in report.metrics_by_model_scenario[model].items():
            print(f"  scenario={scenario} successes={metrics['successes']}/{metrics['episodes']} "
                  f"rate={metrics['success_rate']:.3f} Wilson95=[{metrics['wilson_95_low']:.3f},"
                  f"{metrics['wilson_95_high']:.3f}] requests={metrics['model_requests']} "
                  f"retries={metrics['request_retries']} accepted_actions={metrics['accepted_actions']} "
                  f"mean_wall_s={metrics['mean_wall_seconds']:.2f}")
    print("episode_details_jsonl:")
    for episode in report.episodes:
        print(json.dumps(asdict(episode), sort_keys=True, separators=(",", ":")))
    print(f"run_id={report.run_id} episodes={len(report.episodes)} artifacts={args.artifact_root / report.run_id}")


if __name__ == "__main__":
    main()
