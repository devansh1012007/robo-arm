"""Run session recording: directory layout, manifest/summary, events timeline.

``RunLogger`` is the persistence-owning half of the logging facade. Callers
(the harness/CLI) issue coarse ``log_*`` commands with plain payloads; this
module owns file names, per-event JSONL flush+fsync, PNG/``.npz`` saving (via
``media``), chat artifacts (via ``chat_history``), diagnostic labelling
(via ``diagnostics``), secret redaction (via ``sanitize``), and the
terminal summary. It imports nothing from the simulation/model layers.

Directory semantics: a run directory must be new or empty. Refusing a
non-empty directory prevents two runs silently mixing into one
``events.jsonl`` with restarted indices and stale images.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
import os
import platform
import re
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from .chat_history import (
    REASONING_KEYS,
    build_chat_artifact,
    enrich_image_parts,
    reasoning_format,
    reasoning_present as _message_reasoning_present,
    reasoning_readable,
    reasoning_ref,
)
from .diagnostics import DIAGNOSTICS_SCHEMA_VERSION, label_diagnostic
from .media import save_png, save_sensor_npz
from .provenance import (
    PROVENANCE_LEGEND,
    PROVENANCE_SCHEMA_VERSION,
    done_claim_contradiction,
    provenance_for_event,
    unattributed_estimate_warnings,
)
from .sanitize import json_default, sanitize

from .. import settings


def _model_request_policy_snapshot() -> dict[str, Any]:
    """Effective request policy for the manifest; never raises, never leaks.

    Per-variable ``*_source`` flags (#40) are presence-only ``"env"``
    (shell or ``.env``-loaded) / ``"default"`` literals from
    ``settings.model_request_policy_sources()``; computed inside the
    same ``try`` so any failure yields the exact error shape below.
    A non-mapping helper return (#149) is normalized to ``{}`` (all
    sources ``"default"``) rather than raising on ``.get`` -- the
    never-raises contract holds for shape failures too, not just
    raising helpers.
    """
    try:
        policy = settings.model_request_policy()
        sources = settings.model_request_policy_sources()
        if not isinstance(sources, Mapping):
            sources = {}
        return {
            "available": True,
            "timeout_seconds": policy.timeout_seconds,
            "timeout_seconds_source": sources.get("timeout_seconds", "default"),
            "attempt_timeouts_seconds": list(policy.attempt_timeouts_seconds),
            "attempt_timeouts_seconds_source": sources.get("attempt_timeouts_seconds", "default"),
            "attempt_timeout_basis": {
                "p50_seconds": settings.MODEL_REQUEST_LATENCY_P50_SECONDS,
                "p75_seconds": settings.MODEL_REQUEST_LATENCY_P75_SECONDS,
                "p90_seconds": settings.MODEL_REQUEST_LATENCY_P90_SECONDS,
                "p95_seconds": settings.MODEL_REQUEST_LATENCY_P95_SECONDS,
                "max_seconds": settings.MODEL_REQUEST_LATENCY_MAX_SECONDS,
                "sample_count": settings.MODEL_REQUEST_LATENCY_SAMPLE_COUNT,
                "measured_on": settings.MODEL_REQUEST_LATENCY_MEASURED_ON,
            },
            "max_attempts": policy.max_attempts,
            "max_attempts_source": sources.get("max_attempts", "default"),
            "backoff_base_seconds": policy.backoff_base_seconds,
            "backoff_base_seconds_source": sources.get("backoff_base_seconds", "default"),
            "backoff_max_seconds": policy.backoff_max_seconds,
            "backoff_max_seconds_source": sources.get("backoff_max_seconds", "default"),
            "worst_case_seconds": policy.worst_case_seconds,
        }
    except Exception as exc:  # message may embed the offending env value; record type only
        return {"available": False, "error_type": type(exc).__name__}


def _write_json(path: Path, value: Any, *, already_sanitized: bool = False) -> None:
    payload = value if already_sanitized else sanitize(value)
    text = (
        json.dumps(payload, indent=2, sort_keys=True, default=json_default, allow_nan=False)
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True, timeout=2,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def task_slug(task: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(task).lower()).strip("-")[:60].strip("-")
    return slug or "task"


def _safe_path_component(value: Any, *, fallback: str = "unnamed") -> str:
    """One filename component: alnum/._- kept (else '_'); never '.'/'..'/empty."""
    cleaned = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(value))
    return cleaned.strip(".")[:96] or fallback


def default_run_dir(task: str, *, base: str | Path = Path("artifacts/runs"),
                    now: datetime | None = None) -> Path:
    """Timestamped default: ``artifacts/runs/<timestamp>-<slug>-<rand6>/``."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return Path(base) / f"{stamp}-{task_slug(task)}-{uuid.uuid4().hex[:6]}"


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: int(±inf) -- an infinite attempts count must
        # degrade to 0, not raise out of log_model_call (#193).
        return 0


def _package_version(name: str) -> str | None:
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return None


def _static_simulator_metadata(backend: Any) -> dict[str, Any]:
    """Static ``simulator_version``/``physics_engine`` for a named non-PyBullet backend.

    ``backends.simulator_metadata`` knows the engine a known backend is
    configured to request (``None`` for the version of every alternative
    backend). It is imported lazily, and only on this branch, so the default
    PyBullet path never touches the backend selector; an unknown name keeps
    ``None`` for both keys instead of failing the logger.
    """
    if backend not in settings.SIM_BACKENDS:
        return {"simulator_version": None, "physics_engine": None}
    from ..backends import simulator_metadata
    static = simulator_metadata(backend)
    return {"simulator_version": static["simulator_version"],
            "physics_engine": static["physics_engine"]}


def _numeric(value: Any) -> float | int | None:
    """Finite numeric value or ``None`` for skipped sub-fields.

    ``None`` covers redacted/missing/non-numeric values and, since
    #193, non-finite floats (``nan``/``±inf``, incl. numpy scalars):
    skipping them like redacted sub-fields keeps one poisoned usage
    value from turning every later cost accumulator into ``NaN`` /
    ``Infinity``. The finiteness check is float-shaped only --
    ``math.isfinite`` raises ``OverflowError`` on huge ints, which are
    finite by definition and pass through untouched.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        return value if math.isfinite(value) else None
    except (OverflowError, TypeError):
        return value


def _finite_float(value: Any) -> float | None:
    """``float(value)`` for a ``_numeric`` result, or ``None`` to skip it (#212).

    ``_numeric`` passes huge ints (``10**400``) through by design
    (#193), but ``float()`` on them raises ``OverflowError``; every
    float-conversion site in the logger degrades such values to a
    skip (like non-finite floats) instead of raising out of logging.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _diagnostic_timing_fields(timings: Mapping[str, Any] | None) -> dict[str, Any]:
    """Per-capture diagnostic timings (#96): count/max derived, scalar kept/filled.

    Returns ``{}`` when no ``diagnostic_captures_s`` list was supplied
    (legacy/direct callers), so those summaries are unchanged. When a
    list is supplied it is normalized to finite non-negative 6-dp
    floats; ``diagnostic_captures_max_s`` is ``None`` for an empty list
    (measured-none, distinct from a measured 0.0 capture). A numeric
    ``diagnostic_s`` supplied by the caller is kept (the harness
    supplies ``round(sum(list), 6)``); otherwise it is filled from the
    normalized list sum. A present-but-non-list value also returns
    ``{}`` here; ``finish()`` drops that raw key (#150) so it is
    omitted from the summary instead of passing through verbatim.
    """
    raw = (timings or {}).get("diagnostic_captures_s")
    if not isinstance(raw, (list, tuple)):
        return {}
    values: list[float] = []
    for value in raw:
        numeric = _numeric(value)
        if numeric is None:
            continue
        # Huge ints pass _numeric by design (#193) but overflow
        # float(); skip them like non-finite values (#212).
        number = _finite_float(numeric)
        if number is not None and number >= 0:
            values.append(round(number, 6))
    fields: dict[str, Any] = {
        "diagnostic_captures_s": values,
        "diagnostic_captures_count": len(values),
        "diagnostic_captures_max_s": max(values) if values else None,
    }
    if _numeric((timings or {}).get("diagnostic_s")) is None:
        fields["diagnostic_s"] = round(sum(values), 6)
    return fields


# Attempt outcomes the recorder knows how to roll up (unknown outcomes are
# still counted under their own name when present in attempt_records).
_KNOWN_ATTEMPT_OUTCOMES = ("ok", "http_error", "timeout", "transport_error", "invalid_response")
# Precedence when several spellings appear on one record/trace: the
# intent-trace PR's ``backoff_s_after`` wins over the generic ``backoff_s``.
_BACKOFF_KEYS = ("backoff_s_after", "backoff_s", "backoff_after_s",
                 "backoff_before_s", "backoff_seconds")
_BACKOFF_TRACE_KEYS = ("backoff_s_after", "backoff_s", "total_backoff_s", "backoff_seconds")
_BACKOFF_SOURCE_LABELS = {
    "attempt_records": "attempt_records",
    "trace": "trace",
    "mixed": "attempt_records and trace",
}
_USAGE_REDACTION_NOTE = (
    "Usage sub-fields recorded as [REDACTED] were redacted by the logger "
    "sanitizer ([REDACTED] = logger-redacted, not provider-redacted); "
    "token/allowance totals sum only the numeric values that survived.")


def _frame_views(frame: Any) -> list[tuple[str, Any, Any]]:
    """(view_name, rgb, frame_id) triples for object/mapping/bare-array frames."""
    def rgb_of(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return obj.get("rgb")
        rgb = getattr(obj, "rgb", None)
        if rgb is not None:
            return rgb
        # Bare array-like passed directly as the frame.
        return obj if hasattr(obj, "shape") else None

    def frame_id_of(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return obj.get("frame_id")
        return getattr(obj, "frame_id", None)

    def aux_of(obj: Any) -> list:
        if isinstance(obj, Mapping):
            aux = obj.get("auxiliary_frames") or obj.get("auxiliary") or ()
        else:
            aux = getattr(obj, "auxiliary_frames", None) or ()
        if isinstance(aux, (list, tuple)):
            return list(aux)
        return [aux] if aux is not None else []

    views = [("primary_workspace", rgb_of(frame), frame_id_of(frame))]
    for index, aux in enumerate(aux_of(frame)):
        views.append((f"wrist_auxiliary_{index}", rgb_of(aux), frame_id_of(aux)))
    return views


class RunLogger:
    """Writes one episode's manifest, events timeline, chat, images, summary."""

    is_enabled = True

    def __init__(self, directory: str | Path, manifest: Mapping[str, Any]):
        self.directory = Path(directory)
        if self.directory.exists() and not self.directory.is_dir():
            raise FileExistsError(f"run artifact path exists and is not a directory: {self.directory}")
        if self.directory.is_dir() and any(self.directory.iterdir()):
            raise FileExistsError(
                f"run artifact directory already exists and is not empty: {self.directory}; "
                "choose a new --artifact-dir (refusing to mix two runs in one directory)")
        self.directory.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "sensors", "chat"):
            (self.directory / sub).mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"
        manifest = dict(manifest)
        manifest.setdefault("python_version", platform.python_version())
        manifest.setdefault("pybullet_version", _package_version("pybullet"))
        # The simulator dimension every report records (design spec section
        # 7.14). ``pybullet_version`` above is the package the harness runs
        # on regardless of backend; ``simulator_version``/``physics_engine``
        # describe the selected ``sim_backend``. PyBullet is static (the
        # installed package, Bullet). A named alternative backend records
        # the engine it is configured to request (static, from
        # ``backends.simulator_metadata``), so a manifest written before a
        # construction failure still names the engine; its application
        # version is unknown (``None``) until a constructed simulator that
        # declares one completes it through ``record_simulator``. An
        # unknown name records ``None`` for both. A caller-supplied manifest
        # key always wins.
        manifest.setdefault("sim_backend", "pybullet")
        pybullet_backend = manifest["sim_backend"] == "pybullet"
        if pybullet_backend:
            manifest.setdefault("simulator_version", manifest["pybullet_version"])
            manifest.setdefault("physics_engine", "bullet")
        else:
            static = _static_simulator_metadata(manifest["sim_backend"])
            manifest.setdefault("simulator_version", static["simulator_version"])
            manifest.setdefault("physics_engine", static["physics_engine"])
        manifest.setdefault("remote_api_version", _package_version(settings.COPPELIA_CLIENT_PACKAGE))
        # Writer-owned schema stamp (force-assigned, not setdefault): a
        # stale caller-supplied value must not mislabel a new artifact.
        # Absent from manifests written before versioning existed; there
        # the presence of ``finger_joint_origins`` discriminates true
        # tips from pre-PR#73 joint origins recorded under ``fingertips``
        # (see diagnostics.py schema notes).
        manifest["diagnostics_schema_version"] = DIAGNOSTICS_SCHEMA_VERSION
        # Provenance schema stamp (provenance.py), likewise writer-owned
        # and force-assigned: absent from manifests written before the
        # tagging existed, where events/chat carry no `provenance` keys.
        manifest["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
        # The manifest policy snapshot is resolved at episode start; each
        # per-turn trace also repeats the resolved values
        # (request_timeout_seconds/max_attempts/backoff_*), which is the
        # mitigation for env-override provenance. The per-variable
        # ``*_source`` flags in the snapshot are likewise at-start
        # provenance only.
        manifest.setdefault(
            "timeout_policy_snapshot_source",
            "resolved_at_start_per_turn_trace_repeats_values")
        self.manifest = sanitize(manifest)
        _write_json(self.directory / "manifest.json", self.manifest, already_sanitized=True)
        self._event_count = 0
        self._finished = False
        self._summary: dict[str, Any] | None = None
        self._frame_turn: dict[int, int] = {}
        self._turn_images: dict[int, list[dict[str, Any]]] = {}
        self._images_by_frame: dict[int, list[dict[str, Any]]] = {}
        self._call_count = 0
        self.turns_started = 0
        self.observations_logged = 0
        self.model_requests = 0
        self.request_attempts = 0
        self.request_retries = 0
        self.actions_executed = 0
        self.accepted_actions = 0
        self.rejected_decisions = 0
        self._model_latency_total_s = 0.0
        self._post_action_image_count = 0
        self._post_action_image_failures: list[dict[str, Any]] = []
        # Cost rollup accumulators (filled from recorded traces in
        # log_model_call; see _record_cost).
        self._cost_attempts_total = 0
        self._cost_attempts_by_outcome: dict[str, int] = {}
        self._cost_attempts_without_usage = 0
        self._cost_prompt_tokens: float | int | None = None
        self._cost_completion_tokens: float | int | None = None
        self._cost_total_tokens: float | int | None = None
        self._cost_allowance: float | None = None
        self._cost_backoff_total_s = 0.0
        self._cost_backoff_seen = False
        self._cost_backoff_from_records = False
        self._cost_backoff_from_trace = False
        self._synthesized_model_events = 0
        self._critic_counts: dict[str, int] = {}
        self._critic_error_count = 0
        self._estimate_as_fact_count = 0
        # Turns whose contradicted `done` claim already produced an
        # estimate_as_fact event (verification + rejection report the
        # same claim twice; dedupe to one warning per turn).
        self._done_contradiction_turns: set[int] = set()
        self._events_sync_degraded = False
        try:
            self._events = self.events_path.open("w", encoding="utf-8")
            self._append("episode_start", None, {
                "task": self.manifest.get("task"),
                "task_prompt": self.manifest.get("task_prompt"),
                "model_id": self.manifest.get("model_id"),
            })
        except Exception:
            if hasattr(self, "_events") and not self._events.closed:
                self._events.close()
            raise

    # -- low-level event writing -------------------------------------------
    def _append(self, kind: str, turn: int | None, payload: Mapping[str, Any] | None = None,
                diagnostic: Mapping[str, Any] | None = None) -> None:
        event: dict[str, Any] = {
            "event_index": self._event_count,
            "kind": kind,
            "turn": turn,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if payload:
            event.update(dict(payload))
        labelled = label_diagnostic(diagnostic)
        if labelled is not None:
            event["diagnostic_ground_truth"] = labelled
        # Provenance tags (provenance.py): writer-owned and stamped on
        # EVERY event kind (#249) -- an empty mapping when nothing in
        # the payload is taggable (episode_start,
        # post_action_image_failed, ...). A caller-supplied
        # `provenance` in the payload is replaced, never merged (#250).
        # GT sections get per-section dotted paths from the labelled
        # payload's own mapping, so its `commanded` section reads
        # `diagnostic_ground_truth.commanded: commanded` (#247) instead
        # of a wholesale-measured claim on the container.
        computed = provenance_for_event(kind, payload)
        if isinstance(labelled, Mapping):
            nested = labelled.get("provenance")
            if isinstance(nested, Mapping):
                for section, tag in nested.items():
                    computed[f"diagnostic_ground_truth.{section}"] = tag
        event["provenance"] = computed
        event["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
        event_line = json.dumps(sanitize(event), sort_keys=True, default=json_default, allow_nan=False) + "\n"
        self._events.write(event_line)
        self._event_count += 1
        self._sync_events()

    def _sync_events(self) -> None:
        # Per-event flush+fsync makes the events timeline survive power
        # loss, but durability is best-effort: an fsync failure (exotic
        # filesystem, closed file) must never crash logging. Sets the
        # degraded flag instead. Directory-entry durability for newly
        # created files and fsync of other artifacts are a documented
        # wontfix (#15) -- only events.jsonl data is synced.
        try:
            self._events.flush()
            os.fsync(self._events.fileno())
        except (OSError, ValueError):
            self._events_sync_degraded = True

    def close(self) -> None:
        if not self._events.closed:
            self._sync_events()
            self._events.close()

    # -- estimate-as-fact warnings (provenance.py) ---------------------------
    def _emit_estimate_as_fact(self, turn: int | None, payloads: Any) -> None:
        """Append ``estimate_as_fact`` warning events (best-effort).

        Detector output is advice about the recorded payloads, never a
        reason to fail logging: a malformed payload or a failed append
        is swallowed here (the underlying event was already recorded).
        """
        if not isinstance(payloads, (list, tuple)):
            payloads = [payloads] if payloads else []
        for payload in payloads:
            if not payload:
                continue
            try:
                self._append("estimate_as_fact", turn, payload)
                self._estimate_as_fact_count += 1
            except Exception:
                pass

    # -- coarse-grained log commands (the caller-facing facade) ------------
    def log_observation(self, turn: int, payload: Mapping[str, Any], *,
                        diagnostic: Mapping[str, Any] | None = None,
                        stage: str = "pre_action") -> dict[str, Any]:
        """Persist one observation: images, sensor bundle, metadata event."""
        payload = dict(payload)
        frame_id = payload.get("frame_id")
        if isinstance(frame_id, int):
            self._frame_turn[frame_id] = turn
        self.turns_started = max(self.turns_started, _safe_int(turn))
        self.observations_logged += 1

        views = payload.pop("views", []) or []
        images: list[dict[str, Any]] = []
        sensor_arrays: dict[str, Any] = {}
        safe_stage = _safe_path_component(stage)
        for index, view in enumerate(views):
            if not isinstance(view, Mapping):
                continue
            view_name = str(view.get("view") or f"view_{index}")
            view_frame_id = view.get("frame_id", frame_id)
            entry: dict[str, Any] = {"view": view_name, "frame_id": view_frame_id}
            prefix = "auxiliary_%d" % (index - 1) if index else ""
            for key in ("rgb", "depth_m", "segmentation_ids"):
                value = view.get(key)
                if value is not None:
                    sensor_arrays[f"{prefix}_{key}" if prefix else key] = value
            rgb = view.get("rgb")
            if rgb is not None:
                try:
                    stem = f"turn-{turn:03d}-{safe_stage}-frame{_safe_path_component(view_frame_id)}-{_safe_path_component(view_name)}" \
                        if view_frame_id is not None else f"turn-{turn:03d}-{safe_stage}-{_safe_path_component(view_name)}"
                    rel = f"images/{stem}.png"
                    info = save_png(self.directory / rel, rgb)
                    entry.update({"path": rel, **info})
                except Exception as exc:
                    entry["image_error"] = f"{type(exc).__name__}: {exc}"
            else:
                entry["image_error"] = "no rgb array on frame"
            images.append(entry)

        sensor_file = None
        sensor_error = None
        if sensor_arrays:
            try:
                name = f"turn-{turn:03d}-frame{_safe_path_component(frame_id)}-sensors.npz" if frame_id is not None \
                    else f"turn-{turn:03d}-sensors.npz"
                save_sensor_npz(self.directory / "sensors" / name, sensor_arrays)
                sensor_file = f"sensors/{name}"
            except Exception as exc:
                sensor_error = f"{type(exc).__name__}: {exc}"
        else:
            sensor_error = "no sensor arrays on frame"

        event_payload = {
            "stage": stage,
            "frame_id": frame_id,
            "captured_at": payload.get("captured_at"),
            "objects": payload.get("objects") or [],
            "camera": payload.get("camera") or {},
            "auxiliary_cameras": payload.get("auxiliary_cameras") or [],
            "images": images,
            "sensor_file": sensor_file,
            "sensor_error": sensor_error,
        }
        self._turn_images[_safe_int(turn)] = images
        if isinstance(frame_id, int):
            self._images_by_frame[frame_id] = images
        self._append("observation", turn, event_payload, diagnostic)
        try:
            self._emit_estimate_as_fact(turn, unattributed_estimate_warnings(
                event_payload["objects"], context="observation.objects"))
        except Exception:  # detector is best-effort; never break logging
            pass
        return {"images": images, "sensor_file": sensor_file, "sensor_error": sensor_error}

    def log_model_call(self, turn: int | None, trace: Mapping[str, Any], *,
                       diagnostic: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Persist one full chat exchange (file + linked model_request event)."""
        trace = dict(trace) if isinstance(trace, Mapping) else {}
        self.model_requests += 1
        if trace.get("synthesized_by_harness"):
            self._synthesized_model_events += 1
        attempts = _safe_int(trace.get("attempts"))
        retries_raw = trace.get("retry_count")
        retries = _safe_int(retries_raw) if retries_raw is not None else max(0, attempts - 1)
        self.request_attempts += attempts
        self.request_retries += max(0, retries)
        latency = trace.get("latency_seconds")
        if isinstance(latency, (int, float)):
            # Skip non-finite latencies instead of poisoning the total
            # for every later call (#193 family; huge ints that overflow
            # float() degrade to a skip rather than raising).
            try:
                latency_s = float(latency)
            except (OverflowError, ValueError):
                latency_s = None
            if latency_s is not None and math.isfinite(latency_s):
                self._model_latency_total_s += latency_s

        self._call_count += 1
        turn_label = f"turn-{int(turn):03d}" if isinstance(turn, int) else "turn-000"
        call_id = f"{turn_label}-call-{self._call_count}"
        frame_id = trace.get("frame_id")
        image_refs: list[Mapping[str, Any]] = []
        if isinstance(turn, int):
            image_refs = self._turn_images.get(turn, [])
        if not image_refs and isinstance(frame_id, int):
            image_refs = self._images_by_frame.get(frame_id, [])

        try:
            self._record_cost(trace)
        except Exception:  # cost rollup is best-effort; never break logging
            pass

        chat_file = None
        chat_error = None
        chat: dict[str, Any] = {}
        try:
            chat = build_chat_artifact(trace, turn=turn, call_id=call_id, image_refs=image_refs)
            frame_part = f"-frame{_safe_path_component(frame_id)}" if frame_id is not None else ""
            chat_rel = f"chat/{turn_label}-call{self._call_count}{frame_part}.json"
            _write_json(self.directory / chat_rel, chat, already_sanitized=True)
            chat_file = chat_rel
        except Exception as exc:
            chat_error = f"{type(exc).__name__}: {exc}"

        event_payload: dict[str, Any] = dict(trace)
        response_message = trace.get("response_message")
        fmt = chat.get("reasoning_format") if chat else reasoning_format(response_message)
        readable = chat.get("reasoning_readable") if chat else reasoning_readable(response_message)
        # Reasoning dedupe: the full response_message lives verbatim once in
        # the chat file; the event carries only hash refs to the reasoning
        # payloads (all of them, readable or opaque). When the chat write
        # failed there is no stored copy to reference, so keep verbatim.
        if chat_file is not None and isinstance(response_message, Mapping):
            event_message = dict(response_message)
            for key in REASONING_KEYS:
                if key in event_message and event_message[key] not in (None, "", [], {}):
                    event_message[key] = reasoning_ref(
                        key, event_message[key], stored_in=chat_file)
            event_payload["response_message"] = event_message
        # Join chat_request image parts to the saved PNGs (same registry the
        # chat artifact used). Omit the fields when no image was saved --
        # never fabricate a path. No chat_request in the trace -> none added.
        chat_request = trace.get("chat_request")
        if isinstance(chat_request, Mapping) and isinstance(
                chat_request.get("messages"), (list, tuple)):
            if chat and chat.get("request_messages"):
                messages = copy.deepcopy(chat["request_messages"])
            else:
                messages = copy.deepcopy(list(chat_request["messages"]))
                try:
                    enrich_image_parts(messages, list(image_refs))
                except Exception:
                    messages = list(chat_request["messages"])
            enriched_request = dict(chat_request)
            enriched_request["messages"] = messages
            event_payload["chat_request"] = enriched_request
        # Chat-build failure must not claim reasoning absent when the event
        # itself carries it verbatim: fall back to the message/trace flags.
        present = (
            bool(chat.get("reasoning_present")) if chat
            else bool(trace.get("reasoning_present")) or _message_reasoning_present(response_message))
        event_payload.update({
            "call_id": call_id,
            "chat_file": chat_file,
            "chat_error": chat_error,
            "reasoning_present": present,
            "reasoning_format": fmt,
            "reasoning_readable": bool(readable),
            "finish_reason": trace.get("response_finish_reason", trace.get("finish_reason")),
        })
        self._append("model_request", turn, event_payload, diagnostic)
        try:
            summary = trace.get("sensor_summary")
            objects = (summary.get("objects_from_rgbd_segmentation")
                       if isinstance(summary, Mapping) else None)
            self._emit_estimate_as_fact(turn, unattributed_estimate_warnings(
                objects, context="sensor_summary.objects_from_rgbd_segmentation"))
        except Exception:  # detector is best-effort; never break logging
            pass
        return {"call_id": call_id, "chat_file": chat_file, "chat_error": chat_error}

    def _record_cost(self, trace: Mapping[str, Any]) -> None:
        """Roll one trace into the summary cost accumulators (defensive).

        Outcome/backoff counts come from ``attempt_records`` when present;
        redacted (``[REDACTED]``) or missing usage sub-fields are skipped,
        never treated as zero-measured.
        """
        records = trace.get("attempt_records")
        records = list(records) if isinstance(records, (list, tuple)) else []
        n_attempts = len(records) if records else _safe_int(trace.get("attempts"))
        self._cost_attempts_total += n_attempts
        call_backoff: float | None = None
        for record in records:
            if not isinstance(record, Mapping):
                continue
            outcome = record.get("outcome")
            if isinstance(outcome, str) and outcome:
                self._cost_attempts_by_outcome[outcome] = (
                    self._cost_attempts_by_outcome.get(outcome, 0) + 1)
            for key in _BACKOFF_KEYS:
                value = _numeric(record.get(key))
                if value is not None:
                    number = _finite_float(value)
                    if number is None:
                        continue
                    call_backoff = (call_backoff or 0.0) + number
                    break
        # Track the actual source consumed (issue #91): records preferred
        # per call, trace-level keys only as that call's fallback.
        if call_backoff is not None:
            self._cost_backoff_from_records = True
        else:
            for key in _BACKOFF_TRACE_KEYS:
                value = _numeric(trace.get(key))
                if value is not None:
                    number = _finite_float(value)
                    if number is None:
                        continue
                    call_backoff = number
                    self._cost_backoff_from_trace = True
                    break
        if call_backoff is not None:
            self._cost_backoff_total_s += call_backoff
            self._cost_backoff_seen = True

        usage = trace.get("usage") if isinstance(trace.get("usage"), Mapping) else None
        if not usage:
            self._cost_attempts_without_usage += n_attempts
            return
        for field, attr in (("prompt_tokens", "_cost_prompt_tokens"),
                            ("completion_tokens", "_cost_completion_tokens"),
                            ("total_tokens", "_cost_total_tokens")):
            value = _numeric(usage.get(field))
            if value is not None:
                current = getattr(self, attr)
                setattr(self, attr, value if current is None else current + value)
        opencode = usage.get("opencode")
        if isinstance(opencode, Mapping):
            allowance = _numeric(opencode.get("allowance"))
            allowance_number = _finite_float(allowance) if allowance is not None else None
            if allowance_number is not None:
                self._cost_allowance = (
                    allowance_number if self._cost_allowance is None
                    else self._cost_allowance + allowance_number)

    # Backward-compatible callback adapters (frame_id -> turn routing).
    def on_request(self, event: Mapping[str, Any]) -> None:
        frame_id = event.get("frame_id") if isinstance(event, Mapping) else None
        turn = self._frame_turn.get(frame_id) if isinstance(frame_id, int) else None
        self.log_model_call(turn, event)

    def log_action_result(self, turn: int, action: Any, result: Any, *,
                          batch_index: int | None = None, batch_size: int | None = None,
                          diagnostic: Mapping[str, Any] | None = None,
                          simulation_s: float | None = None,
                          rehearsal_verdict: Any = None) -> None:
        """Append one ``action_result`` event.

        ``rehearsal_verdict`` is the shadow pre-execution rehearsal payload
        for move actions (``None`` when no rehearsal ran: non-move actions
        or logging inactive). It is recorded verbatim (sanitized by
        ``_append``) and never affects ``accepted`` -- execution decides.
        """
        self.actions_executed += 1
        accepted = bool(getattr(result, "accepted", False))
        if accepted:
            self.accepted_actions += 1
        self._append("action_result", turn, {
            "batch_index": batch_index,
            "batch_size": batch_size,
            "action": action,
            "accepted": accepted,
            "detail": getattr(result, "detail", None),
            "simulation_s": simulation_s,
            "rehearsal_verdict": rehearsal_verdict,
        }, diagnostic)

    def on_action_result(self, turn: int, action: Any, result: Any) -> None:
        self.log_action_result(turn, action, result)

    def record_action_image(self, turn: int, batch_index: int, frame: Any) -> dict[str, Any]:
        """Persist post-action (post-gripper) images for one executed action.

        Contract: ``record_action_image(turn, batch_index, frame) -> dict``
        where ``frame`` is a ``sim.capture()``-style frame (``rgb`` primary
        plus ``auxiliary_frames`` wrist views; mappings and bare RGB arrays
        are also accepted). Writes
        ``images/turn-NNN-batchK-post_action-{primary_workspace,wrist_auxiliary_i}.png``
        via the media helpers and always appends an ``action_image`` event
        carrying the returned refs. Never raises: per-view failures are
        recorded as ``image_error`` entries and an event-append failure as
        ``event_error``; returns ``{}`` when disabled/finished/closed.
        Successfully saved PNGs are counted in ``counts.post_action_images``.
        (Single reconciled implementation: PR #73 semantics + PR #76
        view naming/count, per issue #81.)
        """
        if not self.is_enabled or self._finished or self._events.closed:
            return {}
        views = _frame_views(frame)
        frame_id = views[0][2] if views else None
        images: list[dict[str, Any]] = []
        for view_name, rgb, view_frame_id in views:
            entry: dict[str, Any] = {"view": view_name, "frame_id": view_frame_id}
            if rgb is None:
                entry["image_error"] = "no rgb array on frame"
            else:
                try:
                    rel = (f"images/turn-{int(turn):03d}-batch{int(batch_index)}"
                           f"-post_action-{_safe_path_component(view_name)}.png")
                    entry.update({"path": rel, **save_png(self.directory / rel, rgb)})
                    self._post_action_image_count += 1
                except Exception as exc:
                    entry["image_error"] = f"{type(exc).__name__}: {exc}"
            images.append(entry)
        refs: dict[str, Any] = {
            "turn": turn,
            "batch_index": batch_index,
            "stage": "post_action",
            "frame_id": frame_id,
            "images": images,
        }
        try:
            self._append("action_image", turn, refs)
        except Exception as exc:
            refs = {**refs, "event_error": f"{type(exc).__name__}: {exc}"}
        return refs

    def record_rehearsal_overlay(self, turn: int, batch_index: int,
                                 entries: Any, verdict: Any = None) -> dict[str, Any]:
        """Persist ghost-pose rehearsal overlays for one move action.

        Contract: ``record_rehearsal_overlay(turn, batch_index, entries,
        verdict) -> dict`` where ``entries`` is a list of plain dicts
        ``{"view": name, "rgb": array|None, "ghost_bbox_px": [x0,y0,x1,y1]|None}``
        (the harness projects and annotates; this logger only persists).
        Views with an ``rgb`` array are written to
        ``images/turn-NNN-batchK-rehearsal_ghost-{view}.png``; views whose
        candidate ghost projects outside the frame carry
        ``ghost_bbox_px: None`` and no PNG. Always appends a
        ``rehearsal_overlay`` event carrying the verdict summary and the
        per-view refs. Never raises: per-view failures are recorded as
        ``image_error`` entries and an event-append failure as
        ``event_error``; returns ``{}`` when disabled/finished/closed.
        """
        if not self.is_enabled or self._finished or self._events.closed:
            return {}
        images: list[dict[str, Any]] = []
        for entry_in in entries or ():
            if not isinstance(entry_in, Mapping):
                continue
            view_name = str(entry_in.get("view") or "view")
            entry: dict[str, Any] = {
                "view": view_name,
                "ghost_bbox_px": entry_in.get("ghost_bbox_px"),
            }
            rgb = entry_in.get("rgb")
            if rgb is None:
                entry["note"] = "candidate ghost outside view (no projection)"
            else:
                try:
                    rel = (f"images/turn-{int(turn):03d}-batch{int(batch_index)}"
                           f"-rehearsal_ghost-{_safe_path_component(view_name)}.png")
                    entry.update({"path": rel, **save_png(self.directory / rel, rgb)})
                except Exception as exc:
                    entry["image_error"] = f"{type(exc).__name__}: {exc}"
            images.append(entry)
        verdict_summary: Any = None
        if isinstance(verdict, Mapping):
            verdict_summary = {
                "mode": verdict.get("mode"),
                "supported": verdict.get("supported"),
                "feasible": verdict.get("feasible"),
                "would_reject": verdict.get("would_reject"),
                "reachable": verdict.get("reachable"),
            }
        refs: dict[str, Any] = {
            "turn": turn,
            "batch_index": batch_index,
            "stage": "rehearsal",
            "verdict": verdict_summary,
            "images": images,
        }
        try:
            self._append("rehearsal_overlay", turn, refs)
        except Exception as exc:
            refs = {**refs, "event_error": f"{type(exc).__name__}: {exc}"}
        return refs

    def record_post_action_image_failure(self, turn: int, batch_index: int,
                                         error: Any) -> dict[str, Any]:
        """Persist a harness-side post-action capture/record failure (#166).

        The harness guard around ``sim.capture()``/``record_action_image``
        catches exceptions so a failure never crashes the episode; this
        is the artifact-side counterpart, appending a
        ``post_action_image_failed`` event (sanitized via ``_append``)
        carrying the reason and counting it for
        ``counts.post_action_image_failures`` in the summary -- archived
        runs can then distinguish capture-failed from feature-inactive.
        Contract: ``record_post_action_image_failure(turn, batch_index,
        error) -> dict`` where ``error`` is the caught exception (or a
        plain message). Never raises: an event-append failure is noted
        as ``event_error`` on the returned refs; returns ``{}`` when
        disabled/finished/closed (nothing is counted then).
        """
        if not self.is_enabled or self._finished or self._events.closed:
            return {}
        if isinstance(error, BaseException):
            error_type: Any = type(error).__name__
            message = str(error)
        else:
            error_type = None
            message = str(error)
        refs: dict[str, Any] = {
            "turn": turn,
            "batch_index": batch_index,
            "stage": "post_action",
            "error_type": error_type,
            "error": message,
        }
        self._post_action_image_failures.append(refs)
        try:
            self._append("post_action_image_failed", turn, refs)
        except Exception as exc:
            refs["event_error"] = f"{type(exc).__name__}: {exc}"
        return refs

    def record_simulator(self, simulator: Any) -> dict[str, Any]:
        """Complete the manifest's simulator keys from the constructed backend.

        The harness opens the logger before it builds the simulator (a
        construction failure must still be recorded as ``terminal_error``),
        so what the backend reports can only be read afterwards: a
        ``backend``, ``simulator_version``, or ``physics_engine`` string
        attribute on ``simulator`` replaces the pre-construction value --
        the simulator's own word wins, which also corrects a manifest whose
        ``sim_backend`` was only a guess. No backend has to declare
        ``simulator_version``: until one does, the manifest keeps ``None``
        for an alternative backend (the PyBullet package version on the
        default path). Missing or non-string attributes (the PyBullet
        ``TableSim`` declares none; its static version and engine stand)
        change nothing, and ``manifest.json`` is rewritten only when a value
        changed -- the PyBullet default path still writes it exactly once.
        Returns the applied ``{key: value}`` updates.
        """
        # Manifest key -> the attribute a backend declares (``sim_backend``
        # is the manifest's name for the simulator's ``backend``).
        updates = {}
        for key, attribute in (("sim_backend", "backend"), ("simulator_version", "simulator_version"),
                               ("physics_engine", "physics_engine")):
            value = getattr(simulator, attribute, None)
            if isinstance(value, str) and value and value != self.manifest.get(key):
                updates[key] = value
        if updates:
            self.manifest = sanitize({**self.manifest, **updates})
            _write_json(self.directory / "manifest.json", self.manifest, already_sanitized=True)
        return updates

    def log_rejection(self, turn: int, action: Any, reason: str, *,
                      feedback: str | None = None,
                      diagnostic: Mapping[str, Any] | None = None) -> None:
        self.rejected_decisions += 1
        self._append("rejection", turn, {
            "action": action,
            "accepted": False,
            "reason": reason,
            "feedback_to_model": feedback,
        }, diagnostic)
        # A rejected `done` claim is a commanded completion belief the
        # oracle/task state contradicted (provenance check 1). Deduped
        # against log_verification's warning for the same turn/claim.
        try:
            if turn not in self._done_contradiction_turns:
                warning = done_claim_contradiction(action, reason=reason)
                if warning is not None:
                    self._done_contradiction_turns.add(turn)
                    self._emit_estimate_as_fact(turn, warning)
        except Exception:  # detector is best-effort; never break logging
            pass

    def log_critic_alert(self, turn: int, alert: Any, *,
                         diagnostic: Mapping[str, Any] | None = None) -> None:
        """Persist one shadow runtime-critic alert (deep-research delta #3).

        ``alert`` is a plain payload mapping from the caller (the harness
        converts ``roboarm.critics.CriticAlert``; this package stays
        domain-independent and never imports the critics module). The event
        kind is ``critic_alert`` and the payload carries ``critic_kind``
        (the envelope ``kind`` field names the event type). Alerts are
        counted per ``critic_kind`` for the conditional ``critics`` summary
        block; unknown/missing kinds are counted under their own name when
        they are non-empty strings, else recorded without a count.
        """
        payload: dict[str, Any] = dict(alert) if isinstance(alert, Mapping) else {"alert": str(alert)}
        kind_name = payload.get("critic_kind")
        if isinstance(kind_name, str) and kind_name:
            self._critic_counts[kind_name] = self._critic_counts.get(kind_name, 0) + 1
        self._append("critic_alert", turn, payload, diagnostic)

    def record_critic_error(self, turn: int, error: Any) -> dict[str, Any]:
        """Persist a harness-side runtime-critic failure (#245).

        The harness guard around critic feed/evaluation catches exceptions
        so a critic failure never crashes the episode; this is the
        artifact-side counterpart, appending a ``critic_error`` event
        (sanitized via ``_append``) carrying the reason and counting it
        for the conditional ``critic_errors`` summary field -- archived
        runs can then distinguish critics-failed from critics-quiet/clean.
        Contract: ``record_critic_error(turn, error) -> dict`` where
        ``error`` is the caught exception (or a plain message). Never
        raises: an event-append failure is noted as ``event_error`` on
        the returned refs; returns ``{}`` when disabled/finished/closed
        (nothing is counted then).
        """
        if not self.is_enabled or self._finished or self._events.closed:
            return {}
        if isinstance(error, BaseException):
            error_type: Any = type(error).__name__
            message = str(error)
        else:
            error_type = None
            message = str(error)
        refs: dict[str, Any] = {
            "turn": turn,
            "error_type": error_type,
            "error": message,
            "shadow_only": True,
            "model_visible": False,
        }
        self._critic_error_count += 1
        try:
            self._append("critic_error", turn, refs)
        except Exception as exc:
            refs["event_error"] = f"{type(exc).__name__}: {exc}"
        return refs

    def log_verification(self, turn: int, action: Any, verification: Any, *,
                         diagnostic: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"verification": verification, "action": action}
        data = sanitize(verification)
        if isinstance(data, Mapping):
            payload["success"] = bool(data.get("success"))
            payload["distance_cm"] = data.get("distance_cm")
            payload["detail"] = data.get("detail")
        self._append("verification", turn, payload, diagnostic)
        # Oracle verdict contradicts a `done` claim (provenance check
        # 1): the claimed goal stays `commanded`, the verdict/distance
        # are `measured` -- never merge them into one "fact".
        try:
            # Same per-turn dedupe guard as log_rejection (#248): at
            # most one done_claim_contradicted warning per turn,
            # regardless of whether verification or rejection reports
            # the claim first, or a verification repeats.
            if turn not in self._done_contradiction_turns:
                if isinstance(data, Mapping):
                    success = data.get("success")
                    detail = data.get("detail")
                    distance = data.get("distance_cm")
                else:
                    success = getattr(verification, "success", None)
                    detail = getattr(verification, "detail", None)
                    distance = getattr(verification, "distance_cm", None)
                warning = done_claim_contradiction(
                    action, verification_success=success,
                    verification_detail=detail, verification_distance_cm=distance)
                if warning is not None:
                    self._done_contradiction_turns.add(turn)
                    self._emit_estimate_as_fact(turn, warning)
        except Exception:  # detector is best-effort; never break logging
            pass

    # -- terminal summary ---------------------------------------------------
    def finish(self, *, success: bool, outcome_kind: str, verification: Any = None,
               error: Any = None, wall_seconds: float | None = None,
               timings: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self._finished and self._summary is not None:
            return self._summary
        if isinstance(error, BaseException):
            error_type = type(error).__name__
            error_message = str(error)
        elif error is not None:
            error_type, error_message = None, str(error)
        else:
            error_type = error_message = None

        verification_data = sanitize(verification) if verification is not None else None
        # #150: a present-but-non-list diagnostic_captures_s is dropped
        # (omitted, never fabricated/passed through verbatim); a list is
        # normalized by _diagnostic_timing_fields below, absent stays absent.
        raw_timings = dict(timings or {})
        if "diagnostic_captures_s" in raw_timings and not isinstance(
                raw_timings["diagnostic_captures_s"], (list, tuple)):
            raw_timings.pop("diagnostic_captures_s")
        summary: dict[str, Any] = {
            "task": self.manifest.get("task"),
            "task_prompt": self.manifest.get("task_prompt", self.manifest.get("task")),
            "model_id": self.manifest.get("model_id"),
            "model_modalities": self.manifest.get("model_modalities"),
            "input_modality": self.manifest.get("input_modality"),
            "structured_output": self.manifest.get("structured_output"),
            "image_enabled": self.manifest.get("image_enabled"),
            "scenario": self.manifest.get("scenario"),
            "seed": self.manifest.get("seed"),
            "variation_cm": self.manifest.get("variation_cm"),
            "max_turns": self.manifest.get("max_turns"),
            "gui": self.manifest.get("gui"),
            "sim_backend": self.manifest.get("sim_backend"),
            "simulator_version": self.manifest.get("simulator_version"),
            "physics_engine": self.manifest.get("physics_engine"),
            "remote_api_version": self.manifest.get("remote_api_version"),
            "git_revision": self.manifest.get("git_revision"),
            "started_at_utc": self.manifest.get("started_at_utc"),
            "ended_at_utc": datetime.now(timezone.utc).isoformat(),
            "success": bool(success),
            "outcome": outcome_kind,
            "outcome_kind": outcome_kind,
            "error_type": error_type,
            "error_message": error_message,
            "error": f"{error_type}: {error_message}" if error_type else error_message,
            "verification": verification_data,
            "final_distance_cm": (
                verification_data.get("distance_cm") if isinstance(verification_data, Mapping) else None),
            "counts": {
                "turns": self.turns_started,
                "observations": self.observations_logged,
                "model_requests": self.model_requests,
                "request_attempts": self.request_attempts,
                "request_retries": self.request_retries,
                "actions_executed": self.actions_executed,
                "accepted_actions": self.accepted_actions,
                "rejected_decisions": self.rejected_decisions,
                "post_action_images": self._post_action_image_count,
                "post_action_image_failures": len(self._post_action_image_failures),
                "synthesized_model_events": self._synthesized_model_events,
                "estimate_as_fact_events": self._estimate_as_fact_count,
            },
            "cost": self._cost_summary(),
            "timings": {
                **raw_timings,
                **_diagnostic_timing_fields(timings),
                "wall_seconds": wall_seconds,
                "total_model_latency_s": round(self._model_latency_total_s, 6),
            },
            "timing_notes": (
                "Phase wall-times: perception_s excludes artifact recording; "
                "simulation_s is sim.execute only; inference_s includes the "
                "request-trace callback; recording_s is artifact-writing time "
                "and overlaps the surrounding phases (non-additive); "
                "diagnostic_s is simulator ground-truth capture time. "
                "diagnostic_s is the sum of diagnostic_captures_s (each "
                "ground-truth capture, in call order; "
                "diagnostic_captures_count/diagnostic_captures_max_s are its "
                "length and maximum, max null when there were no captures)."),
            "events_file": "events.jsonl",
            "manifest_file": "manifest.json",
            "images_dir": "images",
            "sensors_dir": "sensors",
            "chat_dir": "chat",
        }
        # Shadow runtime critics: the block appears only when at least one
        # alert fired (conditional like console_file/backoff below), so
        # alert-free summaries are unchanged. All three known kinds are
        # present with zeros; any other counted kind follows in sorted order.
        if self._critic_counts:
            critics: dict[str, Any] = {
                kind: self._critic_counts.get(kind, 0)
                for kind in ("no_change", "oscillation", "grasp_retention")
            }
            for kind in sorted(self._critic_counts):
                if kind not in critics:
                    critics[kind] = self._critic_counts[kind]
            summary["critics"] = critics
        # Critic failures (#245): conditional like the critics block above,
        # so clean/critic-free summaries gain no new key.
        if self._critic_error_count:
            summary["critic_errors"] = self._critic_error_count
        # #96: surface the harness tee only when console.log was actually
        # created (the harness opens it before finish() and closes it in
        # its finally, so the file exists here exactly when teed).
        if (self.directory / "console.log").is_file():
            summary["console_file"] = "console.log"
        # Provenance schema (provenance.py): summary-level tags for the
        # oracle fields; per-event/chat tags ride in their own files.
        summary["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
        summary["provenance"] = provenance_for_event("episode_end", summary)
        sanitized_summary = sanitize(summary)
        _write_json(self.directory / "summary.json", sanitized_summary, already_sanitized=True)
        (self.directory / "summary.md").write_text(
            self._render_summary_markdown(sanitized_summary), encoding="utf-8")
        if not self._events.closed:
            self._append("episode_end", None, sanitized_summary)
        self._summary = sanitized_summary
        self._finished = True
        self.close()
        return self._summary

    def _cost_summary(self) -> dict[str, Any]:
        by_outcome = {
            outcome: self._cost_attempts_by_outcome.get(outcome, 0)
            for outcome in _KNOWN_ATTEMPT_OUTCOMES
        }
        for outcome in sorted(self._cost_attempts_by_outcome):
            if outcome not in by_outcome:
                by_outcome[outcome] = self._cost_attempts_by_outcome[outcome]
        cost: dict[str, Any] = {
            "model_requests": self.model_requests,
            "attempts_total": self._cost_attempts_total,
            "attempts_by_outcome": by_outcome,
            "attempts_ok": by_outcome.get("ok", 0),
            "attempts_http_error": by_outcome.get("http_error", 0),
            "attempts_timeout": by_outcome.get("timeout", 0),
            "attempts_transport_error": by_outcome.get("transport_error", 0),
            "attempts_invalid_response": by_outcome.get("invalid_response", 0),
            "attempts_without_usage": self._cost_attempts_without_usage,
            "prompt_tokens": self._cost_prompt_tokens,
            "completion_tokens": self._cost_completion_tokens,
            "total_tokens": self._cost_total_tokens,
            "allowance": (
                round(self._cost_allowance, 10) if self._cost_allowance is not None else None),
            "usage_redaction_note": _USAGE_REDACTION_NOTE,
        }
        if self._cost_backoff_seen:
            cost["backoff_total_s"] = round(self._cost_backoff_total_s, 6)
            cost["backoff_source"] = (
                "mixed" if (self._cost_backoff_from_records and self._cost_backoff_from_trace)
                else "attempt_records" if self._cost_backoff_from_records else "trace")
        return cost

    def _render_summary_markdown(self, summary: Mapping[str, Any]) -> str:
        counts = summary.get("counts") or {}
        timings = summary.get("timings") or {}
        verification = summary.get("verification") or {}
        cost = summary.get("cost") or {}
        by_outcome = cost.get("attempts_by_outcome") or {}
        lines = [
            "# RoboArm run summary",
            "",
            f"- Outcome: `{summary.get('outcome')}` (success={summary.get('success')})",
        ]
        if summary.get("final_distance_cm") is not None:
            lines.append(f"- Final distance to goal: {summary['final_distance_cm']} cm")
        if verification.get("detail"):
            lines.append(f"- Verification: {verification['detail']}")
        if summary.get("error"):
            lines.append(f"- Error: {summary['error']}")
        lines += [
            f"- Model: `{summary.get('model_id')}` modalities={summary.get('model_modalities')} "
            f"input={summary.get('input_modality')} structured_output={summary.get('structured_output')}",
            f"- Scenario: {summary.get('scenario')} seed={summary.get('seed')} "
            f"variation_cm={summary.get('variation_cm')} max_turns={summary.get('max_turns')} gui={summary.get('gui')}",
            f"- Simulator: `{summary.get('sim_backend')}` version={summary.get('simulator_version')} "
            f"engine={summary.get('physics_engine')} remote_api_client={summary.get('remote_api_version')}",
            f"- Git revision: {summary.get('git_revision')}",
            f"- Started: {summary.get('started_at_utc')}  Ended: {summary.get('ended_at_utc')}",
            "",
            "## Task prompt",
            "",
            str(summary.get("task_prompt") or ""),
            "",
            "## Counts and timings",
            "",
            f"- Turns: {counts.get('turns')}  Model requests: {counts.get('model_requests')}  "
            f"Request attempts: {counts.get('request_attempts')}  Retries: {counts.get('request_retries')}",
            f"- Actions executed: {counts.get('actions_executed')}  "
            f"Accepted: {counts.get('accepted_actions')}  Rejected decisions: {counts.get('rejected_decisions')}",
            f"- Wall seconds: {timings.get('wall_seconds')}  "
            f"Perception s (excl. recording): {timings.get('perception_s')}  "
            f"Inference s (incl. trace callback): {timings.get('inference_s')}  "
            f"Simulation s (execute only): {timings.get('simulation_s')}  "
            f"Recording s (overlaps phases): {timings.get('recording_s')}  "
            f"Diagnostic s: {timings.get('diagnostic_s')}  "
            f"Model latency s: {timings.get('total_model_latency_s')}",
        ]
        if "diagnostic_captures_s" in timings:
            lines.append(
                f"- Diagnostic captures: count={timings.get('diagnostic_captures_count')}  "
                f"max_s={timings.get('diagnostic_captures_max_s')}  "
                "(per-capture list in summary.json timings.diagnostic_captures_s)")
        if counts.get("synthesized_model_events"):
            lines.append(
                f"- Synthesized model events (no intent trace; system_prompt null by design): "
                f"{counts.get('synthesized_model_events')}")
        if counts.get("post_action_image_failures"):
            lines.append(
                f"- Post-action image failures (capture/record failed; "
                f"post_action_image_failed events in events.jsonl): "
                f"{counts.get('post_action_image_failures')}")
        critics = summary.get("critics") or {}
        if critics:
            lines.append(
                f"- Runtime critic alerts (shadow only, never model-visible; "
                f"critic_alert events in events.jsonl): "
                f"no_change={critics.get('no_change', 0)}  "
                f"oscillation={critics.get('oscillation', 0)}  "
                f"grasp_retention={critics.get('grasp_retention', 0)}")
        if summary.get("critic_errors"):
            lines.append(
                f"- Runtime critic errors (shadow critics failed; episode "
                f"unaffected, critic_error events in events.jsonl): "
                f"{summary['critic_errors']}")
        if counts.get("estimate_as_fact_events"):
            lines.append(
                f"- Estimate-as-fact warnings (commanded/inferred value "
                f"presented as verified fact; see legend below): "
                f"{counts.get('estimate_as_fact_events')}")
        lines += [
            "",
            "## Cost and usage",
            "",
            f"- Model requests: {cost.get('model_requests')}  "
            f"Attempts total: {cost.get('attempts_total')}  "
            f"(ok={by_outcome.get('ok', 0)}, http_error={by_outcome.get('http_error', 0)}, "
            f"timeout={by_outcome.get('timeout', 0)}, "
            f"transport_error={by_outcome.get('transport_error', 0)}, "
            f"invalid_response={by_outcome.get('invalid_response', 0)})",
            f"- Attempts without usage: {cost.get('attempts_without_usage')} "
            "(attempts on calls whose trace carried no usage -- e.g. timed-out "
            "generations the provider did not bill/report usage for)",
            f"- Tokens prompt/completion/total: {cost.get('prompt_tokens')} / "
            f"{cost.get('completion_tokens')} / {cost.get('total_tokens')} "
            "(summed over calls where each sub-field was present and numeric)",
            f"- Allowance (sum of opencode.allowance where present): {cost.get('allowance')}",
        ]
        if cost.get("backoff_total_s") is not None:
            label = _BACKOFF_SOURCE_LABELS.get(cost.get("backoff_source"), "attempt_records")
            lines.append(f"- Backoff total s (from {label}): {cost['backoff_total_s']}")
        lines += [
            f"- Usage redaction: {cost.get('usage_redaction_note')}",
            "",
            "## How to read this directory",
            "",
            "- `events.jsonl` -- append-only per-turn timeline: observation -> model_request -> "
            "action_result/rejection/verification -> episode_end.",
            "- `chat/` -- exact per-call chat history (system/user messages as sent, image "
            "parts as sha256 references to `images/`, full response message incl. any "
            "reasoning fields stored verbatim once here, parsed actions); each "
            "`model_request` event links here via `chat_file` and carries only a "
            "sha256/length `reasoning_ref` per reasoning payload in events "
            "(`reasoning_format`/`reasoning_readable` say which key and whether a "
            "human-text field exists).",
            "- `images/` -- per-turn RGB PNGs (`turn-NNN-<stage>-frameNNNN-<view>.png`) plus "
            "post-action PNGs (`turn-NNN-batchK-post_action-<view>.png`) when recorded; "
            "`sensors/` holds matching RGB/depth/segmentation `.npz` arrays.",
            "- `manifest.json` -- settings snapshot taken at episode start; `summary.json` -- this "
            "file in machine-readable form.",
            "- Events may carry `diagnostic_ground_truth` (simulator truth, "
            "`not_model_visible: true`). That section is offline diagnosis only and was never "
            "included in the model prompt or sensor summary; its `fingertips` are true AABB "
            "tips (`finger_joint_origins` are joint origins) -- see `diagnostics_schema_version` "
            "in `manifest.json` for that schema.",
            f"- {PROVENANCE_LEGEND}",
        ]
        if summary.get("console_file"):
            lines.append(
                "- `console.log` -- harness stdout for the episode (turn/action/timing "
                "lines), teed live when logging is enabled; Python stdout only "
                "(stderr and native simulator output are not captured).")
        lines.append("")
        return "\n".join(lines)


class NullRunLogger:
    """No-op logger with the identical facade surface (disabled logging)."""

    is_enabled = False
    directory = None

    def log_observation(self, *args, **kwargs):
        return None

    def log_model_call(self, *args, **kwargs):
        return None

    def log_action_result(self, *args, **kwargs):
        return None

    def log_rejection(self, *args, **kwargs):
        return None

    def log_verification(self, *args, **kwargs):
        return None

    def log_critic_alert(self, *args, **kwargs):
        return None

    def record_critic_error(self, turn, error):
        return {}

    def finish(self, *args, **kwargs):
        return None

    def on_request(self, *args, **kwargs):
        return None

    def on_action_result(self, *args, **kwargs):
        return None

    def record_action_image(self, turn, batch_index, frame):
        return {}

    def record_rehearsal_overlay(self, turn, batch_index, entries, verdict=None):
        return {}

    def record_post_action_image_failure(self, turn, batch_index, error):
        return {}

    def record_simulator(self, simulator):
        return {}

    def close(self):
        return None


NULL_LOGGER = NullRunLogger()


def create_run_logger(directory: str | Path, *, task: str, model_id: str,
                      modalities: Any = None, image_enabled: bool = True,
                      structured_output: bool = True, scenario: str = "two_object_sort",
                      seed: int = 0, variation_cm: float = 0.0, max_turns: int = 24,
                      gui: bool = False, prompt_version: str | None = None,
                      target_id: str | None = None,
                      goal_xy_cm: Any = None, sim_backend: str = "pybullet",
                      perception_mode: str = "oracle") -> RunLogger:
    """Build a logger with the standard sanitized settings manifest.

    Raises ``FileExistsError`` if ``directory`` is non-empty (see module
    docstring); callers that treat logging as optional should catch and
    fall back to ``NULL_LOGGER``.  ``sim_backend`` names the backend the
    caller is about to construct; the manifest's simulator keys default
    from it (see ``RunLogger``): PyBullet's static version and engine, or
    for a named alternative backend the engine it is configured to request
    with ``simulator_version`` ``None`` until a simulator that declares one
    is passed to ``record_simulator``.
    """
    if model_id == settings.MODEL:
        modal = sorted(settings.MODEL_INPUT_MODALITIES)
    elif modalities:
        modal = sorted(str(m) for m in modalities)
    else:
        modal = ["image", "text"] if image_enabled else ["text"]
    manifest: dict[str, Any] = {
        "task": task,
        "task_prompt": task,
        "model_id": model_id,
        "model_modalities": modal,
        "input_modality": "rgb+sensor_summary" if image_enabled else "sensor_summary_only",
        "image_enabled": bool(image_enabled),
        "structured_output": bool(structured_output),
        "prompt_version": prompt_version,
        "scenario": scenario,
        "seed": seed,
        "variation_cm": variation_cm,
        "max_turns": max_turns,
        "gui": bool(gui),
        "sim_backend": sim_backend,
        "perception_mode": perception_mode,
        "target_id": target_id,
        "goal_xy_cm": list(goal_xy_cm) if goal_xy_cm is not None else None,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "endpoint_host": urlparse(settings.BASE_URL).hostname,
        "settings": {
            "default_model": settings.MODEL,
            "default_model_input_modalities": sorted(settings.MODEL_INPUT_MODALITIES),
            "default_model_structured_output": settings.MODEL_STRUCTURED_OUTPUT,
            "require_image_input": settings.REQUIRE_IMAGE_INPUT,
            "provider_key_env_name": settings.API_KEY_ENV,  # name only; the value is never recorded
            "endpoint_host": urlparse(settings.BASE_URL).hostname,
            "model_request_policy": _model_request_policy_snapshot(),
        },
    }
    return RunLogger(directory, manifest)
