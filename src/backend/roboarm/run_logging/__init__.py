"""Standalone per-run logging infrastructure for RoboArm.

Running scripts (``roboarm.harness``, ``roboarm.cli``, future tools) import
only this facade and issue coarse log commands; all persistence concerns
(directory layout, JSONL flushing, PNG/``.npz`` encoding, chat-history
files, secret redaction, summary rendering) live in this package::

    from roboarm.run_logging import create_run_logger, NULL_LOGGER, default_run_dir

    logger = create_run_logger(dir, task=..., model_id=..., ...)  # or NULL_LOGGER
    if logger.is_enabled:
        diagnostic = capture_ground_truth(...)   # caller-side, sim-owning code only
    logger.log_observation(turn, payload_dict, diagnostic=diagnostic)
    logger.log_model_call(turn, trace_dict)
    logger.log_action_result(turn, action, result, diagnostic=diagnostic)
    logger.finish(success=..., outcome_kind=..., ...)

With ``NULL_LOGGER`` every method is a no-op with the identical surface,
so disabled logging needs no conditionals at call sites. The package is
domain-independent: it imports no pybullet, sim, perception, intent, or
harness code, and receives only plain payloads/arrays from callers.
(``src/backend/roboarm/run_logging`` rather than ``src/backend/roboarm/logging`` to avoid any
confusion with the stdlib ``logging`` module.)
"""
from .chat_history import (
    build_chat_artifact,
    reasoning_format,
    reasoning_present,
    reasoning_readable,
)
from .diagnostics import label_diagnostic
from .media import encode_png, save_png, save_sensor_npz, sha256_hex
from .provenance import (
    COMMANDED,
    INFERRED,
    MEASURED,
    PROVENANCE_LEGEND,
    PROVENANCE_SCHEMA_VERSION,
    provenance_for_chat,
    provenance_for_event,
)
from .sanitize import json_default, redact_text, sanitize
from .session import (
    NULL_LOGGER,
    NullRunLogger,
    RunLogger,
    create_run_logger,
    default_run_dir,
    task_slug,
)

__all__ = [
    "COMMANDED",
    "INFERRED",
    "MEASURED",
    "NULL_LOGGER",
    "NullRunLogger",
    "PROVENANCE_LEGEND",
    "PROVENANCE_SCHEMA_VERSION",
    "RunLogger",
    "build_chat_artifact",
    "create_run_logger",
    "default_run_dir",
    "encode_png",
    "json_default",
    "label_diagnostic",
    "provenance_for_chat",
    "provenance_for_event",
    "reasoning_format",
    "reasoning_present",
    "reasoning_readable",
    "redact_text",
    "sanitize",
    "save_png",
    "save_sensor_npz",
    "sha256_hex",
    "task_slug",
]
