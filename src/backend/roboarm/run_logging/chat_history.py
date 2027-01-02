"""Exact chat-history artifacts for run artifacts (domain-independent).

Builds, from a plain request-trace dict supplied by the caller, the
per-call chat record a reviewing agent needs offline: the exact system
prompt and user text as sent, image parts as hash references (never
base64) linked to the saved per-turn PNGs, the structured history array,
the full provider response message object verbatim (all fields, including
``reasoning_content``/``tool_calls`` when present), and parsed actions.
Thinking fields are never fabricated: absence is recorded as
``reasoning_present: false``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping

from .provenance import PROVENANCE_SCHEMA_VERSION, provenance_for_chat
from .sanitize import json_default, sanitize

REASONING_KEYS = ("reasoning_content", "reasoning", "thinking", "reasoning_details")
# Human-text sub-fields inside a reasoning value (a bare string counts too).
_REASONING_TEXT_KEYS = ("text", "content", "reasoning", "reasoning_content", "thinking")


def reasoning_present(message: Any) -> bool:
    if not isinstance(message, Mapping):
        return False
    return any(
        key in message and message[key] not in (None, "", [], {})
        for key in REASONING_KEYS
    )


def reasoning_format(message: Any) -> str | None:
    """First present reasoning key in ``message`` (or ``None`` when absent)."""
    if not isinstance(message, Mapping):
        return None
    for key in REASONING_KEYS:
        if key in message and message[key] not in (None, "", [], {}):
            return key
    return None


def _value_has_text(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(
            isinstance(value.get(key), str) and value.get(key).strip()
            for key in _REASONING_TEXT_KEYS
        )
    if isinstance(value, (list, tuple)):
        return any(_value_has_text(item) for item in value)
    return False


def reasoning_readable(message: Any) -> bool:
    """True when any present reasoning value has a human-text field.

    Opaque provider blobs (e.g. ``reasoning_details[i].data`` with no text
    field) are not readable even though they are captured verbatim in the
    chat artifact. ``reasoning_format`` names the first present key; this
    flag is over all present keys (per-key refs stay per-key).
    """
    if not isinstance(message, Mapping):
        return False
    return any(
        key in message and message[key] not in (None, "", [], {})
        and _value_has_text(message[key])
        for key in REASONING_KEYS
    )


def reasoning_ref(key: str, value: Any, *, stored_in: Any = None) -> dict[str, Any]:
    """Hash/length reference for one reasoning payload (sanitized first).

    The sha256 is over the canonical JSON serialization of the sanitized
    value -- exactly the value stored in the chat artifact -- so a reader
    can recompute it from the chat file. Secrets never enter the ref.
    """
    cleaned = sanitize(value)
    serialized = json.dumps(cleaned, sort_keys=True, default=json_default).encode("utf-8")
    return {
        "sha256": hashlib.sha256(serialized).hexdigest(),
        "length": len(serialized),
        "format": key,
        "readable": _value_has_text(cleaned),
        "stored_in": stored_in,
    }


def _sensor_summary(trace: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = trace.get("sensor_summary")
    return summary if isinstance(summary, Mapping) else {}


def _recent_turns(trace: Mapping[str, Any], chat_request: Mapping[str, Any]) -> list:
    for source in (trace, chat_request, _sensor_summary(trace)):
        value = source.get("recent_turns") if isinstance(source, Mapping) else None
        if isinstance(value, (list, tuple)):
            return list(value)
    return []


def _object_ids(trace: Mapping[str, Any]) -> list:
    objects = _sensor_summary(trace).get("objects_from_rgbd_segmentation")
    if not isinstance(objects, (list, tuple)):
        return []
    return [o.get("id") for o in objects if isinstance(o, Mapping) and o.get("id") is not None]


def enrich_image_parts(messages: list, image_refs: list[Mapping[str, Any]]) -> None:
    """Link image parts to saved PNG refs by sha256 (issue #92 rules).

    - A part carrying a ``png_sha256`` matches only by sha: if that sha is
      not in the registry the part is left unenriched (no positional guess
      that could attach another view's PNG).
    - Positional fallback applies only to parts with no sha, in order,
      skipping refs already claimed by an earlier part.
    - Fields (``saved_path``/``view``/dimensions/byte length) are written
      only when the matched ref actually carries a non-``None`` value --
      a view whose save failed yields no ``saved_path: null`` entries.
    """
    by_sha = {ref.get("sha256"): ref for ref in image_refs if ref.get("sha256")}
    claimed: set[int] = set()
    positional = 0
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, (list, tuple)):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in ("image_url", "image"):
                continue
            sha = part.get("png_sha256")
            ref = by_sha.get(sha) if sha else None
            if ref is not None:
                claimed.add(id(ref))
            elif not sha:
                while positional < len(image_refs) and id(image_refs[positional]) in claimed:
                    positional += 1
                if positional < len(image_refs):
                    ref = image_refs[positional]
                    positional += 1
                    claimed.add(id(ref))
            if ref is None:
                continue
            for field, ref_key in (("saved_path", "path"), ("view", "view")):
                if part.get(field) is None and ref.get(ref_key) is not None:
                    part[field] = ref.get(ref_key)
            for field in ("width_px", "height_px", "png_byte_length"):
                if part.get(field) is None and ref.get(field) is not None:
                    part[field] = ref.get(field)
            if part.get("png_sha256") is None and ref.get("sha256") is not None:
                part["png_sha256"] = ref.get("sha256")


# Back-compatible private alias.
_enrich_image_parts = enrich_image_parts


def build_chat_artifact(trace: Mapping[str, Any], *, turn: int | None, call_id: str,
                        image_refs: list[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Assemble one call's chat record from a trace dict (sanitized on return)."""
    trace = dict(trace) if isinstance(trace, Mapping) else {}
    chat_request = trace.get("chat_request") if isinstance(trace.get("chat_request"), Mapping) else {}

    messages = chat_request.get("messages")
    if isinstance(messages, (list, tuple)) and messages:
        messages = copy.deepcopy(list(messages))
    else:
        # Legacy/synthesized traces: rebuild from the captured text fields.
        user_text = trace.get("user_text")
        if user_text is None and trace.get("sensor_summary") is not None:
            import json as _json
            user_text = _json.dumps(trace["sensor_summary"])
        messages = [
            {"role": "system", "content": trace.get("system_prompt")},
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
        ]
    enrich_image_parts(messages, list(image_refs or []))

    response_message = trace.get("response_message")
    response_source = "response_message" if isinstance(response_message, Mapping) else None
    if response_message is None and trace.get("raw_response") is not None:
        response_message = {"content": trace.get("raw_response")}
        response_source = "raw_response_fallback"
    has_reasoning = bool(
        trace.get("reasoning_present") if trace.get("reasoning_present") is not None else False
    ) or reasoning_present(response_message)

    # Fingerprint aliases are always equal in chat (#15): ``None`` is the
    # only fallback trigger, so a retained ``""`` never falls back. The
    # intent layer already resolved body-vs-choice precedence and bounded
    # ``response_choice_fields`` per field; chat copies both verbatim
    # (no re-bounding beyond the sanitize() on return below).
    fingerprint = trace.get("response_system_fingerprint")
    if fingerprint is None:
        fingerprint = trace.get("system_fingerprint")

    artifact: dict[str, Any] = {
        "turn": turn,
        "call_id": call_id,
        "frame_id": trace.get("frame_id"),
        "model": trace.get("model"),
        "prompt_version": trace.get("prompt_version"),
        "structured_output": trace.get("structured_output"),
        "input_mode": trace.get("input_mode"),
        "view_count": trace.get("view_count"),
        "request_messages": messages,
        "recent_turns": _recent_turns(trace, chat_request),
        "sensor_summary": _sensor_summary(trace) or None,
        "perceived_object_ids": _object_ids(trace),
        "image_order": list(chat_request.get("image_order") or _sensor_summary(trace).get("image_order") or []),
        "response_message": response_message,
        "response_message_source": response_source,
        "response_content": trace.get("raw_response"),
        "reasoning_present": has_reasoning,
        "completion_tokens": trace.get("completion_tokens")
        if trace.get("completion_tokens") is not None
        else (trace.get("usage") or {}).get("completion_tokens")
        if isinstance(trace.get("usage"), Mapping) else None,
        "reasoning_chars": trace.get("reasoning_chars") or 0,
        "reasoning_format": reasoning_format(response_message),
        "reasoning_readable": reasoning_readable(response_message),
        "finish_reason": trace.get("response_finish_reason", trace.get("finish_reason")),
        "response_id": trace.get("response_id"),
        "response_system_fingerprint": fingerprint,
        "system_fingerprint": fingerprint,
        "response_choice_fields": trace.get("response_choice_fields"),
        "synthesized_by_harness": bool(trace.get("synthesized_by_harness")),
        "usage": trace.get("usage"),
        "parsed_actions": trace.get("parsed_actions"),
        "parsed_action": trace.get("parsed_action"),
        "status_code": trace.get("status_code"),
        "attempts": trace.get("attempts"),
        "retry_count": trace.get("retry_count"),
        "attempt_errors": trace.get("attempt_errors"),
        "attempt_records": trace.get("attempt_records"),
        "latency_seconds": trace.get("latency_seconds"),
        "error": trace.get("error"),
    }
    # Provenance (see provenance.py): sensor_summary perceived fields are
    # `inferred` (incl. computed grasp_z_cm), parsed actions `commanded`.
    artifact["provenance"] = provenance_for_chat(artifact)
    artifact["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
    return sanitize(artifact)
