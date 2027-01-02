"""Perception-conditioned, bounded next-action decisions through OpenCode Go."""
import base64
import hashlib
import json
import http.client
import math
import os
import random
import struct
import urllib.error
import urllib.request
import uuid
import zlib
import time
from dataclasses import asdict, replace

from .constants import WORKSPACE_HEIGHT_CM, WORKSPACE_MAX_Z_CM, WORKSPACE_WIDTH_CM
from .settings import (
    API_KEY_ENV,
    BASE_URL,
    MODEL,
    MODEL_INPUT_MODALITIES,
    MODEL_REQUEST_MAX_ATTEMPTS,
    MODEL_REQUEST_TIMEOUT_SECONDS,
    MODEL_STRUCTURED_OUTPUT,
    REQUIRE_IMAGE_INPUT,
    load_local_env,
    model_request_policy,
)
from .perception_v2 import ObservationV2
from .types import Action, Observation, grasp_z_for_height

load_local_env()
_SESSION_ID = os.getenv("OPENCODE_SESSION_ID", "").strip() or str(uuid.uuid4())
# Backwards-compatible aliases; the canonical policy lives in roboarm.settings
# (percentile-based per-attempt timeout sequence, 3 attempts, jittered
# exponential backoff). REQUEST_TIMEOUT_SECONDS is the first attempt's
# timeout under the default policy.
REQUEST_TIMEOUT_SECONDS = MODEL_REQUEST_TIMEOUT_SECONDS
MAX_REQUEST_ATTEMPTS = MODEL_REQUEST_MAX_ATTEMPTS
PROMPT_VERSION = "bounded-rgbd-next-action-v5"
_SEGMENTATION_SCHEME_DESCRIPTIONS = {
    "pybullet_body_link": "PyBullet body IDs; -1 background",
    "coded_handle": "CoppeliaSim coded object handles; 16777215 background",
}
MAX_BATCH_ACTIONS = 5


def _summary_median_surface_cm(obj):
    """Median surface height for the sensor summary; null for legacy fakes
    without the field (and for no-valid-point estimates)."""
    median = getattr(obj, "median_surface_height_cm", None)
    return round(median, 1) if median is not None else None


def _v1_details(observation):
    return [{"id": o.object_id, "color": o.color, "workspace_cm": [round(o.x_cm, 1), round(o.y_cm, 1)],
        "height_cm": round(o.height_cm, 1), "grasp_z_cm": round(grasp_z_for_height(o.height_cm), 1),
        "width_cm": round(o.width_cm, 1), "depth_valid": o.depth_valid,
        "segmentation_id": o.segmentation_id, "confidence": round(o.confidence, 2),
        "source_frame": getattr(o, "source_frame", "primary"),
        "visible_px": getattr(o, "visible_px", 0),
        "depth_valid_fraction": round(getattr(o, "depth_valid_fraction", 1.0), 2),
        "median_surface_cm": _summary_median_surface_cm(o)} for o in observation.objects]


def _v2_object_dict(o) -> dict:
    """One receipt object (§6.4): S# id, label, geometry + uncertainty fields.

    Model-visible only — no simulator body ids / segmentation ids (§7.3 GT
    barrier). ``grasp_z_cm`` is null unless the §7.1 eligibility rule passed.
    """
    return {
        "id": o.id, "label": o.label, "label_score": round(o.label_score, 2),
        "color_attr": o.color_attr,
        "workspace_cm": [round(o.workspace_cm[0], 1), round(o.workspace_cm[1], 1)],
        "height_cm": round(o.height_cm, 1),
        "bottom_cm": round(o.bottom_cm, 1) if o.bottom_cm is not None else None,
        "thickness_cm": round(o.thickness_cm, 1) if o.thickness_cm is not None else None,
        "size_cm": [round(o.size_cm[0], 1), round(o.size_cm[1], 1)],
        "yaw_deg": round(o.yaw_deg, 1) if o.yaw_deg is not None else None,
        "grasp_z_cm": round(o.grasp_z_cm, 1) if o.grasp_z_cm is not None else None,
        "pose_uncertainty_cm": round(o.pose_uncertainty_cm, 2),
        "height_uncertainty_cm": round(o.height_uncertainty_cm, 2),
        "geometry_valid": o.geometry_valid, "visibility": o.visibility,
        "last_seen_turns_ago": o.last_seen_turns_ago,
        "source_frame": o.source_frame, "centre_source": o.centre_source,
        "geometry_quality": round(o.geometry_quality, 2),
        "image_xy_1000": list(o.image_xy_1000) if o.image_xy_1000 else None,
        "visible_px": o.visible_px,
    }


def _action_schema_text() -> str:
    """Exact action shapes shared by the v1 and v2 prompts (#254)."""
    return (
        '{"kind":"move","x_cm":number,"y_cm":number,"z_cm":number}, '
        '{"kind":"gripper","state":"open"|"closed"}, or '
        f'{{"actions":[{{"kind":"move","x_cm":number,"y_cm":number,"z_cm":number}}, '
        f'{{"kind":"gripper","state":"open"|"closed"}}, ...]}} with 1 to {MAX_BATCH_ACTIONS} actions'
    )


def _v2_prompt(force_single: bool) -> str:
    return "".join([
        "Choose actions for the simulated Franka Panda using the camera views and the perception receipt. ",
        "Images follow image_order: clean workspace camera, annotated workspace camera (S# labels drawn on the "
        "objects they name), then clean auxiliary (wrist) cameras. ",
        f"Return JSON only: {_action_schema_text()}. A batch is executed in order without another model call or image "
        "between its actions, so batch only short, predictable steps that do not need an intervening visual check. "
        "Use one action when uncertain or when you need to inspect the result. ",
        "Object ids are S# labels from THIS receipt and are drawn on the annotated image; refer to objects by "
        "their S# id. Do not invent object coordinates: use workspace_cm from the receipt. ",
        "Only objects with visibility \"visible\" and geometry_valid true may be grasped or named in done; "
        "occluded/stale objects are remembered, not measured — re-observe instead of acting on them. "
        "Treat low label_score and high pose_uncertainty_cm as unreliable: re-observe rather than grasp. ",
        "grasp_z_cm is present only when the geometry supports it (support observed at the table, sufficient "
        "thickness, low pose uncertainty); when it is null, do not substitute height_cm — re-observe from a "
        "pose that sees the object's support, or use bottom_cm/thickness_cm to reason about stacking. "
        "height_cm is the object top above the table; bottom_cm is its support height; thickness_cm is "
        "height_cm - bottom_cm. Descend and close as separate checked steps near grasp. "
        "Use the latest receipt and images as the source of truth; changes[] lists what appeared/moved/"
        "was carried/became occluded since the last turn. If a claim or action was rejected, use its feedback "
        "and return exactly one action. ",
        "Recovery mode: return exactly one action for this response. " if force_single else "",
        "Only when the requested object is visibly released at the requested destination, return "
        "{\"kind\":\"done\",\"object_id\":\"S#\",\"goal_xy_cm\":[x,y]} with the S# id from this receipt. "
        "The simulator independently verifies completion claims against physics state.",
    ])


def _v2_image_slots(observation):
    """(order_name, rgb, ref_frame) slots: clean primary, annotated primary, clean wrist."""
    frame = observation.frame
    auxiliaries = list(getattr(frame, "auxiliary_frames", ()) or ())
    annotated = {af.view: af.rgb for af in observation.annotated_frames}
    slots = [("workspace_camera_clean", frame.rgb, frame)]
    if "primary" in annotated:
        slots.append(("workspace_camera_annotated", annotated["primary"], frame))
    for index, aux in enumerate(auxiliaries):
        slots.append((f"auxiliary_camera_{index}_clean", aux.rgb, aux))
    return slots


def _backoff_delay(policy, attempt: int, rng) -> float:
    """Jittered exponential backoff: half to all of the deterministic ceiling."""
    return policy.backoff_ceiling(attempt) * (0.5 + 0.5 * rng.random())


def _rounded_latency(started) -> float | None:
    try:
        return round(float(time.perf_counter() - started), 3)
    except (TypeError, ValueError, OverflowError):
        return None


def _is_timeout_error(exc) -> bool:
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, TimeoutError):
        return True
    text = str(reason).lower()
    return "timed out" in text or "timeout" in text


HTTP_ERROR_BODY_LIMIT_CHARS = 512
# Bytes read from the error stream before decoding/truncating to chars (#84):
# a UTF-8 char is at most 4 bytes, so 2048 bytes can always yield the first
# 512 chars without splitting a multibyte sequence at the capture boundary.
HTTP_ERROR_BODY_READ_BYTES = 2048
RESPONSE_CHOICE_FIELD_LIMIT_BYTES = 2048


def _attempt_record(attempt, started, outcome, status_code, error, http_error_body=None, timeout_s=None):
    """One uniform attempt record; backoff_s_after is filled in only if this
    attempt is actually followed by a retry sleep (0.0 otherwise)."""
    return {
        "attempt": attempt,
        "timeout_s": timeout_s,
        "latency_s": _rounded_latency(started),
        "outcome": outcome,
        "status_code": status_code,
        "error": error,
        "backoff_s_after": 0.0,
        "http_error_body": http_error_body,
    }


def _redact_detail(text: str | None) -> str | None:
    if text is None:
        return None
    from .run_logging.sanitize import redact_text
    return redact_text(str(text))


def _http_error_body_text(exc):
    """First HTTP_ERROR_BODY_LIMIT_CHARS chars of an HTTP error body, or
    None when there is none. Reads HTTP_ERROR_BODY_READ_BYTES bytes, decodes
    with errors="replace", then truncates by characters (#84)."""
    try:
        read = getattr(exc, "read", None)
        if not callable(read):
            return None
        raw = read(HTTP_ERROR_BODY_READ_BYTES)
    except Exception:
        return None
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        text = bytes(raw).decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        text = raw
    else:
        try:
            text = str(raw)
        except Exception:
            return None
    truncated = text[:HTTP_ERROR_BODY_LIMIT_CHARS]
    return _redact_detail(truncated) if truncated else None


def _extract_choice_message(body):
    """Validate the response envelope up to message content (#13 boundary).

    Shape-invalid (``invalid_response``) means the envelope cannot yield a
    content value: body is not a JSON object, ``choices`` is missing/not a
    non-empty array, the choice or message is not an object, ``content`` is
    missing, or content is neither a string, an object, nor a list with at
    least one text block. Failures while parsing that content as JSON or
    validating action fields afterwards are a separate invalid-action path:
    the attempt stays ``ok`` (transport and envelope shape succeeded).
    Returns (choice, message, content).
    """
    if not isinstance(body, dict):
        raise ValueError(f"response body must be a JSON object, got {type(body).__name__}")
    choices = body["choices"]
    if not isinstance(choices, list) or not choices:
        raise ValueError("response choices must be a non-empty array")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("response choice must be a JSON object")
    response_message = choice["message"]
    if not isinstance(response_message, dict):
        raise ValueError("response message must be a JSON object")
    content = response_message["content"]
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        if not parts:
            raise ValueError("response message content list contains no usable text blocks")
        content = "".join(parts)
    elif not isinstance(content, (str, dict)):
        raise ValueError(
            f"response message content must be a string or object, got {type(content).__name__}"
        )
    return choice, response_message, content


def _strict_json_safe(value):
    """Copy of a provider value with non-finite floats replaced by string
    markers ("NaN" / "Infinity" / "-Infinity"), so retained trace values
    survive json.dumps(..., allow_nan=False) (#85). Dict/list structure and
    all finite scalars are unchanged."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {key: _strict_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_safe(item) for item in value]
    return value


def _bounded_choice_value(value):
    """Strict-JSON-safe copy of a choice field, replaced by a {keys, sha256,
    length} reference when its serialized size reaches the bound. The size
    and hash are computed over the sanitized value."""
    safe_value = _strict_json_safe(value)
    try:
        encoded = json.dumps(safe_value, sort_keys=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        encoded = json.dumps(str(value), sort_keys=True).encode("utf-8")
        return {
            "keys": sorted(value) if isinstance(value, dict) else [],
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "length": len(encoded),
        }
    if len(encoded) < RESPONSE_CHOICE_FIELD_LIMIT_BYTES:
        return json.loads(encoded.decode("utf-8"))
    return {
        "keys": sorted(value) if isinstance(value, dict) else [],
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "length": len(encoded),
    }


REASONING_MESSAGE_KEYS = ("reasoning_content", "reasoning", "thinking", "reasoning_details")


def _reasoning_chars(response_message) -> int:
    """Character-length proxy for provider reasoning in a message (no blob
    retained): string fields count their length; structured values count
    their JSON serialisation length. Cheap latency-correlation signal."""
    if not isinstance(response_message, dict):
        return 0
    total = 0
    for key in REASONING_MESSAGE_KEYS:
        value = response_message.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, str):
            total += len(value)
        else:
            try:
                total += len(json.dumps(value, sort_keys=True, default=str))
            except (TypeError, ValueError):
                total += len(str(value))
    return total


def _response_choice_fields(choice):
    """choices[0] fields other than message/finish_reason (already traced
    separately), retained in bounded strict-JSON-safe form (#85)."""
    if not isinstance(choice, dict):
        return {}
    return {
        key: _bounded_choice_value(value)
        for key, value in choice.items()
        if key not in ("message", "finish_reason")
    }


def _png_bytes(rgb) -> bytes:
    """Encode uint8 RGB pixels as PNG using stdlib, avoiding image package coupling."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class InvalidModelActionError(RuntimeError):
    """Raised when the model's action payload violates the action schema."""


def _reject_nonfinite_json_constant(token: str):
    raise ValueError(f"non-standard JSON constant {token!r} is not allowed")


def _reject_duplicate_json_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _strict_json_loads(raw: str):
    return json.loads(
        raw,
        parse_constant=_reject_nonfinite_json_constant,
        object_pairs_hook=_reject_duplicate_json_keys,
    )


def _strict_finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _parse_action(result: dict, observation: Observation) -> Action:
    if not isinstance(result, dict):
        raise ValueError("each action must be a JSON object")
    kind = result["kind"]
    if kind == "done":
        extra = set(result) - {"kind", "object_id", "goal_xy_cm"}
        if extra:
            raise ValueError(f"unexpected fields in done action: {sorted(extra)}")
        raw_id = result["object_id"]
        if not isinstance(raw_id, str) or not raw_id:
            raise ValueError(f"completion object_id must be a non-empty string, got {raw_id!r}")
        object_id = raw_id
        visible_ids = set()
        for o in observation.objects:
            visibility = getattr(o, "visibility", None)
            if visibility is not None:  # v2 receipt objects: fresh + geometrically valid only
                if visibility == "visible" and getattr(o, "geometry_valid", True):
                    visible_ids.add(o.object_id)
            elif o.depth_valid:
                visible_ids.add(o.object_id)
        if object_id not in visible_ids:
            raise ValueError("completion target must be currently visible with valid depth")
        raw_goal = result["goal_xy_cm"]
        if not isinstance(raw_goal, (list, tuple)) or len(raw_goal) != 2:
            raise ValueError("goal_xy_cm must be a 2-element list of numbers")
        goal_x = _strict_finite_number(raw_goal[0], "goal_xy_cm[0]")
        goal_y = _strict_finite_number(raw_goal[1], "goal_xy_cm[1]")
        if not (0 <= goal_x <= WORKSPACE_WIDTH_CM and 0 <= goal_y <= WORKSPACE_HEIGHT_CM):
            raise ValueError(f"completion target is outside the {WORKSPACE_WIDTH_CM:g} x {WORKSPACE_HEIGHT_CM:g} cm workspace")
        return Action("done", object_id=object_id, goal_xy_cm=(goal_x, goal_y))
    if kind == "move":
        extra = set(result) - {"kind", "x_cm", "y_cm", "z_cm"}
        if extra:
            raise ValueError(f"unexpected fields in move action: {sorted(extra)}")
        x = _strict_finite_number(result["x_cm"], "x_cm")
        y = _strict_finite_number(result["y_cm"], "y_cm")
        z = _strict_finite_number(result["z_cm"], "z_cm")
        if not (0 <= x <= WORKSPACE_WIDTH_CM and 0 <= y <= WORKSPACE_HEIGHT_CM and 0 <= z <= WORKSPACE_MAX_Z_CM):
            raise ValueError("model action is outside the simulation workspace")
        return Action("move", x, y, z)
    if kind == "gripper":
        extra = set(result) - {"kind", "state"}
        if extra:
            raise ValueError(f"unexpected fields in gripper action: {sorted(extra)}")
        if result["state"] in ("open", "closed"):
            return Action("gripper", state=result["state"])
    raise ValueError("unsupported action")


def choose_actions(task: str, observation: Observation, history=(), *, model_id: str | None = None,
                   include_image: bool | None = None, structured_output: bool | None = None,
                   session_id: str | None = None, on_request=None,
                   force_single: bool = False, request_timeout_seconds: float | None = None,
                   max_request_attempts: int | None = None, sleep=None, retry_rng=None) -> tuple[Action, ...]:
    """Ask for one action or a short sequential plan grounded in this observation.

    ``on_request`` is an observer callback; if it raises, the failure is
    recorded in the trace as ``callback_error``, a warning is printed, and
    the return value / in-flight model exception is preserved unchanged.
    """
    model_id = model_id or MODEL
    if include_image is None:
        include_image = "image" in MODEL_INPUT_MODALITIES
    if REQUIRE_IMAGE_INPUT and not include_image:
        raise ValueError("RGB image input is required for VLA model requests")
    if structured_output is None:
        structured_output = MODEL_STRUCTURED_OUTPUT if model_id == MODEL else True
    load_local_env()
    key = os.getenv(API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(f"{API_KEY_ENV} is not set; configure it in the environment or .env")
    policy = model_request_policy()
    if request_timeout_seconds is not None or max_request_attempts is not None:
        # Explicit scalar request_timeout_seconds applies uniformly to every
        # attempt (backward compatible): a one-element sequence is extended
        # by ModelRequestPolicy normalisation. Without it the policy
        # sequence is kept and truncated/extended to the attempt count.
        effective_attempts = policy.max_attempts if max_request_attempts is None else max_request_attempts
        policy = replace(
            policy,
            attempt_timeouts_seconds=(
                policy.attempt_timeouts_seconds if request_timeout_seconds is None
                else (request_timeout_seconds,)
            ),
            max_attempts=effective_attempts,
        )
    # Resolved at call time so tests can patch intent.time.sleep; injectable for unit tests.
    sleep_between_attempts = time.sleep if sleep is None else sleep
    rng = random.Random() if retry_rng is None else retry_rng
    frame = observation.frame
    is_v2 = isinstance(observation, ObservationV2)
    details = ([_v2_object_dict(o) for o in observation.objects] if is_v2
               else _v1_details(observation))
    seg_scheme = getattr(frame.camera, "segmentation_scheme", None) or "pybullet_body_link"
    seg_desc = _SEGMENTATION_SCHEME_DESCRIPTIONS.get(seg_scheme, f"{seg_scheme} segmentation IDs")
    camera = {"frame_id": frame.frame_id, "captured_at": frame.captured_at,
        "width_px": frame.camera.width, "height_px": frame.camera.height,
        "depth_units": "metres camera-space Z", "segmentation_ids": seg_desc,
        "eye_m": frame.camera.eye_m, "target_m": frame.camera.target_m,
        "near_m": frame.camera.near_m, "far_m": frame.camera.far_m}
    auxiliary_frames = tuple(getattr(frame, "auxiliary_frames", ()))
    auxiliary_cameras = [{
        "frame_id": item.frame_id,
        "captured_at": item.captured_at,
        "width_px": item.camera.width,
        "height_px": item.camera.height,
        "eye_m": item.camera.eye_m,
        "target_m": item.camera.target_m,
    } for item in auxiliary_frames]
    summary = {"task": task, "recent_turns": list(history)[-6:], "camera": camera, "objects_from_rgbd_segmentation": details,
        "image_order": ["workspace_camera", *[f"auxiliary_camera_{index}" for index in range(len(auxiliary_frames))]],
        "additional_cameras": auxiliary_cameras,
        "action_limits": {"x_cm": [0, int(WORKSPACE_WIDTH_CM)], "y_cm": [0, int(WORKSPACE_HEIGHT_CM)], "z_cm": [0, int(WORKSPACE_MAX_Z_CM)]}}
    action_schema = _action_schema_text()
    prompt = "".join([
        "Choose actions for the simulated Franka Panda using the current camera view(s) and sensor summary. ",
        "Images follow image_order: the fixed workspace camera first, then each additional (auxiliary) camera in order. ",
        f"Return JSON only: {action_schema}. A batch is executed in order without another model call or image ",
        "between its actions, so batch only short, predictable steps that do not need an intervening visual check. ",
        "Use one action when uncertain or when you need to inspect the result. ",
        "Use only the observed object and task. ",
        "Do not invent object coordinates: use metric estimates from the sensor summary. Keep all moves inside stated bounds. ",
        "Grasp depth: height_cm is the estimated object top (highest visible point above the table; "
        "a lower bound when only a side face is visible, indicated by median_surface_cm well below "
        "height_cm and/or source_frame \"wrist\"). width_cm is the largest visible horizontal extent, "
        "not an exact footprint for slivers. Objects with depth_valid=false or visible_px<5 have "
        "unreliable coordinates: do not descend to or close on them; retain the last reliable "
        "pose/grasp_z_cm or back off and re-observe; grasp_z_cm in the sensor summary is the "
        "authoritative descend-to height for each object and already encodes "
        "max(height_cm, height_cm/2+3.1); do not recompute it. Descend to grasp_z_cm before closing "
        "- fingertip tips sit about 3.1 cm below commanded z_cm, so this keeps tips below the object "
        "top but above the table (height_cm/2+3.1 is only how grasp_z_cm is derived for short "
        "objects, never a separate descend target; do not substitute height_cm). Near grasp, "
        "descend and close as separate checked steps in separate responses: descend to grasp_z_cm "
        "in one response, wait for the next observation, then close in a later response. Never batch "
        "a descend to grasp_z_cm and a close in the same response, and do not close the gripper "
        "from a hover z_cm above grasp_z_cm. If the target disappears or becomes a low-confidence "
        "sliver at close approach, retain its last reliable x_cm/y_cm and grasp_z_cm from history or the "
        "earlier summary and centre with the wrist image; do not chase sliver x_cm/y_cm/height_cm, and back "
        "off and re-observe if it is lost. ",
        "Use the latest camera image and sensor summary as the source of truth; recent history can be stale. ",
        "If recent history contains a rejected action or completion claim, use its feedback to replan and do not ",
        "repeat that rejected action or claim unchanged. After a rejected action, return exactly one action, then wait ",
        "for the next observation before batching again. ",
        "Each move is settled and retried internally a bounded number of times by the simulator before ",
        "it can be rejected, so a move rejection means the target was not reached within 2 cm even ",
        "after retries: approach from a different staging pose (for example a higher hover, then ",
        "descend) instead of repeating the same target unchanged. ",
        "Recovery mode: return exactly one action for this response. " if force_single else "",
        "Only when the requested object is visibly released at the requested destination, return ",
        "{\"kind\":\"done\",\"object_id\":\"body-N\",\"goal_xy_cm\":[x,y]}. ",
        "The simulator independently verifies this completion claim against physics state. Completion claims are single actions.",
    ])
    if is_v2:
        # Receipt summary (§6.4): S# objects, relations/changes, mode stamp.
        # No segmentation/body ids anywhere (§7.3 GT barrier).
        camera_v2 = {"frame_id": frame.frame_id, "captured_at": frame.captured_at,
            "width_px": frame.camera.width, "height_px": frame.camera.height,
            "eye_m": frame.camera.eye_m, "target_m": frame.camera.target_m}
        slots_v2 = _v2_image_slots(observation)
        summary = {"task": task, "recent_turns": list(history)[-6:], "camera": camera_v2,
            "perception_mode": observation.diagnostics.get("perception_mode", "unknown"),
            "objects": details,
            "relations": [{"subject_id": r.subject_id, "predicate": r.predicate,
                           "object_id": r.object_id, "frame": r.frame,
                           "delta_cm": r.delta_cm, "confidence": r.confidence,
                           "inferred": r.inferred} for r in observation.relations],
            "changes": [{"kind": c.kind, "id": c.id, "delta_cm": c.delta_cm}
                        for c in observation.changes],
            "image_order": [name for name, _rgb, _ref in slots_v2],
            "additional_cameras": auxiliary_cameras,
            "action_limits": {"x_cm": [0, int(WORKSPACE_WIDTH_CM)], "y_cm": [0, int(WORKSPACE_HEIGHT_CM)], "z_cm": [0, int(WORKSPACE_MAX_Z_CM)]}}
        prompt = _v2_prompt(force_single)
        image_slots = slots_v2
    else:
        image_slots = [(name, item.rgb, item) for name, item in
                       zip(summary["image_order"], (frame, *auxiliary_frames))]
    image_frames = (frame, *auxiliary_frames)
    summary_text = json.dumps(summary, allow_nan=False)
    image_payloads = []
    image_refs = []
    if include_image:
        for order_name, slot_rgb, item in image_slots:
            png_data = _png_bytes(slot_rgb)
            image_payloads.append(
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                    base64.b64encode(png_data).decode("ascii")}})
            # Hash references only (never base64) so artifact loggers can link
            # this exact image to the saved per-turn PNG without duplicating it.
            shape = getattr(slot_rgb, "shape", None)
            image_refs.append({
                "type": "image_url",
                "image_order": order_name,
                "frame_id": item.frame_id,
                "width_px": int(shape[1]) if shape is not None and len(shape) >= 2 else getattr(item.camera, "width", None),
                "height_px": int(shape[0]) if shape is not None and len(shape) >= 1 else getattr(item.camera, "height", None),
                "png_byte_length": len(png_data),
                "png_sha256": hashlib.sha256(png_data).hexdigest(),
            })
    user_content = ([{"type": "text", "text": summary_text}, *image_payloads]
                    if include_image else summary_text)
    chat_messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": ([{"type": "text", "text": summary_text}, *image_refs]
                                     if include_image else summary_text)},
    ]
    payload = {"model": model_id, "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_content},
    ]}
    if structured_output:
        payload["response_format"] = {"type": "json_object"}
    request_trace = {
        "model": model_id,
        "prompt_version": PROMPT_VERSION,
        "frame_id": frame.frame_id,
        "input_mode": ("rgb_annotated_receipt_v2" if is_v2 else
                       ("rgb_multi_view_plus_sensor_summary" if len(image_frames) > 1 else "rgb_plus_sensor_summary"))
            if include_image else "sensor_summary_only",
        "view_count": len(image_slots) if include_image else 0,
        "structured_output": structured_output,
        "system_prompt": prompt,
        "user_text": summary_text,
        "sensor_summary": summary,
        "chat_request": {
            "model": model_id,
            "structured_output": structured_output,
            "input_mode": ("rgb_annotated_receipt_v2" if is_v2 else
                           ("rgb_multi_view_plus_sensor_summary" if len(image_frames) > 1 else "rgb_plus_sensor_summary"))
                if include_image else "sensor_summary_only",
            "view_count": len(image_slots) if include_image else 0,
            "image_order": list(summary["image_order"]) if include_image else [],
            "recent_turns": list(summary["recent_turns"]),
            "messages": chat_messages,
        },
        "response_message": None,
        "response_finish_reason": None,
        "response_id": None,
        "response_system_fingerprint": None,
        "system_fingerprint": None,
        "response_choice_fields": None,
        "reasoning_present": False,
        "response_reasoning_present": False,
        "completion_tokens": None,
        "reasoning_chars": 0,
        "raw_response": None,
        "parsed_action": None,
        "status_code": None,
        "attempts": 0,
        "attempt_errors": [],
        "attempt_records": [],
        "retry_count": 0,
        "request_timeout_seconds": policy.timeout_seconds,
        "attempt_timeouts_seconds": list(policy.attempt_timeouts_seconds),
        "max_attempts": policy.max_attempts,
        "backoff_base_seconds": policy.backoff_base_seconds,
        "backoff_max_seconds": policy.backoff_max_seconds,
        "worst_case_seconds": policy.worst_case_seconds,
        "latency_seconds": None,
        "usage": None,
        "error": None,
        "callback_error": None,
    }
    request = urllib.request.Request(BASE_URL.rstrip("/") + "/chat/completions", data=json.dumps(payload, allow_nan=False).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "roboarm-demo/1.0",
        "x-opencode-session": session_id or _SESSION_ID})
    request_started = time.perf_counter()
    try:
        body = None
        last_error = None
        extracted_choice = None
        extracted_message = None
        extracted_content = None
        for attempt in range(policy.max_attempts):
            request_trace["attempts"] += 1
            attempt_started = time.perf_counter()
            attempt_timeout = policy.attempt_timeout(attempt)
            try:
                with urllib.request.urlopen(request, timeout=attempt_timeout) as response:
                    status = getattr(response, "status", 200)
                    request_trace["status_code"] = status if isinstance(status, int) else 200
                    raw_body = response.read()
                try:
                    raw_text = raw_body.decode("utf-8") if isinstance(raw_body, (bytes, bytearray)) else raw_body
                    body = json.loads(raw_text, object_pairs_hook=_reject_duplicate_json_keys)
                except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError, TypeError) as exc:
                    err_detail = _redact_detail(f"{type(exc).__name__}: {exc}")
                    request_trace["attempt_records"].append(_attempt_record(
                        attempt + 1, attempt_started, "invalid_response",
                        request_trace["status_code"], err_detail,
                        timeout_s=attempt_timeout))
                    err_msg = _redact_detail(
                        f"model returned an invalid action: response body is not valid JSON: {exc}"
                    )
                    request_trace["error"] = err_msg
                    raise InvalidModelActionError(err_msg) from exc
                try:
                    extracted_choice, extracted_message, extracted_content = (
                        _extract_choice_message(body))
                except (KeyError, TypeError, ValueError, IndexError) as exc:
                    # Parseable JSON whose envelope cannot yield a message
                    # content is shape-invalid (#13), not a successful "ok".
                    request_trace["attempt_records"].append(_attempt_record(
                        attempt + 1, attempt_started, "invalid_response",
                        request_trace["status_code"], _redact_detail(f"{type(exc).__name__}: {exc}"),
                        timeout_s=attempt_timeout))
                    raise
                request_trace["attempt_records"].append(_attempt_record(
                    attempt + 1, attempt_started, "ok",
                    request_trace["status_code"], None, timeout_s=attempt_timeout))
                break
            except urllib.error.HTTPError as exc:
                request_trace["status_code"] = exc.code
                last_error = exc
                error_text = _redact_detail(f"HTTP {exc.code}: {exc.reason}")
                request_trace["attempt_errors"].append(error_text)
                request_trace["attempt_records"].append(_attempt_record(
                    attempt + 1, attempt_started, "http_error", exc.code,
                    error_text, http_error_body=_http_error_body_text(exc), timeout_s=attempt_timeout))
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt + 1 == policy.max_attempts:
                    break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_error = exc
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                error_text = _redact_detail(f"{type(reason).__name__}: {reason}")
                request_trace["attempt_errors"].append(error_text)
                request_trace["attempt_records"].append(_attempt_record(
                    attempt + 1, attempt_started,
                    "timeout" if _is_timeout_error(exc) else "transport_error",
                    None, error_text, timeout_s=attempt_timeout))
                if attempt + 1 == policy.max_attempts:
                    break
            delay = float(_backoff_delay(policy, attempt, rng))
            if request_trace["attempt_records"]:
                # Record the exact duration handed to the sleep wrapper.
                request_trace["attempt_records"][-1]["backoff_s_after"] = delay
            request_trace["retry_count"] += 1
            sleep_between_attempts(delay)
        request_trace["latency_seconds"] = time.perf_counter() - request_started
        if body is None:
            safe_last_error = _redact_detail(str(last_error))
            request_trace["error"] = safe_last_error
            timeouts_text = ", ".join(
                f"{policy.attempt_timeout(index):g}s" for index in range(policy.max_attempts)
            )
            budget = (
                f"after {request_trace['attempts']} attempts "
                f"(per-attempt timeouts {timeouts_text}, "
                f"nominal worst-case turn budget {policy.worst_case_seconds:g}s; "
                f"per-attempt socket timeouts, not a total deadline)"
            )
            if isinstance(last_error, urllib.error.HTTPError):
                exc = RuntimeError(f"OpenCode Go vision request failed (HTTP {last_error.code}) {budget}")
                exc.outcome_kind = "http_error"
                raise exc from last_error
            verb = "timed out" if _is_timeout_error(last_error) else "failed"
            exc = RuntimeError(f"OpenCode vision action request {verb} {budget}: {safe_last_error}")
            exc.outcome_kind = "timeout" if verb == "timed out" else "transport_error"
            raise exc from last_error
        request_trace["usage"] = _strict_json_safe(body.get("usage")) if isinstance(body, dict) else None
        _usage = request_trace["usage"]
        if isinstance(_usage, dict) and isinstance(_usage.get("completion_tokens"), int) \
                and not isinstance(_usage.get("completion_tokens"), bool):
            request_trace["completion_tokens"] = _usage["completion_tokens"]
        # Preserve the provider message object verbatim (all fields, e.g.
        # reasoning_content/tool_calls when present) for artifact logging;
        # parsing below still uses only its content, exactly as before.
        # choice/message/content were validated during the attempt loop
        # (see _extract_choice_message), so extraction cannot fail here.
        choice = extracted_choice
        response_message = extracted_message
        request_trace["response_message"] = _strict_json_safe(response_message)
        request_trace["response_finish_reason"] = choice.get("finish_reason") if isinstance(choice, dict) else None
        request_trace["response_id"] = body.get("id") if isinstance(body, dict) else None
        fingerprint = body.get("system_fingerprint") if isinstance(body, dict) else None
        if fingerprint is None and isinstance(choice, dict):
            fingerprint = choice.get("system_fingerprint")
        # Only a missing/null body fingerprint falls back to the choice
        # field; strings (including "") are retained verbatim (#86 pins
        # this). Non-finite floats are stringified for strict-JSON safety.
        fingerprint = _strict_json_safe(fingerprint)
        request_trace["response_system_fingerprint"] = fingerprint
        request_trace["system_fingerprint"] = fingerprint
        request_trace["response_choice_fields"] = _response_choice_fields(choice)
        reasoning_present = isinstance(response_message, dict) and any(
            response_message.get(key) not in (None, "", [], {})
            for key in REASONING_MESSAGE_KEYS)
        request_trace["reasoning_present"] = reasoning_present
        request_trace["response_reasoning_present"] = reasoning_present
        request_trace["reasoning_chars"] = _reasoning_chars(response_message)
        message = extracted_content
        request_trace["raw_response"] = _strict_json_safe(message)
        result = _strict_json_loads(message) if isinstance(message, str) else message
        if isinstance(result, dict) and "actions" in result:
            if set(result) != {"actions"} or not isinstance(result["actions"], list):
                raise ValueError("actions must be the only field and contain a JSON array")
            raw_actions = result["actions"]
            if not 1 <= len(raw_actions) <= MAX_BATCH_ACTIONS:
                raise ValueError(f"action batch must contain 1 to {MAX_BATCH_ACTIONS} actions")
            if force_single and len(raw_actions) != 1:
                raise ValueError("recovery mode requires exactly one action")
            actions = tuple(_parse_action(item, observation) for item in raw_actions)
            if any(item.kind == "done" for item in actions) and len(actions) != 1:
                raise ValueError("completion claims must be a single-action response")
        else:
            actions = (_parse_action(result, observation),)
        if force_single and len(actions) != 1:
            raise ValueError("recovery mode requires exactly one action")
        request_trace["parsed_actions"] = [asdict(item) for item in actions]
        if len(actions) == 1:
            request_trace["parsed_action"] = asdict(actions[0])
        return actions
    except (KeyError, TypeError, ValueError, IndexError, RecursionError) as exc:
        safe_err = _redact_detail(str(exc))
        request_trace["error"] = safe_err
        raise InvalidModelActionError(f"model returned an invalid action: {safe_err}") from exc
    finally:
        if on_request is not None:
            if request_trace["latency_seconds"] is None:
                request_trace["latency_seconds"] = time.perf_counter() - request_started
            try:
                on_request(request_trace)
            except Exception as exc:
                if request_trace.get("callback_error") is None:
                    request_trace["callback_error"] = f"{type(exc).__name__}: {exc}"
                print(f"warning: on_request callback failed: {type(exc).__name__}: {exc}")


def choose_action(task: str, observation: Observation, history=(), **kwargs) -> Action:
    """Compatibility wrapper for callers that require one action per response."""
    actions = choose_actions(task, observation, history, **kwargs)
    if len(actions) != 1:
        raise RuntimeError("model returned a batch; use choose_actions to preserve every action")
    return actions[0]
