"""Reusable model-in-the-loop RoboArm episode harness.

The CLI and benchmark adapters call :func:`run_episode`; only this module
coordinates perception, model requests, simulation actions, and verification.
Per-run logging is delegated to the standalone ``roboarm.run_logging``
package: this module issues coarse ``log_*`` commands on a logger facade
(or the no-op ``NULL_LOGGER``) and owns the simulator-side diagnostic
ground-truth capture, which runs only while a logger is enabled.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
from collections.abc import Callable, Mapping
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .backends import resolve_sim_backend, sim_factory_for, simulator_metadata
from .constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from .critics import (
    CriticRecord,
    ee_cm_from_diagnostic,
    evaluate_critics,
    held_id_from_diagnostic,
    held_object_cm_from_diagnostic,
)
from .intent import InvalidModelActionError, PROMPT_VERSION, choose_actions
from .perception import perceive
from .perception_v2 import (
    ObservationV2,
    PerceptionQuery,
    PerceptionSession,
    associate_tracks_to_bodies,
    provider_for_mode,
)
from .run_logging import NULL_LOGGER, create_run_logger, default_run_dir
from .scenarios import make_scenario, scenario_names
from .settings import (
    MODEL,
    MODEL_INPUT_MODALITIES,
    MODEL_STRUCTURED_OUTPUT,
    REQUIRE_IMAGE_INPUT,
    SIM_BACKENDS,
    SIM_BACKEND_DEFAULT,
    SIM_BACKEND_ENV,
    perception_mode as resolve_perception_mode,
    supports_image,
)
# ``TableSim`` is no longer constructed through this name (the PyBullet
# default is resolved at call time through ``roboarm.backends``), but the
# suite patches ``harness.TableSim.from_scenario`` and the spec keeps it as
# the PyBullet module global (design spec sections 3.7 and 7.10).
from .backends.common import _rehearsal_base_verdict, _unsupported_rehearsal_verdict
from .types import ActionResult
from .verification import STRICT_PLACEMENT_TOLERANCE_CM, grasp_constraint_active, verify_placement

# Cap recorded diagnostic contact points so a dense contact patch cannot
# bloat run artifacts; ``contact_points_truncated`` flags any capping.
_DIAGNOSTIC_CONTACT_POINT_CAP = 32


class _Tee:
    """Fan stdout out to the caller's stream and the run's ``console.log`` (#96).

    The artifact stream is best-effort (a full disk must never crash an
    episode -- the harness's logging invariant) and flushes per write so
    the file is live-readable mid-episode, like ``events.jsonl``; the
    caller's stream keeps plain-print semantics, including propagating
    its errors. ``console.log`` is sanitized before writing
    (scope: Python stdout only -- stderr and native PyBullet output are
    not captured); file-first ordering means the artifact copy survives
    a broken-pipe caller stdout. ``fileno`` is deliberately not
    delegated (nothing in the episode path needs it).
    """

    def __init__(self, *streams):
        self._streams = streams

    def write(self, text):
        for stream in self._streams[1:]:  # artifact file(s)
            try:
                from .run_logging.sanitize import sanitize as _sanitize_log
                safe_text = _sanitize_log(text) if isinstance(text, str) else text
                stream.write(safe_text)
                stream.flush()
            except Exception:
                pass
        self._streams[0].write(text)  # caller stdout: errors propagate as usual
        return len(text)

    def flush(self):
        for stream in self._streams[1:]:
            try:
                stream.flush()
            except Exception:
                pass
        self._streams[0].flush()

    def isatty(self):
        return bool(getattr(self._streams[0], "isatty", lambda: False)())

    @property
    def encoding(self):
        return getattr(self._streams[0], "encoding", None)


def _workspace_pose(pos_m, table_z_m: float, origin_m=None) -> dict:
    origin = WORKSPACE_ORIGIN_M if origin_m is None else origin_m
    x, y, z = float(pos_m[0]), float(pos_m[1]), float(pos_m[2])
    return {
        "world_m": [x, y, z],
        "workspace_cm": [round((x - origin[0]) * 100, 3),
                         round((y - origin[1]) * 100, 3)],
        "z_above_table_cm": round((z - table_z_m) * 100, 3),
    }


def _preview_move_verdict(sim, action) -> dict:
    """Best-effort shadow rehearsal verdict for one move (delta #2).

    Never raises and never gates execution: a simulator without
    ``preview_move``, a raising preview, or a non-dict verdict all degrade
    to an explicit verdict payload recorded in the run artifacts, and the
    real ``execute`` still decides acceptance. Called only while a run
    logger is active (the harness's no-logger => no-GT-queries invariant).
    The verdict is logging-only in this slice: the report's model-visible
    next-turn-evidence form rides the perception v2 receipt (separate PR),
    so model-visible action detail strings are intentionally unchanged.
    """
    preview = getattr(sim, "preview_move", None)
    if not callable(preview):
        return _unsupported_rehearsal_verdict(
            action, "simulator does not implement preview_move")
    try:
        verdict = preview(action)
    except Exception as exc:
        verdict = _rehearsal_base_verdict(action)
        verdict["feasible"], verdict["would_reject"] = False, True
        verdict["reachable"] = False
        verdict["reasons"] = [f"preview_move failed ({type(exc).__name__}: {exc})"]
        return verdict
    if not isinstance(verdict, dict):
        fallback = _rehearsal_base_verdict(action)
        fallback["feasible"], fallback["would_reject"] = False, True
        fallback["reachable"] = False
        fallback["reasons"] = [
            f"preview_move returned a non-dict verdict ({type(verdict).__name__})"]
        return fallback
    return verdict


def _project_ghost_bbox(camera_info, aabb_world_m, width: int, height: int):
    """Pixel bbox of the in-frame corners of a world AABB, or ``None``.

    Projects the eight AABB corners through the view/projection matrices
    (column-major, as stored on ``CameraInfo``); corners behind the camera
    or outside the frustum are dropped, so the box outlines the visible
    part of the candidate gripper volume. Malformed input degrades to
    ``None`` (no ghost drawn for that view).
    """
    try:
        view = np.asarray(camera_info.view_matrix, dtype=float).reshape((4, 4), order="F")
        projection = np.asarray(camera_info.projection_matrix, dtype=float).reshape((4, 4), order="F")
        lo = [float(v) for v in aabb_world_m[0]]
        hi = [float(v) for v in aabb_world_m[1]]
        if len(lo) != 3 or len(hi) != 3 or not width or not height:
            return None
        corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        points = []
        for corner in corners:
            clip = projection @ view @ np.array([*corner, 1.0])
            if clip[3] <= 1e-9:
                continue
            ndc = clip[:3] / clip[3]
            if abs(ndc[0]) > 1 or abs(ndc[1]) > 1 or not (-1 <= ndc[2] <= 1):
                continue
            points.append(((ndc[0] * 0.5 + 0.5) * (width - 1),
                           (0.5 - ndc[1] * 0.5) * (height - 1)))
        if not points:
            return None
        x0 = max(0, min(int(min(p[0] for p in points)), width - 1))
        x1 = max(0, min(int(max(p[0] for p in points)), width - 1))
        y0 = max(0, min(int(min(p[1] for p in points)), height - 1))
        y1 = max(0, min(int(max(p[1] for p in points)), height - 1))
        if x1 < x0 or y1 < y0:
            return None
        return [x0, y0, x1, y1]
    except Exception:
        return None


def _draw_ghost_rectangle(rgb, bbox) -> np.ndarray:
    """Copy of ``rgb`` with a 2 px magenta outline of ``bbox`` drawn on it."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    arr = np.array(arr[:, :, :3], copy=True)
    x0, y0, x1, y1 = (int(v) for v in bbox)
    color = (255, 0, 255)
    arr[y0:y1 + 1, x0:min(x0 + 2, x1 + 1)] = color
    arr[y0:y1 + 1, max(x1 - 1, x0):x1 + 1] = color
    arr[y0:min(y0 + 2, y1 + 1), x0:x1 + 1] = color
    arr[max(y1 - 1, y0):y1 + 1, x0:x1 + 1] = color
    return arr


def _ghost_overlay_entries(frame, verdict) -> list[dict]:
    """Per-view ghost entries for the run logger (primary + wrist views).

    Each entry is ``{"view", "rgb", "ghost_bbox_px"}``: ``rgb`` is the
    annotated copy when the candidate gripper AABB projects into that
    view, else ``None`` with ``ghost_bbox_px`` ``None`` (the logger
    records the miss without saving a misleading unannotated copy).
    """
    aabb = verdict.get("candidate_gripper_aabb_world_m") if isinstance(verdict, Mapping) else None
    if aabb is None:
        return []
    views = [("primary_workspace", frame)]
    for index, aux in enumerate(getattr(frame, "auxiliary_frames", ()) or ()):
        views.append((f"wrist_auxiliary_{index}", aux))
    entries = []
    for view_name, view_frame in views:
        rgb = getattr(view_frame, "rgb", None)
        info = getattr(view_frame, "camera", None)
        width = height = 0
        try:
            if rgb is not None and np.asarray(rgb).ndim >= 2:
                height, width = np.asarray(rgb).shape[:2]
            else:
                width, height = int(info.width), int(info.height)
        except Exception:
            width = height = 0
        bbox = _project_ghost_bbox(info, aabb, width, height) if info is not None else None
        if bbox is not None and rgb is not None:
            entries.append({"view": view_name, "rgb": _draw_ghost_rectangle(rgb, bbox),
                            "ghost_bbox_px": bbox})
        else:
            entries.append({"view": view_name, "rgb": None, "ghost_bbox_px": None})
    return entries


def capture_diagnostic_ground_truth(sim, commanded_action=None) -> dict:
    """Snapshot simulator truth for offline diagnosis (never model-visible).

    Owned by the harness because only it may query the sim. Best-effort:
    every failure degrades to an ``errors`` entry, and any unexpected
    exception returns an ``available: false`` payload -- capture errors
    must never crash an episode. Callers must invoke this only while a
    run logger is enabled (see ``_diagnostic`` in ``run_episode``).

    Schema highlights (all ``not_model_visible``, diagnostic only):
    ``finger_joint_origins`` are the link 9/10 joint origins (NOT tips);
    ``fingertips`` are the true tips = lowest AABB corner per finger link,
    with ``tip_z_above_table_cm`` and clearance: the headline
    ``tip_clearance_cm``/``nearest_object_*`` trio is footprint-gated (the
    object whose AABB footprint contains the tip corner xy, or failing
    that lies within one finger-AABB width of it; ``null`` plus a
    ``tip_clearance_note`` when no footprint qualifies), while
    ``tip_clearance_vs_objects_cm`` is ungated arithmetic vs every object
    top (negative = tip below the object top); ``objects`` carry
    ``aabb``/``top_z_above_table_cm``/``size_cm``; ``gripper`` carries
    finger joint positions and the held-object offset; ``contact_points``
    list scene-object contacts capped at ``_DIAGNOSTIC_CONTACT_POINT_CAP``.
    Sections whose queries are unavailable (e.g. a fake sim without
    ``getAABB``/``getJointState``) degrade to per-entry ``*_error`` fields.
    """
    try:
        return _capture_diagnostic_ground_truth(sim, commanded_action)
    except Exception as exc:
        return {
            "not_model_visible": True,
            "available": False,
            "errors": [f"capture failed: {type(exc).__name__}: {exc}"],
        }


def _capture_diagnostic_ground_truth(sim, commanded_action) -> dict:
    gt: dict = {"not_model_visible": True, "available": False}
    errors: list[str] = []
    try:
        table_z = float(getattr(sim, "table_z", TABLE_Z_M))
    except (TypeError, ValueError):
        table_z = TABLE_Z_M
    gt["table_z_m"] = table_z
    raw_origin = getattr(sim, "workspace_origin_m", WORKSPACE_ORIGIN_M)
    origin_m = WORKSPACE_ORIGIN_M if raw_origin is None else raw_origin

    def plain_action(action):
        if action is None:
            return {}
        if is_dataclass(action) and not isinstance(action, type):
            return asdict(action)
        return {"action": str(action)}

    commanded: dict = {"action": plain_action(commanded_action)}
    commanded_move = None
    if commanded_action is not None and getattr(commanded_action, "kind", None) == "move":
        try:
            x, y, z = (float(commanded_action.x_cm), float(commanded_action.y_cm),
                       float(commanded_action.z_cm))
            target_m = [origin_m[0] + x / 100, origin_m[1] + y / 100, table_z + z / 100 - 0.02]
            commanded_move = {"workspace_cm": [x, y], "z_cm": z, "ee_target_world_m": target_m}
            commanded["move_target"] = commanded_move
            commanded["commanded_orientation_euler_rad"] = [math.pi, 0.0, 0.0]
        except (TypeError, ValueError, AttributeError) as exc:
            errors.append(f"commanded move: {exc}")
    if commanded_action is not None:
        gt["commanded"] = commanded

    p = getattr(sim, "p", None)
    robot = getattr(sim, "robot", None)
    if p is None or robot is None:
        gt["errors"] = errors + ["simulator unavailable for diagnostic capture"]
        return gt
    client = getattr(sim, "client", None)

    def link_pose(link: int) -> dict:
        state = p.getLinkState(robot, link, computeForwardKinematics=True, physicsClientId=client)
        pose = _workspace_pose(state[4], table_z, origin_m)
        pose["link"] = int(link)
        return pose

    ee_pos = None
    ee_orn = None
    try:
        ee_link = int(getattr(sim, "ee_link", 11))
        ee = link_pose(ee_link)
        try:
            state = p.getLinkState(robot, ee_link, computeForwardKinematics=True, physicsClientId=client)
            ee_pos, ee_orn = state[4], state[5]
            orn = state[5]
            try:
                euler = p.getEulerFromQuaternion(orn)
            except TypeError:
                euler = p.getEulerFromQuaternion(orn, physicsClientId=client)
            ee["orientation_euler_rad"] = [float(v) for v in euler]
            ee["orientation_quat_xyzw"] = [float(v) for v in orn]
            if commanded_move is not None:
                ee["commanded_orientation_euler_rad"] = [math.pi, 0.0, 0.0]
        except Exception as exc:
            ee["orientation_error"] = f"{type(exc).__name__}: {exc}"
        if commanded_move is not None:
            target = commanded_move["ee_target_world_m"]
            ee["position_error_vs_commanded_cm"] = round(math.dist(ee["world_m"], target) * 100, 3)
            ee["delta_vs_commanded_ee_target_cm"] = [
                round((ee["world_m"][i] - target[i]) * 100, 3) for i in range(3)]
        gt["end_effector"] = ee
        gt["available"] = True
    except Exception as exc:
        errors.append(f"end_effector: {type(exc).__name__}: {exc}")

    def aabb_payload(body_id, link=-1) -> dict:
        aabb_min, aabb_max = p.getAABB(body_id, link, physicsClientId=client)
        mn = [float(v) for v in aabb_min]
        mx = [float(v) for v in aabb_max]
        return {
            "min_world_m": [round(v, 6) for v in mn],
            "max_world_m": [round(v, 6) for v in mx],
            "min_workspace_cm": [round((mn[0] - origin_m[0]) * 100, 3),
                                 round((mn[1] - origin_m[1]) * 100, 3)],
            "max_workspace_cm": [round((mx[0] - origin_m[0]) * 100, 3),
                                 round((mx[1] - origin_m[1]) * 100, 3)],
            "min_z_above_table_cm": round((mn[2] - table_z) * 100, 3),
            "max_z_above_table_cm": round((mx[2] - table_z) * 100, 3),
            "top_z_above_table_cm": round((mx[2] - table_z) * 100, 3),
            "size_cm": [round((mx[i] - mn[i]) * 100, 3) for i in range(3)],
        }

    def aabb_or_error(entry: dict, body_id, link=-1) -> dict | None:
        try:
            payload = aabb_payload(body_id, link)
        except Exception as exc:
            entry["aabb_error"] = f"{type(exc).__name__}: {exc}"
            return None
        entry["aabb"] = payload
        return payload

    objects: list[dict] = []
    # (object_id, body_id, top_z_above_table_cm, centre_workspace_cm,
    # footprint (min_workspace_cm, max_workspace_cm))
    object_tops: list[tuple] = []
    try:
        for obj in getattr(sim, "objects", ()) or ():
            try:
                body_id = int(obj.body_id)
                pos, orn = p.getBasePositionAndOrientation(body_id, physicsClientId=client)
                entry = {
                    "object_id": getattr(obj, "object_id", None),
                    "color": getattr(obj, "color", None),
                    "body_id": body_id,
                    "height_cm": getattr(obj, "height_cm", None),
                    **_workspace_pose(pos, table_z, origin_m),
                    "orientation_quat_xyzw": [float(v) for v in orn] if orn is not None else None,
                }
                payload = aabb_or_error(entry, body_id)
                if payload is not None:
                    entry["top_z_above_table_cm"] = payload["top_z_above_table_cm"]
                    entry["size_cm"] = payload["size_cm"]
                    object_tops.append((entry["object_id"], body_id,
                                        payload["top_z_above_table_cm"], entry["workspace_cm"],
                                        (payload["min_workspace_cm"], payload["max_workspace_cm"])))
                objects.append(entry)
            except Exception as exc:
                objects.append({
                    "object_id": getattr(obj, "object_id", None),
                    "body_id": getattr(obj, "body_id", None),
                    "error": f"{type(exc).__name__}: {exc}",
                })
        gt["objects"] = objects
    except Exception as exc:
        errors.append(f"objects: {type(exc).__name__}: {exc}")

    gripper_links = []
    try:
        gripper_links = [int(v) for v in (getattr(sim, "gripper_joints", None) or [9, 10])]
    except (TypeError, ValueError):
        gripper_links = [9, 10]

    # Finger links 9/10 poses are JOINT ORIGINS, not fingertip tips: the
    # finger geometry extends several cm below them. Record the origins
    # honestly under ``finger_joint_origins`` and the true tips (lowest
    # AABB corner) under ``fingertips``.
    try:
        origins: list[dict] = []
        tips: list[dict] = []
        for link in gripper_links:
            origin_entry: dict = {"link": int(link)}
            try:
                origin_entry = link_pose(int(link))
            except Exception as exc:
                origin_entry["error"] = f"{type(exc).__name__}: {exc}"
            origins.append(origin_entry)

            tip: dict = {"link": int(link)}
            if "z_above_table_cm" in origin_entry:
                tip["joint_origin_z_above_table_cm"] = origin_entry["z_above_table_cm"]
                tip["joint_origin_world_m"] = origin_entry["world_m"]
            payload = aabb_or_error(tip, robot, int(link))
            if payload is not None:
                lowest = payload["min_world_m"]
                tip_z = payload["min_z_above_table_cm"]
                tip["lowest_point_world_m"] = lowest
                tip["lowest_point"] = _workspace_pose(lowest, table_z, origin_m)
                tip["tip_z_above_table_cm"] = tip_z
                tip["z_above_table_cm"] = tip_z
                tip_xy = tip["lowest_point"]["workspace_cm"]
                # The tip point is the finger AABB min corner (#79 wont-fix);
                # the finger body extends up to its full AABB size from there,
                # so the near tier expands footprints by that size per axis.
                sx, sy = float(payload["size_cm"][0]), float(payload["size_cm"][1])
                clearance: dict = {}
                winner = None  # (rank, object_id, top_z, value)
                for order, (object_id, _body_id, top_z, centre_cm, footprint) in enumerate(object_tops):
                    value = round(tip_z - float(top_z), 3)
                    clearance[object_id if object_id is not None else _body_id] = value
                    (min_x, min_y), (max_x, max_y) = footprint
                    inside = min_x <= tip_xy[0] <= max_x and min_y <= tip_xy[1] <= max_y
                    near = (min_x - sx <= tip_xy[0] <= max_x + sx
                            and min_y - sy <= tip_xy[1] <= max_y + sy)
                    if not (inside or near):
                        continue
                    rect_dx = max(min_x - tip_xy[0], 0.0, tip_xy[0] - max_x)
                    rect_dy = max(min_y - tip_xy[1], 0.0, tip_xy[1] - max_y)
                    rank = (0 if inside else 1, math.hypot(rect_dx, rect_dy),
                            math.dist(tip_xy, centre_cm), order)
                    if winner is None or rank < winner[0]:
                        winner = (rank, object_id, top_z, value)
                tip["tip_clearance_vs_objects_cm"] = clearance
                if winner is not None:
                    tip["nearest_object_id"] = winner[1]
                    tip["nearest_object_top_z_above_table_cm"] = winner[2]
                    tip["tip_clearance_cm"] = winner[3]
                else:
                    tip["nearest_object_id"] = None
                    tip["nearest_object_top_z_above_table_cm"] = None
                    tip["tip_clearance_cm"] = None
                    tip["tip_clearance_note"] = (
                        "no object footprint contains tip xy or lies within one "
                        f"finger-AABB width ({sx:.3g} x {sy:.3g} cm) of it; "
                        "tip_clearance_cm is null (per-object dict remains "
                        "ungated arithmetic)")
            tips.append(tip)
        gt["finger_joint_origins"] = origins
        gt["fingertips"] = tips
    except Exception as exc:
        errors.append(f"fingertips: {type(exc).__name__}: {exc}")

    held = getattr(sim, "held", None)
    held_object_id = getattr(held, "object_id", None) if held is not None else None
    gt["held_object_id"] = held_object_id
    try:
        gt["grasp_constraint_active"] = grasp_constraint_active(sim)
    except Exception as exc:
        gt["grasp_constraint_active"] = None
        errors.append(f"grasp_constraint_active: {type(exc).__name__}: {exc}")

    joint_positions: list[dict] = []
    for link in gripper_links:
        joint_entry: dict = {"link": int(link), "joint_index": int(link)}
        try:
            state = p.getJointState(robot, int(link), physicsClientId=client)
            joint_entry["position_rad"] = round(float(state[0]), 6)
        except Exception as exc:
            joint_entry["error"] = f"{type(exc).__name__}: {exc}"
        joint_positions.append(joint_entry)

    held_offset = None
    if held is not None:
        held_offset = {"object_id": held_object_id, "body_id": getattr(held, "body_id", None)}
        try:
            held_body = int(held.body_id)
            hpos, horn = p.getBasePositionAndOrientation(held_body, physicsClientId=client)
            held_offset["centre_world_m"] = [round(float(v), 6) for v in hpos]
            held_offset["centre_z_above_table_cm"] = round((float(hpos[2]) - table_z) * 100, 3)
            if ee_pos is not None:
                held_offset["centre_delta_vs_end_effector_world_m"] = [
                    round(float(hpos[i]) - float(ee_pos[i]), 6) for i in range(3)]
                held_offset["centre_delta_vs_end_effector_cm"] = [
                    round((float(hpos[i]) - float(ee_pos[i])) * 100, 3) for i in range(3)]
                if ee_orn is not None:
                    try:
                        inv_pos, inv_orn = p.invertTransform(ee_pos, ee_orn)
                        rel_pos, _rel_orn = p.multiplyTransforms(inv_pos, inv_orn, hpos, horn)
                        held_offset["centre_in_end_effector_frame_m"] = [round(float(v), 6) for v in rel_pos]
                        held_offset["centre_in_end_effector_frame_cm"] = [
                            round(float(v) * 100, 3) for v in rel_pos]
                    except Exception as exc:
                        held_offset["end_effector_frame_error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            held_offset["error"] = f"{type(exc).__name__}: {exc}"
    gt["held_offset"] = held_offset
    gt["gripper"] = {
        "joint_positions": joint_positions,
        "held_object_id": held_object_id,
        "held_offset": held_offset,
    }

    try:
        contacts = p.getContactPoints(bodyA=robot, physicsClientId=client) or ()
        touching = sorted({int(c[2]) for c in contacts if len(c) > 2})
        scene_ids = {int(o.body_id) for o in (getattr(sim, "objects", ()) or ()) if hasattr(o, "body_id")}
        id_by_body = {}
        for obj in getattr(sim, "objects", ()) or ():
            if hasattr(obj, "body_id"):
                id_by_body[int(obj.body_id)] = getattr(obj, "object_id", None)
        contact_points: list[dict] = []
        truncated = False
        for contact in contacts:
            try:
                body_a = int(contact[1]) if len(contact) > 1 else None
                body_b = int(contact[2]) if len(contact) > 2 else None
            except (TypeError, ValueError, IndexError):
                continue
            if body_b not in scene_ids and body_a not in scene_ids:
                continue
            if len(contact_points) >= _DIAGNOSTIC_CONTACT_POINT_CAP:
                truncated = True
                break
            object_body = body_b if body_b in scene_ids else body_a
            point_entry: dict = {
                "object_body_id": object_body,
                "body_id": object_body,
                "object_id": id_by_body.get(object_body),
                "link_index_a": int(contact[3]) if len(contact) > 3 else None,
                "link_index_b": int(contact[4]) if len(contact) > 4 else None,
            }
            # getContactPoints tuple: (flag, bodyA, bodyB, linkA, linkB,
            # positionOnA, positionOnB, normalOnB, distance, ...).
            raw_pos = contact[6] if (object_body == body_b and len(contact) > 6) else (
                contact[5] if len(contact) > 5 else None)
            if raw_pos is not None:
                pos_list = [round(float(v), 6) for v in raw_pos]
                point_entry["contact_position_world_m"] = pos_list
                ws = _workspace_pose(pos_list, table_z, origin_m)
                point_entry["workspace_cm"] = ws["workspace_cm"]
                point_entry["z_above_table_cm"] = ws["z_above_table_cm"]
            contact_points.append(point_entry)
        gt["contacting_body_ids"] = touching
        gt["contacting_object_ids"] = [bid for bid in touching if bid in scene_ids]
        gt["contact_points"] = contact_points
        gt["contact_points_cap"] = _DIAGNOSTIC_CONTACT_POINT_CAP
        gt["contact_points_truncated"] = truncated
    except Exception as exc:
        gt["contact_points"] = []
        gt["contacting_body_ids"] = []
        gt["contacting_object_ids"] = []
        gt["contact_points_cap"] = _DIAGNOSTIC_CONTACT_POINT_CAP
        gt["contact_points_truncated"] = False
        gt["contacts_error"] = f"{type(exc).__name__}: {exc}"
        errors.append(f"contacts: {type(exc).__name__}: {exc}")

    if errors:
        gt["errors"] = errors
    return gt


def _camera_payload(info) -> dict:
    if info is None:
        return {}
    return {
        "width": getattr(info, "width", None),
        "height": getattr(info, "height", None),
        "near_m": getattr(info, "near_m", None),
        "far_m": getattr(info, "far_m", None),
        "fov_deg": getattr(info, "fov_deg", None),
        "eye_m": getattr(info, "eye_m", None),
        "target_m": getattr(info, "target_m", None),
        "view_matrix": getattr(info, "view_matrix", None),
        "projection_matrix": getattr(info, "projection_matrix", None),
        "table_z_m": getattr(info, "table_z_m", None),
        "workspace_origin_m": getattr(info, "workspace_origin_m", None),
    }


def _object_payload(obj) -> dict:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    fields = ("object_id", "color", "x_cm", "y_cm", "height_cm", "width_cm",
              "confidence", "depth_valid", "segmentation_id")
    return {name: getattr(obj, name, None) for name in fields}


def _ee_xyz_cm(sim) -> tuple[float, float, float] | None:
    """End-effector (x, y, z-above-table) in workspace cm, or None.

    Guarded: simulators without a ``read_state()`` EE report yield ``None``
    and the session simply runs without ego-motion prediction.
    """
    try:
        read_state = getattr(sim, "read_state", None) or getattr(sim, "state", None)
        state = read_state() if callable(read_state) else None
        ee = state.ee_position_m if state is not None else None
    except Exception:
        return None
    if ee is None:
        return None
    try:
        return ((float(ee[0]) - WORKSPACE_ORIGIN_M[0]) * 100.0,
                (float(ee[1]) - WORKSPACE_ORIGIN_M[1]) * 100.0,
                (float(ee[2]) - TABLE_Z_M) * 100.0)
    except (TypeError, ValueError, IndexError):
        return None


def _ee_xy_cm(sim) -> tuple[float, float] | None:
    xyz = _ee_xyz_cm(sim)
    return xyz[:2] if xyz is not None else None


def _manifest_perception_mode(perception_mode, perception_provider) -> str:
    """Mode stamped on the run manifest (#257): the provider actually used.

    An injected provider's own ``mode`` always wins over the requested
    setting (a test double manifests its true mode, never the caller's
    guess); without injection, the settings-resolved mode stands.
    """
    if perception_provider is None:
        return perception_mode
    return getattr(perception_provider, "mode", None) \
        or getattr(perception_provider, "name", None) \
        or perception_mode


def _v2_resolved_body(session, sim, track_id: str) -> int | None:
    """Scoring-side §7.3 resolution of an S# claim to a sim body id (or None).

    The only path from a model-visible S# back to a simulator body; the
    result crosses into episode control as accept/reject only.
    """
    from dataclasses import replace as _replace
    centres: dict = {}
    for obj in getattr(sim, "objects", ()) or ():
        body_id = getattr(obj, "body_id", None)
        if body_id is None:
            continue
        centre = None
        get_pose = getattr(sim, "get_body_pose", None)
        if callable(get_pose):
            try:
                pos, _quat = get_pose(body_id)
                centre = ((pos[0] - WORKSPACE_ORIGIN_M[0]) * 100.0,
                          (pos[1] - WORKSPACE_ORIGIN_M[1]) * 100.0)
            except Exception:
                centre = None
        if centre is None:
            # Spawn fallback (#264): real SimObject fields are spawn_x_cm/
            # spawn_y_cm. With no usable centre, OMIT the body (its tracks
            # resolve unresolved) — never invent a phantom (0, 0) centre.
            x_cm = getattr(obj, "x_cm", None)
            if x_cm is None:
                x_cm = getattr(obj, "spawn_x_cm", None)
            y_cm = getattr(obj, "y_cm", None)
            if y_cm is None:
                y_cm = getattr(obj, "spawn_y_cm", None)
            if x_cm is None or y_cm is None:
                continue
            centre = (float(x_cm), float(y_cm))
        centres[body_id] = centre
    view = _replace(session.scoring_view(), sim_body_centres=centres)
    return associate_tracks_to_bodies(view).body_for(track_id)


def _observation_payload(observation) -> dict:
    """Translate a perception observation into the logger's plain payload."""
    frame = getattr(observation, "frame", None)
    is_v2 = isinstance(observation, ObservationV2)

    def view_entry(name, view_frame):
        entry = {
            "view": name,
            "frame_id": getattr(view_frame, "frame_id", None),
            "rgb": getattr(view_frame, "rgb", None),
            "depth_m": getattr(view_frame, "depth_m", None),
        }
        if not is_v2:
            # v1 logs keep segmentation_ids (internal logs); the v2 model-
            # visible receipt never carries them (§7.3 GT barrier).
            entry["segmentation_ids"] = getattr(view_frame, "segmentation_ids", None)
        return entry

    views = [view_entry("primary_workspace", frame)]
    auxiliary_cameras = []
    for index, aux in enumerate(getattr(frame, "auxiliary_frames", ()) or ()):
        views.append(view_entry(f"wrist_auxiliary_{index}", aux))
        auxiliary_cameras.append({
            "frame_id": getattr(aux, "frame_id", None),
            "captured_at": getattr(aux, "captured_at", None),
            "camera": _camera_payload(getattr(aux, "camera", None)),
        })
    payload = {
        "frame_id": getattr(frame, "frame_id", None),
        "captured_at": getattr(frame, "captured_at", None),
        "objects": [_object_payload(o) for o in (getattr(observation, "objects", ()) or ())],
        "camera": _camera_payload(getattr(frame, "camera", None)),
        "auxiliary_cameras": auxiliary_cameras,
        "views": views,
    }
    if is_v2:
        payload["perception_mode"] = observation.diagnostics.get("perception_mode")
        payload["diagnostics"] = dict(observation.diagnostics)
        payload["relations"] = [dict(vars(r)) for r in observation.relations]
        payload["changes"] = [dict(vars(c)) for c in observation.changes]
    return payload


def _simulator_label(sim) -> str:
    """``backend/engine`` as the constructed simulator reports it.

    Alternative backends declare ``backend`` and ``physics_engine``; when
    omitted, defaults to ``pybullet/bullet`` (matching
    ``TableSim.physics_engine``; design spec section 7.11: the startup
    print names backend + engine). Only non-empty strings count, so a
    stand-in without the attributes -- or a ``Mock``, whose every
    attribute exists -- still yields a real label.
    """
    def text(name: str, default: str) -> str:
        value = getattr(sim, name, None)
        return value if isinstance(value, str) and value else default
    return f"{text('backend', 'pybullet')}/{text('physics_engine', 'bullet')}"


def run_episode(
    task: str,
    *,
    gui: bool = False,
    max_turns: int = 24,
    scenario: str = "two_object_sort",
    seed: int = 0,
    variation_cm: float = 0.0,
    model_id: str | None = None,
    model_supports_image: bool | None = None,
    model_modalities=None,
    structured_output: bool | None = None,
    session_id: str | None = None,
    on_request: Callable | None = None,
    on_observation: Callable | None = None,
    on_action_result: Callable | None = None,
    artifact_dir: str | Path | None = None,
    run_logger=None,
    run_recorder=None,
    sim_factory=None,
    sim_backend=None,
    perception_mode: str | None = None,
    perception_provider=None,
):
    """Run one LLM-controlled episode and return the independent placement result.

    Model IDs can be overridden for a paired evaluation, while the default ID,
    modality policy, and provider settings come from ``roboarm.settings``.
    Catalog-driven callers pass that candidate's modality metadata explicitly.

    ``sim_factory(scene, gui=gui)`` builds the simulator (the ``TableSim``
    interface); ``None`` selects the factory by ``sim_backend``, a name from
    ``roboarm.settings.SIM_BACKENDS`` -- ``None`` resolves the
    ``ROBOARM_SIM_BACKEND`` setting, PyBullet by default, whose factory
    looks ``TableSim.from_scenario`` up at call time.  An explicit
    ``sim_factory`` owns construction, so ``ROBOARM_SIM_BACKEND`` is not
    consulted for it (``sim_backend`` then only seeds the manifest's
    pre-construction guess, which the simulator's reported ``backend``
    corrects).  The simulator is built only after the model-policy
    validation, so a text-only model is rejected before any simulator is
    constructed, and a named backend with its settings is validated before
    any artifact is written.  The manifest records the backend, the engine,
    the installed remote API client version, and the simulator version
    where one is known: the PyBullet package version on the default path,
    otherwise only what the constructed simulator declares (``None``
    until the backend reports it).

    ``artifact_dir`` enables per-run logging via ``roboarm.run_logging``
    (the directory must be new/empty); ``run_logger`` (legacy alias
    ``run_recorder``) may supply a prepared logger. Without either, the
    no-op ``NULL_LOGGER`` facade is used and no diagnostic ground truth is
    captured. Logging never alters the model-visible prompt or history,
    and a logging failure warns once and falls back to the null logger.
    Terminal exceptions carry an informational ``outcome_kind`` attribute;
    their type and message are unchanged. A user ``on_request`` callback
    failure likewise warns once per turn, is recorded as ``callback_error``
    in that turn's model-request event, and does not alter the episode
    outcome (model errors, terminal outcomes).

    Shadow runtime critics (``roboarm.critics``, deep-research delta #3) are
    evaluated per executed action over records built from the diagnostic
    capture already taken for ``log_action_result``; their ``critic_alert``
    events and summary counts are recording-only and never alter acceptance,
    recovery feedback, the model-visible prompt/history, or stdout. A critic
    failure is likewise recording-only: it warns/records ``critic_error``
    once, latches critics off, and the episode continues unchanged (#245).
    """
    selected_model = model_id or MODEL
    image_enabled = (
        model_supports_image
        if model_supports_image is not None
        else supports_image(selected_model, model_modalities)
    )
    if REQUIRE_IMAGE_INPUT and not image_enabled:
        raise ValueError(f"model {selected_model!r} is text-only; RGB image input is required")
    selected_structured_output = structured_output
    if selected_structured_output is None:
        selected_structured_output = MODEL_STRUCTURED_OUTPUT if selected_model == MODEL else True
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    if not 0 <= variation_cm <= 6:
        raise ValueError("variation_cm must be between 0 and 6")
    # An explicit ``sim_factory`` owns construction, so ROBOARM_SIM_BACKEND is
    # not consulted for it (a stray value in a developer .env must not break
    # a custom-factory run, mirroring ``evaluation.evaluate_scenario``); the
    # manifest's pre-construction guess is then the PyBullet default until the
    # simulator reports its own ``backend``. An explicit ``sim_backend`` is
    # still resolved, validated, and recorded as that guess. A named backend
    # is validated together with its settings (engine) before any artifact
    # exists, like ``run_live_matrix`` and ``evaluate_matrix``.
    if sim_factory is not None and sim_backend is None:
        backend = SIM_BACKEND_DEFAULT
    else:
        backend = resolve_sim_backend(sim_backend)
        simulator_metadata(backend)

    # Perception provider selection (§6.1/§8.3): explicit argument wins, else
    # the ROBOARM_PERCEPTION_MODE setting (default "oracle" through P1, which
    # keeps this loop on the exact v1 perceive() path).
    selected_perception_mode = (perception_mode if perception_mode is not None
                                else resolve_perception_mode())
    # Manifest stamp follows the provider actually used (#257).
    manifest_perception_mode = _manifest_perception_mode(
        perception_mode if perception_provider is not None else selected_perception_mode,
        perception_provider)

    episode_started = time.perf_counter()
    scene = make_scenario(scenario, seed, variation_cm)

    logger = run_logger if run_logger is not None else run_recorder
    if logger is None and artifact_dir is not None:
        try:
            logger = create_run_logger(
                Path(artifact_dir),
                task=task,
                model_id=selected_model,
                modalities=model_modalities,
                image_enabled=image_enabled,
                structured_output=selected_structured_output,
                scenario=scenario,
                seed=seed,
                variation_cm=variation_cm,
                max_turns=max_turns,
                gui=gui,
                prompt_version=PROMPT_VERSION,
                target_id=scene.target_id,
                goal_xy_cm=scene.goal_xy_cm,
                sim_backend=backend,
                perception_mode=manifest_perception_mode,
            )
        except Exception as exc:
            print(f"warning: run artifact logging disabled for {artifact_dir}: {exc}")
            logger = None
    if logger is None:
        logger = NULL_LOGGER
    logger_directory = getattr(logger, "directory", None)

    logger_failed = False
    recording_total_s = 0.0
    diagnostic_captures_s: list[float] = []

    def _logger_active() -> bool:
        return not logger_failed and bool(getattr(logger, "is_enabled", True))

    def _emit(method: str, *args, **kwargs):
        nonlocal logger, logger_failed, recording_total_s
        if not _logger_active():
            return None
        started = time.perf_counter()
        try:
            return getattr(logger, method)(*args, **kwargs)
        except Exception as exc:
            logger_failed = True
            try:
                logger.close()
            except Exception:
                pass
            logger = NULL_LOGGER
            print(f"warning: run artifact logging failed: {exc}")
            return None
        finally:
            recording_total_s += time.perf_counter() - started

    def _diagnostic(action=None):
        # The invariant: no active logger => zero simulator GT queries, and
        # a capture failure degrades to an errors payload, never a crash.
        # Capture time is attributed to diagnostic_s (not perception/recording).
        # Each capture's duration is appended individually (#96) so the
        # summary can report count/max alongside the compat scalar sum.
        if not _logger_active():
            return None
        started = time.perf_counter()
        try:
            return capture_diagnostic_ground_truth(sim, action)
        except Exception as exc:
            return {"not_model_visible": True, "available": False,
                    "errors": [f"capture failed: {type(exc).__name__}: {exc}"]}
        finally:
            diagnostic_captures_s.append(round(time.perf_counter() - started, 6))

    def _timings(perception_s: float, inference_s: float, simulation_s: float) -> dict:
        return {
            "perception_s": round(perception_s, 6),
            "inference_s": round(inference_s, 6),
            "simulation_s": round(simulation_s, 6),
            "recording_s": round(recording_total_s, 6),
            "diagnostic_s": round(sum(diagnostic_captures_s), 6),
            "diagnostic_captures_s": list(diagnostic_captures_s),
        }

    # Tee harness stdout into the run's console.log (#96), installed only
    # for an active logger with a directory -- no-logger / disabled /
    # scripted runs keep today's stdout exactly. The tee captures the
    # caller's sys.stdout at install time, so caller-side redirection
    # (e.g. tests wrapping run_episode) still receives every line.
    # Open failure warns once on the still-unredirected stdout and the
    # episode continues without a console file.
    _console_stack = ExitStack()
    if logger_directory is not None and _logger_active():
        _console_fh = None
        try:
            _console_fh = open(Path(logger_directory) / "console.log", "w",
                               encoding="utf-8", errors="replace", buffering=1)
        except Exception as exc:
            print(f"warning: console.log disabled for {logger_directory}: {exc}")
        if _console_fh is not None:
            _console_stack.callback(_console_fh.close)  # registered first ...
            try:
                _console_stack.enter_context(
                    redirect_stdout(_Tee(sys.stdout, _console_fh)))  # ... exits last (LIFO)
            except Exception as exc:
                _console_stack.close()
                print(f"warning: console.log disabled for {logger_directory}: {exc}")
    sim = None
    perception_total_s = 0.0
    inference_total_s = 0.0
    simulation_total_s = 0.0
    episode_failed = False
    try:
        # Inside the episode try (#148): a start-print failure (e.g. a
        # broken-pipe caller stdout) must run the finally below, which
        # restores sys.stdout via _console_stack.close() and records a
        # terminal_error finish, instead of leaking the installed tee.
        if logger_directory is not None:
            print(f"run_artifacts={logger_directory}")
        sim = (sim_factory if sim_factory is not None else sim_factory_for(backend))(scene, gui=gui)
        # The logger predates the simulator (a construction failure must
        # still be recorded as terminal_error), so the backend's own
        # version/engine reach the manifest only now.  Guarded optional
        # method, like record_action_image: loggers that predate it keep
        # working, and a failure disables logging through _emit as usual.
        if callable(getattr(logger, "record_simulator", None)):
            _emit("record_simulator", sim)
        print(f"Simulation: {_simulator_label(sim)} {'GUI' if gui else 'DIRECT'}")
        perception_session = None
        if perception_provider is not None or selected_perception_mode != "oracle":
            perception_session = PerceptionSession(
                perception_provider or provider_for_mode(selected_perception_mode))
        history: list[str] = []
        last_recovery_feedback: str | None = None
        force_single_next = False
        recorded_model_turns: set[int] = set()
        # Shadow runtime critics (deep-research delta #3): pure detectors over
        # the records below, which reuse the diagnostic capture already taken
        # for the action_result event -- no new simulator queries, no stdout,
        # no prompt/history changes, and no effect on acceptance or recovery.
        # Alerts reach run artifacts only, and only through a logger that
        # implements log_critic_alert (legacy/fake loggers are skipped).
        critic_records: list[CriticRecord] = []
        critic_seq = 0
        critic_alerts_emitted = 0
        critic_failed = False

        def _note_critic_error(turn: int, exc: Exception) -> None:
            # Last-resort shadow guard (#245): extraction in roboarm.critics
            # is defensive by contract, but no critic failure may ever crash
            # or alter an episode. Warn and record once (through the
            # guarded optional ``record_critic_error`` logger method, like
            # the post-action-image failure path), then latch critics off
            # for the rest of the episode instead of failing every action.
            # Reached only from the _append_critic_record call site, and
            # _append early-returns once latched, so this runs at most once.
            nonlocal critic_failed
            critic_failed = True
            print(f"warning: runtime critic failed on turn {turn}: "
                  f"{type(exc).__name__}: {exc}")
            record_error = getattr(logger, "record_critic_error", None)
            if callable(record_error):
                try:
                    record_error(turn, exc)
                except Exception as record_exc:
                    print(f"warning: critic error recording failed: {record_exc}")

        def _evaluate_critics() -> None:
            nonlocal critic_alerts_emitted
            alerts = evaluate_critics(critic_records)
            new_alerts = alerts[critic_alerts_emitted:]
            critic_alerts_emitted = len(alerts)
            if not callable(getattr(logger, "log_critic_alert", None)):
                return
            for alert in new_alerts:
                _emit("log_critic_alert", alert.turn, {
                    "critic_kind": alert.critic_kind,
                    "confidence": alert.confidence,
                    "evidence_turns": list(alert.evidence_turns),
                    "evidence_seqs": list(alert.evidence_seqs),
                    "detail": alert.detail,
                    "metrics": alert.metrics,
                    "shadow_only": True,
                    "model_visible": False,
                })

        def _append_critic_record(turn: int, action, result, diagnostic) -> None:
            nonlocal critic_seq
            if critic_failed:
                return
            critic_seq += 1
            target = None
            if getattr(action, "kind", None) == "move":
                try:
                    target = (float(action.x_cm), float(action.y_cm), float(action.z_cm))
                except (TypeError, ValueError, AttributeError, OverflowError):
                    target = None
            held_known, held_id = held_id_from_diagnostic(diagnostic)
            critic_records.append(CriticRecord(
                turn=turn,
                seq=critic_seq,
                kind=str(getattr(action, "kind", "") or ""),
                accepted=bool(getattr(result, "accepted", False)),
                move_target_cm=target,
                gripper_state=getattr(action, "state", None) if getattr(action, "kind", None) == "gripper" else None,
                ee_cm=ee_cm_from_diagnostic(diagnostic),
                held_known=held_known,
                held_object_id=held_id,
                held_object_cm=held_object_cm_from_diagnostic(diagnostic, held_id),
            ))
            _evaluate_critics()

        def _recorder_on_request(turn: int):
            def _callback(trace) -> None:
                recorded_model_turns.add(turn)
                # Snapshot before the user callback so a mutating callback
                # cannot rewrite the persisted trace (preserves the old
                # emit-first insulation for top-level keys); the shallow
                # copy is enough — the only key we merge in afterwards is
                # callback_error itself.
                logged_trace = dict(trace) if isinstance(trace, dict) else trace
                if on_request is not None:
                    try:
                        on_request(trace)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        if isinstance(logged_trace, dict):
                            logged_trace["callback_error"] = error
                        if isinstance(trace, dict):
                            trace["callback_error"] = error
                        print(f"warning: on_request callback failed on turn {turn}: {error}")
                _emit("log_model_call", turn, logged_trace)
            return _callback

        def _synthesized_model_event(turn: int, observation, actions=(), error=None) -> None:
            if not _logger_active():
                return
            summary = {
                "task": task,
                "recent_turns": list(history),
                "objects_from_rgbd_segmentation": [
                    {"id": o.get("object_id") or o.get("id")}
                    for o in _observation_payload(observation)["objects"]],
            }
            _emit(
                "log_model_call", turn,
                {
                    "model": selected_model,
                    "frame_id": getattr(getattr(observation, "frame", None), "frame_id", None),
                    "prompt_version": PROMPT_VERSION,
                    "input_mode": "rgb_plus_sensor_summary" if image_enabled else "sensor_summary_only",
                    "view_count": 0,
                    "structured_output": selected_structured_output,
                    "attempts": 0,
                    "attempt_errors": [],
                    "attempt_records": [],
                    "retry_count": 0,
                    "latency_seconds": None,
                    "raw_response": None,
                    "response_message": None,
                    "reasoning_present": False,
                    "parsed_actions": [asdict(a) for a in actions],
                    "status_code": None,
                    "usage": None,
                    "error": error,
                    "callback_error": None,
                    "recent_turns": list(history),
                    "sensor_summary": summary,
                    "user_text": json.dumps(summary),
                    "system_prompt": None,
                    "synthesized_by_harness": True,
                },
            )

        def reject_turn(turn: int, action, reason: str) -> None:
            """Record rejected decisions and give the agent feedback next turn."""
            nonlocal history, last_recovery_feedback
            last_recovery_feedback = reason
            feedback = (
                f"turn {turn}: action={action}; rejected={reason}; "
                f"visible_objects={objects or 'none'}"
            )
            if on_action_result is not None:
                on_action_result(turn, action, ActionResult(False, reason))
            history.append(feedback)
            history = history[-6:]
            print(f"turn={turn} decision_rejected={reason}; asking model to replan")
            _emit(
                "log_rejection", turn, action, reason,
                feedback=feedback,
                diagnostic=_diagnostic(action),
            )

        for turn in range(1, max_turns + 1):
            started = time.perf_counter()
            phase = time.perf_counter()
            if perception_session is not None:
                _ee_xyz = _ee_xyz_cm(sim)
                perception_session.update_ego_motion(
                    gripper_closed=getattr(sim, "held", None) is not None,
                    ee_xy_cm=_ee_xyz[:2] if _ee_xyz is not None else None,
                    ee_z_cm=_ee_xyz[2] if _ee_xyz is not None else None)
                observation = perception_session.perceive(
                    sim.capture(), PerceptionQuery(task_text=task))
            else:
                observation = perceive(sim.capture())
            perception_s = time.perf_counter() - phase
            perception_total_s += perception_s
            if _logger_active():
                _emit(
                    "log_observation", turn, _observation_payload(observation),
                    stage="pre_action",
                    diagnostic=_diagnostic(),
                )
            if on_observation is not None:
                on_observation(turn, observation)
            if perception_session is not None:
                objects = ", ".join(
                    f"{obj.id} {obj.label}@({obj.workspace_cm[0]:.1f},{obj.workspace_cm[1]:.1f},{obj.height_cm:.1f}cm)"
                    for obj in observation.objects
                )
            else:
                objects = ", ".join(
                    f"{obj.color} id={obj.segmentation_id}@({obj.x_cm:.1f},{obj.y_cm:.1f},{obj.height_cm:.1f}cm)"
                    + ("" if getattr(obj, "depth_valid", True) else f" [depth_valid=false src={getattr(obj, 'source_frame', 'primary')}]")
                    for obj in observation.objects
                )
            print(f"turn={turn} frame={observation.frame.frame_id} objects={objects or 'no objects'}")
            phase = time.perf_counter()
            try:
                actions = choose_actions(
                    task,
                    observation,
                    history,
                    model_id=selected_model,
                    include_image=image_enabled,
                    structured_output=selected_structured_output,
                    session_id=session_id,
                    on_request=_recorder_on_request(turn),
                    force_single=force_single_next,
                )
            except RuntimeError as exc:
                message = str(exc)
                if turn not in recorded_model_turns:
                    _synthesized_model_event(turn, observation, error=message)
                if not (isinstance(exc, InvalidModelActionError) or message.startswith("model returned an invalid action:")):
                    raise
                inference_total_s += time.perf_counter() - phase
                reject_turn(turn, None, message)
                force_single_next = True
                continue
            if turn not in recorded_model_turns:
                _synthesized_model_event(turn, observation, actions=actions)
            inference_s = time.perf_counter() - phase
            inference_total_s += inference_s
            force_single_next = False
            print(f"turn={turn} planned_actions={len(actions)}")
            replan = False
            for index, action in enumerate(actions, start=1):
                if action.kind == "done":
                    expected_goal = (
                        f"expected goal ({scene.goal_xy_cm[0]:g}, {scene.goal_xy_cm[1]:g}) cm "
                        f"within {STRICT_PLACEMENT_TOLERANCE_CM:g} cm"
                    )
                    if action.object_id is None or action.goal_xy_cm is None:
                        reject_turn(
                            turn, action,
                            f"completion claim did not include an object id and target; {expected_goal}",
                        )
                        force_single_next = True
                        replan = True
                        break
                    target = next((item for item in sim.objects if item.object_id == scene.target_id), None)
                    if target is None:
                        raise ValueError(f"unknown target_id {scene.target_id!r} in simulator objects")
                    expected_visible_id = f"body-{target.body_id}"
                    if perception_session is not None:
                        # v2 path (§7.3): resolve the S# claim scoring-side;
                        # only accept/reject + a generic reason crosses back.
                        resolved_body = _v2_resolved_body(perception_session, sim, action.object_id)
                        mismatch = resolved_body != target.body_id
                        expected_visible_id = None
                    else:
                        mismatch = action.object_id != expected_visible_id
                    if mismatch:
                        if perception_session is not None:
                            reason = (
                                f"completion claim named {action.object_id}; "
                                f"claim could not be resolved to the task target — "
                                f"re-observe/re-identify from camera views; {expected_goal}"
                            )
                        elif target.body_id in {o.segmentation_id for o in observation.objects}:
                            reason = (
                                f"completion claim named {action.object_id}; "
                                f"task target is {expected_visible_id}; {expected_goal}"
                            )
                        else:
                            reason = (
                                f"completion claim named {action.object_id}; "
                                f"target is not currently visible — re-observe/re-identify from camera views; {expected_goal}"
                            )
                        reject_turn(turn, action, reason)
                        force_single_next = True
                        replan = True
                        break
                    goal_xy = action.goal_xy_cm
                    if (
                        not isinstance(goal_xy, (tuple, list))
                        or len(goal_xy) != 2
                        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in goal_xy)
                    ):
                        reject_turn(
                            turn, action,
                            f"completion claim must include a 2-element numeric goal_xy_cm; {expected_goal}",
                        )
                        force_single_next = True
                        replan = True
                        break
                    distance = ((goal_xy[0] - scene.goal_xy_cm[0]) ** 2 +
                                (goal_xy[1] - scene.goal_xy_cm[1]) ** 2) ** 0.5
                    if not (math.isfinite(distance) and distance <= STRICT_PLACEMENT_TOLERANCE_CM):
                        reject_turn(
                            turn, action,
                            f"completion claim named a goal outside the task's {STRICT_PLACEMENT_TOLERANCE_CM:g} cm tolerance; {expected_goal}",
                        )
                        force_single_next = True
                        replan = True
                        break
                    verification = verify_placement(
                        sim, scene.target_id, scene.goal_xy_cm,
                        tolerance_cm=STRICT_PLACEMENT_TOLERANCE_CM)
                    _emit(
                        "log_verification", turn, action, verification,
                        diagnostic=_diagnostic(action),
                    )
                    print(
                        f"turn={turn} action={action} verified={verification.success} detail={verification.detail} "
                        f"distance_cm={verification.distance_cm:.2f} perception_s={perception_s:.3f} "
                        f"inference_s={inference_s:.3f} total_s={time.perf_counter()-started:.3f}"
                    )
                    if not verification.success:
                        reject_turn(
                            turn, action,
                            f"completion claim rejected: {verification.detail}; {expected_goal}",
                        )
                        force_single_next = True
                        replan = True
                        break
                    _emit(
                        "finish", success=True, outcome_kind="verified_success",
                        verification=verification,
                        wall_seconds=time.perf_counter() - episode_started,
                        timings=_timings(perception_total_s, inference_total_s, simulation_total_s),
                    )
                    return verification

                phase = time.perf_counter()
                # Shadow ghost-pose rehearsal (delta #2): while logging is
                # active, preview the move first and record the verdict (and
                # a ghost overlay) as logging evidence. The verdict never
                # gates, rewrites, or short-circuits the real execute below,
                # and no model-visible detail string changes -- acceptance
                # semantics are exactly execute's, as before.
                rehearsal_verdict = None
                if action.kind == "move" and _logger_active():
                    rehearsal_verdict = _preview_move_verdict(sim, action)
                    record_rehearsal = getattr(logger, "record_rehearsal_overlay", None)
                    if callable(record_rehearsal) and (
                            rehearsal_verdict.get("candidate_gripper_aabb_world_m") is not None):
                        overlay_started = time.perf_counter()
                        try:
                            entries = _ghost_overlay_entries(sim.capture(), rehearsal_verdict)
                            if entries:
                                record_rehearsal(turn, index, entries, rehearsal_verdict)
                        except Exception as exc:
                            print(f"warning: rehearsal overlay failed: {exc}")
                        finally:
                            recording_total_s += time.perf_counter() - overlay_started
                result = sim.execute(action)
                simulation_s = time.perf_counter() - phase
                simulation_total_s += simulation_s
                diagnostic = _diagnostic(action)
                _emit(
                    "log_action_result", turn, action, result,
                    batch_index=index, batch_size=len(actions),
                    diagnostic=diagnostic,
                    simulation_s=simulation_s,
                    rehearsal_verdict=rehearsal_verdict,
                )
                try:
                    _append_critic_record(turn, action, result, diagnostic)
                except Exception as exc:
                    # Shadow critics never crash an episode (#245): the
                    # extraction layer degrades malformed diagnostics to
                    # unknown; this guard is the last resort for anything
                    # else. Outcome/acceptance/model-visible state are
                    # untouched (see _note_critic_error).
                    _note_critic_error(turn, exc)
                if action.kind == "gripper" and _logger_active():
                    # Post-action image right after the gripper moved (only
                    # gripper actions, to bound cost): fresh capture before
                    # the next batch action / turn. Best-effort via a
                    # guarded optional logger method so this works with
                    # loggers that predate it; failures never crash the
                    # episode or disable the logger. Contract:
                    # record_action_image(turn, batch_index, frame) -> dict
                    record_image = getattr(logger, "record_action_image", None)
                    if callable(record_image):
                        image_started = time.perf_counter()
                        try:
                            record_image(turn, index, sim.capture())
                        except Exception as exc:
                            print(f"warning: post-action image capture failed: {exc}")
                            # Persist the failure to the run artifacts
                            # (#166), not stdout only: a guarded optional
                            # logger method (loggers predating it keep the
                            # stdout-only warning), itself guarded so a
                            # recording failure never crashes the episode
                            # or disables the logger.
                            record_failure = getattr(
                                logger, "record_post_action_image_failure", None)
                            if callable(record_failure):
                                try:
                                    record_failure(turn, index, exc)
                                except Exception as failure_exc:
                                    print(
                                        "warning: post-action image failure "
                                        f"recording failed: {failure_exc}")
                        finally:
                            recording_total_s += time.perf_counter() - image_started
                print(
                    f"turn={turn} batch_action={index}/{len(actions)} action={action} accepted={result.accepted} "
                    f"detail={result.detail} perception_s={perception_s:.3f} inference_s={inference_s:.3f} "
                    f"simulation_s={simulation_s:.3f} total_s={time.perf_counter()-started:.3f}"
                )
                if not result.accepted:
                    reject_turn(turn, action, result.detail)
                    force_single_next = True
                    replan = True
                    break
                if on_action_result is not None:
                    on_action_result(turn, action, result)
                history.append(
                    f"turn {turn} batch_action {index}/{len(actions)}: action={action}; "
                    f"result={result.detail}; visible_objects={objects or 'none'}"
                )
                history = history[-6:]
                if gui:
                    time.sleep(0.2)
            if replan:
                continue
        reason = f"model did not complete within {max_turns} observation/action turns"
        if last_recovery_feedback:
            reason += f"; last rejected decision: {last_recovery_feedback}"
        raise RuntimeError(reason)
    except BaseException as exc:
        episode_failed = True
        outcome_kind = (
            "max_turns_exhausted"
            if isinstance(exc, RuntimeError) and str(exc).startswith("model did not complete within")
            else "terminal_error"
        )
        try:
            if isinstance(exc, Exception) and not hasattr(exc, "outcome_kind"):
                exc.outcome_kind = outcome_kind
        except Exception:
            pass
        _emit(
            "finish", success=False, outcome_kind=outcome_kind, error=exc,
            wall_seconds=time.perf_counter() - episode_started,
            timings=_timings(perception_total_s, inference_total_s, simulation_total_s),
        )
        raise
    finally:
        # Nested finally (#96): the console tee is restored on every exit
        # path even if sim.close() raises.
        try:
            try:
                if sim is not None:
                    try:
                        sim.close()
                    except Exception as exc:
                        if episode_failed:
                            print(f"warning: simulator close failed during error cleanup: {exc}")
                        else:
                            raise
            finally:
                try:
                    logger.close()
                except Exception as exc:
                    print(f"warning: run artifact close failed: {exc}")
                if logger_directory is not None:
                    print(f"run_artifacts={logger_directory}")
        finally:
            _console_stack.close()


def main() -> None:
    """Run a model episode directly from the modular harness."""
    parser = argparse.ArgumentParser(description="Run an image-conditioned RoboArm model episode")
    parser.add_argument("task", nargs="?", default="pick up the blue cube and place it near x=54 cm, y=8 cm")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--scenario", choices=scenario_names(), default="two_object_sort")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variation-cm", type=float, default=0.0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--artifact-dir", "--run-artifact-dir", dest="artifact_dir", type=Path, default=None,
                        help="directory for per-run artifacts (default: artifacts/runs/<timestamp>-<task-slug>-<rand6>/; "
                             "must be new or empty when overridden)")
    parser.add_argument("--no-run-logging", "--disable-run-logging", "--no-artifacts",
                        dest="disable_run_artifacts", action="store_true",
                        help="disable automatic per-run artifact logging")
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS),
                        help=f"simulator backend (default: {SIM_BACKEND_DEFAULT}, or the "
                             f"{SIM_BACKEND_ENV} environment variable when set)")
    args = parser.parse_args()
    if args.max_turns < 1 or not 0 <= args.variation_cm <= 6:
        parser.error("max-turns must be positive and variation-cm must be between 0 and 6")
    scene = make_scenario(args.scenario, args.seed, args.variation_cm)
    target = next(obj for obj in scene.objects if obj[0] == scene.target_id)
    print(f"model={args.model} modalities={sorted(MODEL_INPUT_MODALITIES)} target={target[0]}")
    artifact_dir = None
    if not args.disable_run_artifacts:
        artifact_dir = args.artifact_dir if args.artifact_dir is not None else default_run_dir(args.task)
    result = run_episode(
        args.task,
        gui=args.gui,
        max_turns=args.max_turns,
        scenario=args.scenario,
        seed=args.seed,
        variation_cm=args.variation_cm,
        model_id=args.model,
        artifact_dir=artifact_dir,
        sim_backend=args.sim_backend,
    )
    print(f"success={result.success} detail={result.detail}")


if __name__ == "__main__":
    main()


def __getattr__(name: str):
    if name == "TableSim":
        from .backends.pybullet.sim import TableSim
        return TableSim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
