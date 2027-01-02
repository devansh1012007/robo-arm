"""Diagnostic payload labelling for run artifacts.

The logging infra is domain-independent: callers (the harness, which owns
the simulator) capture ground-truth payloads as plain dicts and pass them
in. This module only sanitizes them and stamps the offline-only label; it
never queries a simulator and never feeds anything back to a model.

Schema notes -- every field below is diagnostic only and
``not_model_visible`` (stamped here on the whole payload; never included
in any model prompt, sensor summary, or chat request):

- ``diagnostics_schema_version`` (recorded in ``manifest.json``;
  ``DIAGNOSTICS_SCHEMA_VERSION`` in this module): ``1`` denotes this
  schema -- post-PR#73 ``finger_joint_origins`` + true-tip
  ``fingertips``, footprint-gated headline clearance, symmetric
  contacts defaults. Absent from manifests written before versioning
  was added: there, ``fingertips`` without ``finger_joint_origins``
  holds joint origins (pre-PR#73 semantics) and with it holds true
  tips, so presence of the sibling section discriminates even without
  the field. Bump the constant when an old reader would misinterpret
  a new payload (rename, re-semantics, removal, null/absent contract
  change).
- ``finger_joint_origins``: world poses of finger links 9/10. These are
  joint ORIGINS, not fingertip tips; finger geometry extends several cm
  below them. Never read grasp depth from these values.
- ``fingertips``: true fingertip tips, i.e. the lowest AABB corner of
  each finger link. ``tip_z_above_table_cm`` (alias
  ``z_above_table_cm``) is that corner's height above the table;
  ``lowest_point``/``lowest_point_world_m`` give its position.
  ``tip_clearance_cm`` is tip height minus the top of the object whose
  AABB footprint contains the tip corner xy (or, failing that, lies
  within one finger-AABB width of it; strict containment wins, then
  nearest footprint edge/centre); when no footprint qualifies it and
  ``nearest_object_id``/``nearest_object_top_z_above_table_cm`` are
  ``null`` with a ``tip_clearance_note`` (negative = tip below the top,
  i.e. straddling the object). ``tip_clearance_vs_objects_cm`` is
  **ungated arithmetic** -- tip height minus *every* object's top
  regardless of position -- so far-object entries are not beneath-tip
  clearance.
  ``joint_origin_z_above_table_cm`` keeps the origin height alongside
  for reference.
- ``objects[]``: centre pose plus ``aabb`` (world min/max, workspace
  min/max, above-table min/max/top, ``size_cm``), the top-level aliases
  ``top_z_above_table_cm`` and ``size_cm``. AABB numbers are plain
  floats so sanitization passes them through unchanged. Vector
  lengths are intentionally uneven: ``min/max_workspace_cm`` are
  2-element ``[x, y]`` (z is the separate ``*_z_above_table_cm``
  scalars, matching ``workspace_cm`` everywhere), while
  ``min/max_world_m`` and ``size_cm`` are 3-element.
- ``commanded`` (only when a commanded action was passed):
  ``action`` (plain copy of the issued action), and for moves
  ``move_target`` (workspace xy, z_cm, EE target world m) plus
  ``commanded_orientation_euler_rad`` -- action-derived, tagged
  ``commanded`` in ``provenance`` (never ``measured``).
- ``gripper``: ``joint_positions`` (finger joint angles in rad for
  links 9/10 at capture) and ``held_offset`` (held object id/body,
  centre world position, centre delta vs the end-effector target in
  world and end-effector frames; also mirrored as top-level
  ``held_offset``; ``None`` when nothing is held).
- ``contact_points``: scene-object contacts at capture (object body id,
  contact position world/workspace/above-table), capped at 32 entries
  (``contact_points_cap``) with ``contact_points_truncated`` when
  capped. Existing ``contacting_body_ids``/``contacting_object_ids``
  body-id lists are kept alongside. On query failure the lists above
  are emitted empty with cap/truncated defaults and ``contacts_error``
  records the failure (also kept in top-level ``errors``); treat
  ``contact_points_truncated`` as meaningless when ``contacts_error``
  is present.
- Sections unavailable in a given simulator degrade to per-entry
  ``*_error``/``error`` strings instead of failing capture.
- ``provenance``/``provenance_schema_version``: stamped by
  ``label_diagnostic`` (see ``provenance.py``) -- every GT section
  present tagged ``measured`` except ``commanded`` (the issued-action
  copy plus derived move target), tagged ``commanded``; ``None``-valued
  sections are untagged. Absent in older artifacts, which remain
  readable untagged.
"""
from __future__ import annotations

from typing import Any, Mapping

from .provenance import PROVENANCE_SCHEMA_VERSION, diagnostic_provenance
from .sanitize import sanitize

# Manifest stamp; bump rule in the module docstring above.
DIAGNOSTICS_SCHEMA_VERSION = 1


def label_diagnostic(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Sanitize a diagnostic payload and mark it ``not_model_visible``.

    Also stamps provenance (XR-Harness delta #1, see ``provenance.py``):
    every GT section present is tagged ``measured`` -- the payload is
    simulator physics read back by the harness, including clearance
    arithmetic derived from measured AABBs (never from perception) --
    except the ``commanded`` section (issued-action copy), tagged
    ``commanded`` (#247). Writer-owned like ``not_model_visible``: a
    caller-supplied ``provenance`` is replaced, not merged.
    """
    if payload is None:
        return None
    clean = sanitize(dict(payload))
    if isinstance(clean, dict):
        clean["not_model_visible"] = True
        clean["provenance"] = diagnostic_provenance(clean)
        clean["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
    return clean
