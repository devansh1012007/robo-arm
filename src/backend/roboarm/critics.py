"""Deterministic runtime critics over recorded episode state (shadow mode).

Deep-research delta #3 (REPORT.md 2027-01-02, section 5 item 3): Zetta-style
action-frequency runtime critics and MAESTRO-style monitor scoring, adapted
to RoboArm. The three detectors here are pure functions over per-action
records the harness already captures (commanded action, acceptance, and the
post-action diagnostic ground truth when a run logger is active). They import
no simulator or perception code and issue no simulator queries.

Shadow-first contract: alerts are recorded in run artifacts only. A critic
never changes acceptance, recovery, prompting, or any model-visible text in
this iteration; wiring an alert into model-visible feedback is a follow-up
once these thresholds have measured precision/recall against the physics
oracle (the harness already has that oracle in ``verify_placement``).

Alert ``confidence`` values are deterministic detector-strength scores
(direct measured held-state loss ranks highest, inferred slip lowest), not
measured probabilities; calibration evidence lives in ``tests/backend/test_critics.py``
(framework-level synthetic sequences plus real-``TableSim`` probes).

When no logger is active the harness captures no diagnostic ground truth, so
measured EE/held fields are unknown: the no-change and grasp-retention
detectors then cannot fire (they never guess from commanded targets), while
the oscillation detector, which reads commanded targets only, still can.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# --- no-change ---------------------------------------------------------------
# A no-change step is an accepted move whose measured end-effector (EE)
# displacement is at most NO_CHANGE_EPSILON_CM despite the command calling
# for change. Real-TableSim probe (tests/backend/test_critics.py): re-commanding the
# same target moved the EE by <= 0.002 cm, so 0.5 cm sits ~250x above repeat
# jitter and well below the simulator's 2.0 cm move-acceptance tolerance
# (TableSim.move_tolerance_m).
NO_CHANGE_EPSILON_CM = 0.5
# "Commanded far" branch: the commanded target's xy is at least this far from
# the previous measured EE xy (z is excluded cross-domain: the EE link sits
# 2 cm below the commanded z plane, see TableSim.execute). 3.0 cm = the 2.0 cm
# acceptance tolerance + epsilon + margin, so an accepted far move on the
# PyBullet backend cannot normally be a no-change step -- this branch guards
# backends/fakes whose acceptance semantics differ, and stuck-actuator faults.
NO_CHANGE_COMMAND_MIN_CM = 3.0
# Consecutive no-change steps before one alert. The repeat-command branch
# (same accepted target re-commanded, EE unmoved) is the K1 repeat-correction
# loop the report names; three repeats waste a full turn batch before firing.
NO_CHANGE_CONSECUTIVE = 3
NO_CHANGE_CONFIDENCE = 0.85

# --- oscillation -------------------------------------------------------------
# Targets within this distance are the same oscillation position: 2.0 cm
# equals the move-acceptance tolerance, so aims inside one acceptance sphere
# are indistinguishable as distinct positions. The detector watches the last
# OSCILLATION_WINDOW accepted move targets and fires when the trailing run
# alternates between exactly two positions for OSCILLATION_MIN_RUN moves
# (A-B-A-B). Edge-triggered: a continuing alternation does not re-fire.
OSCILLATION_TOLERANCE_CM = 2.0
OSCILLATION_WINDOW = 6
OSCILLATION_MIN_RUN = 4
OSCILLATION_CONFIDENCE = 0.85

# --- grasp retention ---------------------------------------------------------
# Slip = the held object's offset from the EE (object_cm - ee_cm) drifts from
# its grasp-time baseline by more than this. Real-TableSim probe: across far
# carries (21-54 cm) the offset changed by <= 0.018 cm per move (fixed grasp
# constraint), so 1.0 cm is >50x normal carry drift and half the acceptance
# tolerance. A held object reporting ``None`` without an accepted gripper-open
# is a direct loss (confidence below); a slip keeps the held flag but moves
# the object, hence the lower score.
GRASP_SLIP_DIVERGENCE_CM = 1.0
GRASP_LOSS_CONFIDENCE = 0.95
GRASP_LOSS_BELIEVED_CONFIDENCE = 0.90
GRASP_SLIP_CONFIDENCE = 0.80

CRITIC_KINDS = ("no_change", "oscillation", "grasp_retention")


@dataclass(frozen=True)
class CriticRecord:
    """One executed move/gripper action plus the state recorded for it.

    ``ee_cm``/``held_*`` are post-action measured values from the diagnostic
    ground truth already captured by the harness (``None``/unknown when no
    logger captured it). ``move_target_cm`` is the commanded target verbatim
    (workspace cm, commanded z). ``seq`` is the harness-assigned action
    sequence number across turns/batches, giving detectors a stable order
    independent of turn batching.
    """

    turn: int
    seq: int
    kind: str
    accepted: bool
    move_target_cm: tuple[float, float, float] | None = None
    gripper_state: str | None = None
    ee_cm: tuple[float, float, float] | None = None
    held_known: bool = False
    held_object_id: str | None = None
    held_object_cm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class CriticAlert:
    """One shadow-mode critic firing, ready to serialize into run artifacts."""

    critic_kind: str
    confidence: float
    turn: int
    evidence_turns: tuple[int, ...]
    evidence_seqs: tuple[int, ...]
    detail: str
    metrics: dict = field(default_factory=dict)


def _dist(a, b) -> float:
    return math.dist(a, b)


def _xy_dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _offset(obj_cm, ee_cm):
    return tuple(obj_cm[i] - ee_cm[i] for i in range(3))


# --- diagnostic extraction (plain dicts only; never raises) ------------------

def _pose_cm(entry):
    if not isinstance(entry, dict):
        return None
    workspace = entry.get("workspace_cm")
    z = entry.get("z_above_table_cm")
    if not isinstance(workspace, (list, tuple)) or len(workspace) < 2 or z is None:
        return None
    # Malformed payloads degrade to unknown, never raise (#245): string/bool
    # numbers are not measured values, huge ints overflow float(), and
    # non-finite results (NaN/Inf) must not reach the detectors.
    raw = (workspace[0], workspace[1], z)
    if any(isinstance(value, (str, bytes, bool)) for value in raw):
        return None
    try:
        pose = (float(raw[0]), float(raw[1]), float(raw[2]))
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in pose):
        return None
    return pose


def ee_cm_from_diagnostic(ground_truth) -> tuple[float, float, float] | None:
    """Measured EE ``(x, y, z_above_table)`` cm from a diagnostic capture."""
    if not isinstance(ground_truth, dict):
        return None
    return _pose_cm(ground_truth.get("end_effector"))


def held_id_from_diagnostic(ground_truth) -> tuple[bool, str | None]:
    """``(known, held_object_id)``; known iff the capture recorded the field."""
    if not isinstance(ground_truth, dict) or "held_object_id" not in ground_truth:
        return (False, None)
    held = ground_truth.get("held_object_id")
    return (True, held if isinstance(held, str) else None)


def held_object_cm_from_diagnostic(ground_truth, held_object_id) -> tuple[float, float, float] | None:
    """Measured held-object centre cm, matched by id in the objects list."""
    if held_object_id is None or not isinstance(ground_truth, dict):
        return None
    # A non-sequence ``objects`` value (e.g. an int) is malformed, not
    # iterable input: degrade to unknown instead of raising (#245).
    objects = ground_truth.get("objects")
    if not isinstance(objects, (list, tuple)):
        return None
    for entry in objects:
        if isinstance(entry, dict) and entry.get("object_id") == held_object_id:
            return _pose_cm(entry)
    return None


# --- detectors ----------------------------------------------------------------

def detect_no_change(records) -> list[CriticAlert]:
    """Fire once per streak of ``NO_CHANGE_CONSECUTIVE`` no-change accepted moves.

    A step counts when the move was accepted, measured EE is known before and
    after, measured EE displacement is ``<= NO_CHANGE_EPSILON_CM``, and either
    the commanded target repeats the previous accepted move target (within
    epsilon) or its xy is ``>= NO_CHANGE_COMMAND_MIN_CM`` from the previous
    measured EE xy. Rejected moves and moves with unknown measured EE reset
    the streak (conservative: precision over recall in shadow mode); gripper
    actions neither increment nor reset it. A continuing streak does not
    re-fire until a changing step resets it.
    """
    alerts: list[CriticAlert] = []
    streak: list[CriticRecord] = []
    prev_ee = None
    prev_target = None
    last_metrics: dict = {}
    for record in records:
        is_move = record.kind == "move"
        if is_move and not record.accepted:
            streak = []
        elif is_move and record.accepted:
            measured = None
            if record.ee_cm is not None and prev_ee is not None:
                measured = _dist(record.ee_cm, prev_ee)
            repeat = (
                record.move_target_cm is not None
                and prev_target is not None
                and _dist(record.move_target_cm, prev_target) <= NO_CHANGE_EPSILON_CM
            )
            commanded_far = None
            if record.move_target_cm is not None and prev_ee is not None:
                commanded_far = _xy_dist(record.move_target_cm, prev_ee)
            far = commanded_far is not None and commanded_far >= NO_CHANGE_COMMAND_MIN_CM
            if measured is not None and measured <= NO_CHANGE_EPSILON_CM and (repeat or far):
                streak.append(record)
                last_metrics = {
                    "consecutive": len(streak),
                    "epsilon_cm": NO_CHANGE_EPSILON_CM,
                    "measured_delta_cm": round(measured, 3),
                    "commanded_far_xy_cm": round(commanded_far, 3) if commanded_far is not None else None,
                    "command_min_cm": NO_CHANGE_COMMAND_MIN_CM,
                    "repeat_target": bool(repeat),
                }
                if len(streak) == NO_CHANGE_CONSECUTIVE:
                    alerts.append(CriticAlert(
                        critic_kind="no_change",
                        confidence=NO_CHANGE_CONFIDENCE,
                        turn=record.turn,
                        evidence_turns=tuple(r.turn for r in streak),
                        evidence_seqs=tuple(r.seq for r in streak),
                        detail=(
                            f"accepted moves left the end effector within "
                            f"{measured:.3g} cm for {len(streak)} consecutive moves "
                            f"(epsilon {NO_CHANGE_EPSILON_CM:g} cm)"),
                        metrics=dict(last_metrics),
                    ))
            else:
                streak = []
        if record.ee_cm is not None:
            prev_ee = record.ee_cm
        elif is_move:
            prev_ee = None
        if is_move and record.accepted and record.move_target_cm is not None:
            prev_target = record.move_target_cm
    return alerts


def _oscillation_labels(records):
    """Accepted-move records with greedy tolerance-cluster labels, in order."""
    centres: list[tuple[float, float, float]] = []
    labelled: list[tuple[CriticRecord, int]] = []
    for record in records:
        if record.kind != "move" or not record.accepted or record.move_target_cm is None:
            continue
        label = None
        for index, centre in enumerate(centres):
            if _dist(record.move_target_cm, centre) <= OSCILLATION_TOLERANCE_CM:
                label = index
                break
        if label is None:
            centres.append(record.move_target_cm)
            label = len(centres) - 1
        labelled.append((record, label))
    return labelled


def detect_oscillation(records) -> list[CriticAlert]:
    """Fire on A-B-A-B commanded-target alternation within the window.

    Edge-triggered over the trailing alternating run (at most
    ``OSCILLATION_WINDOW`` accepted moves, at least ``OSCILLATION_MIN_RUN``):
    a continuing alternation fires once until the run breaks.
    """
    alerts: list[CriticAlert] = []
    labelled = _oscillation_labels(records)
    in_run = False
    for end in range(len(labelled)):
        # Trailing two-label alternating run ending at ``end``: walk backwards
        # within the window, stopping at an adjacent repeat or a third label.
        run: list[tuple[CriticRecord, int]] = [labelled[end]]
        run_labels = {labelled[end][1]}
        for index in range(end - 1, max(-1, end - OSCILLATION_WINDOW), -1):
            label = labelled[index][1]
            if label == run[0][1]:
                break
            if label not in run_labels and len(run_labels) == 2:
                break
            run.insert(0, labelled[index])
            run_labels.add(label)
        alternating = (
            len(run) >= OSCILLATION_MIN_RUN
            and len(run_labels) == 2
            and all(run[i][1] != run[i + 1][1] for i in range(len(run) - 1))
        )
        if alternating and not in_run:
            alerts.append(CriticAlert(
                critic_kind="oscillation",
                confidence=OSCILLATION_CONFIDENCE,
                turn=run[-1][0].turn,
                evidence_turns=tuple(r.turn for r, _ in run),
                evidence_seqs=tuple(r.seq for r, _ in run),
                detail=(
                    f"commanded move targets alternated between two positions "
                    f"for {len(run)} consecutive accepted moves "
                    f"(tolerance {OSCILLATION_TOLERANCE_CM:g} cm)"),
                metrics={
                    "run_length": len(run),
                    "window": OSCILLATION_WINDOW,
                    "tolerance_cm": OSCILLATION_TOLERANCE_CM,
                    "min_run": OSCILLATION_MIN_RUN,
                },
            ))
        in_run = alternating
    return alerts


def detect_grasp_retention(records) -> list[CriticAlert]:
    """Fire on held-object loss without an accepted open, or on EE-relative slip.

    Holding starts at an accepted gripper-close with measured held state (or
    as a believed hold when the close was accepted but measured state is
    unknown). An accepted open clears the hold before its own record is
    judged, so intentional release never fires. Move records are judged on
    measured held state regardless of acceptance (a rejected move can still
    physically drop the object; its diagnostic capture is the evidence).
    After a loss the hold clears, so still-empty moves do not re-fire.
    """
    alerts: list[CriticAlert] = []
    holding_id: str | None = None
    holding_turn = holding_seq = None
    believed = False
    belief_turn = belief_seq = None
    baseline_offset = None
    for record in records:
        if record.kind == "gripper":
            if record.gripper_state == "open" and record.accepted:
                holding_id = None
                holding_turn = holding_seq = None
                believed = False
                baseline_offset = None
                continue
            if record.gripper_state == "closed" and record.accepted:
                if record.held_known and record.held_object_id is not None:
                    holding_id = record.held_object_id
                    holding_turn, holding_seq = record.turn, record.seq
                    believed = False
                    baseline_offset = (
                        _offset(record.held_object_cm, record.ee_cm)
                        if record.held_object_cm is not None and record.ee_cm is not None
                        else None)
                elif record.held_known:
                    holding_id = None
                    holding_turn = holding_seq = None
                    believed = False
                    baseline_offset = None
                else:
                    holding_id = None
                    holding_turn = holding_seq = None
                    believed = True
                    belief_turn, belief_seq = record.turn, record.seq
                    baseline_offset = None
                continue
            continue
        if record.kind != "move":
            continue
        if holding_id is None and not believed:
            continue
        if record.held_known and record.held_object_id is None:
            measured = holding_id is not None
            alerts.append(CriticAlert(
                critic_kind="grasp_retention",
                confidence=GRASP_LOSS_CONFIDENCE if measured else GRASP_LOSS_BELIEVED_CONFIDENCE,
                turn=record.turn,
                evidence_turns=((belief_turn, record.turn) if not measured
                                  else ((holding_turn, record.turn) if holding_turn is not None else (record.turn,))),
                evidence_seqs=((belief_seq, record.seq) if not measured
                                 else ((holding_seq, record.seq) if holding_seq is not None else (record.seq,))),
                detail=(
                    f"held object {holding_id if measured else '(believed hold)'} lost "
                    f"during a move without an accepted gripper open; held is None"),
                metrics={
                    "held_object_id": holding_id,
                    "believed_hold": not measured,
                    "slip_threshold_cm": GRASP_SLIP_DIVERGENCE_CM,
                },
            ))
            holding_id = None
            holding_turn = holding_seq = None
            believed = False
            baseline_offset = None
            continue
        if holding_id is not None and record.held_known and record.held_object_id != holding_id:
            alerts.append(CriticAlert(
                critic_kind="grasp_retention",
                confidence=GRASP_LOSS_CONFIDENCE,
                turn=record.turn,
                evidence_turns=((holding_turn, record.turn) if holding_turn is not None else (record.turn,)),
                evidence_seqs=((holding_seq, record.seq) if holding_seq is not None else (record.seq,)),
                detail=(
                    f"held object changed from {holding_id} to "
                    f"{record.held_object_id} during a move without an accepted gripper open"),
                metrics={
                    "held_object_id": holding_id,
                    "new_held_object_id": record.held_object_id,
                    "believed_hold": False,
                },
            ))
            holding_id = record.held_object_id
            holding_turn, holding_seq = record.turn, record.seq
            baseline_offset = (
                _offset(record.held_object_cm, record.ee_cm)
                if record.held_object_cm is not None and record.ee_cm is not None
                else None)
            continue
        if holding_id is not None and record.held_known \
                and record.held_object_id == holding_id \
                and record.held_object_cm is not None and record.ee_cm is not None:
            offset = _offset(record.held_object_cm, record.ee_cm)
            if baseline_offset is None:
                baseline_offset = offset
                continue
            divergence = _dist(offset, baseline_offset)
            if divergence > GRASP_SLIP_DIVERGENCE_CM:
                alerts.append(CriticAlert(
                    critic_kind="grasp_retention",
                    confidence=GRASP_SLIP_CONFIDENCE,
                    turn=record.turn,
                    evidence_turns=((holding_turn, record.turn) if holding_turn is not None else (record.turn,)),
                    evidence_seqs=((holding_seq, record.seq) if holding_seq is not None else (record.seq,)),
                    detail=(
                        f"held object {holding_id} slipped {divergence:.3g} cm relative "
                        f"to the end effector since grasp (threshold "
                        f"{GRASP_SLIP_DIVERGENCE_CM:g} cm) while still reported held"),
                    metrics={
                        "held_object_id": holding_id,
                        "divergence_cm": round(divergence, 3),
                        "slip_threshold_cm": GRASP_SLIP_DIVERGENCE_CM,
                        "believed_hold": False,
                    },
                ))
                baseline_offset = offset
        elif believed and record.held_known and record.held_object_id is not None:
            # First measured hold after a believed grasp: adopt it as baseline.
            holding_id = record.held_object_id
            holding_turn, holding_seq = (
                (belief_turn, belief_seq) if belief_turn is not None else (record.turn, record.seq))
            believed = False
            baseline_offset = (
                _offset(record.held_object_cm, record.ee_cm)
                if record.held_object_cm is not None and record.ee_cm is not None
                else None)
    return alerts


def evaluate_critics(records) -> list[CriticAlert]:
    """All alerts over ``records``, ordered by triggering seq then kind order."""
    alerts = (
        detect_no_change(records)
        + detect_oscillation(records)
        + detect_grasp_retention(records)
    )
    order = {kind: index for index, kind in enumerate(CRITIC_KINDS)}
    return sorted(alerts, key=lambda a: (a.evidence_seqs[-1] if a.evidence_seqs else 0,
                                         order.get(a.critic_kind, len(order))))


def count_alerts(alerts) -> dict[str, int]:
    """Per-kind counts with all three known kinds present (zeros included)."""
    counts = {kind: 0 for kind in CRITIC_KINDS}
    for alert in alerts:
        counts[alert.critic_kind] = counts.get(alert.critic_kind, 0) + 1
    return counts
