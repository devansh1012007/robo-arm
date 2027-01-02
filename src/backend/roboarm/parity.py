"""Cross-backend parity for the scripted baseline: record, replay, compare.

A model score measured on one simulator is uninterpretable after moving to
another unless the *agent's* behaviour is separated from the *simulator's*.
This module is that separation for the scripted baseline
(:func:`roboarm.evaluation.evaluate_scenario`):

1. **Record** (:func:`record_trace`) runs the real ``evaluate_scenario``
   unchanged on a backend and freezes what happened: every ``Action`` as
   issued, the backend-neutral :class:`roboarm.state.SimState` before and
   after each action, ``ActionResult.accepted/detail``, the settled state
   the oracle measured, the ``TaskOutcome`` fields, the placement score, and
   sha256 hashes (never pixels) of every camera frame the evaluator
   captured.  The PyBullet traces under ``tests/backend/fixtures/parity`` are the
   committed reference: seven scenarios x seeds 0, 1, 2 recorded with
   ``--variation-cm 2``, so every seed is a distinct seeded scene and the set
   keeps its honest failures (episodes the oracle rejects, with the rejected
   action and no placement).  ``tests/backend/test_parity.py`` re-records them on
   every run; because pybullet is not bit-reproducible across builds, that
   test gates only the build-stable measures (the action list, the accepted
   and held flags, the oracle booleans, and the end-effector trajectory) and
   prints the object deltas, while :func:`compare_traces` itself compares
   every gated snapshot strictly (the initial state is reported, never gated).
   ``variation_cm`` is part of every trace, and :func:`compare_traces` (so the
   ``compare`` and ``replay`` commands) refuses traces whose variation
   differs: a trace recorded at another variation is another scene.
2. **Replay** (:func:`replay_trace`) builds the same scenario on another
   backend and executes a recorded ``Action`` list verbatim, stopping at the
   first rejected action exactly like ``evaluate_scenario`` does.  Because
   the actions are fixed, a replay isolates physics from perception: the
   candidate backend's own camera and perception no longer decide where the
   arm goes.
3. **Compare** (:func:`compare_traces`) matches objects by ``object_id``
   (body ids differ across backends) and reports, per action and per object,
   position XY/Z errors in cm, orientation error in degrees, end-effector
   position/orientation error, stage agreement (accepted flag, held object),
   the final outcome booleans, the distance to goal per backend, and the mean
   sim/wall time per action.  Divergence is data: every violation is listed
   with its exact numbers and the ``compare`` command exits 1.  Two rules
   keep a cross-backend report readable.  The initial state (before action
   0) is measured and printed with the same tolerances but never counts as a
   violation: backends legitimately start differently (home joint
   configuration, how the scene settles), and gating that would fail every
   cross-backend report whatever the actions do -- the per-action and
   settled snapshots are what decide.  A stage divergence (one trace stops
   early, or an action's accepted flag or held object differs) is gated like
   any violation, and the printed report opens with its first differing
   action index and both backends' ``detail`` strings, because every later
   row follows from it.

The tolerances (:data:`DEFAULT_TOLERANCES`) are *characterization*
tolerances -- the band inside which two backends are considered to have
produced the same episode.  They are not, and never touch, the task oracle:
``src/backend/roboarm/verification.py`` keeps its thresholds unchanged on every backend
(comparability track, gap analysis section 3.2), so an episode that fails
the oracle stays a recorded failure.

Simulators are built only through :func:`roboarm.backends.sim_factory_for`;
this module never imports the optional CoppeliaSim backend or its ZeroMQ
client, so it imports and runs without them.  ``record_trace`` swaps the
``evaluate_placement`` name the evaluator calls for the duration of one
episode (the evaluator closes the simulator before returning, so the oracle's
verdict cannot be read afterwards); it is restored in a ``finally`` and the
call is not safe to run concurrently with another episode in the same
process.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace, asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

from . import evaluation
from .backends import package_version, resolve_sim_backend, sim_factory_for, simulator_metadata
from .constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from .evaluation import ActionEvent, TaskOutcome, evaluate_scenario
from .scenarios import PlacementEvaluation, evaluate_placement, make_scenario, scenario_names
from .verification import grasp_constraint_active
from .settings import (
    COPPELIA_ENGINE_DEFAULT,
    COPPELIA_ENGINE_ENV,
    COPPELIA_ENGINES,
    SIM_BACKENDS,
    SIM_BACKEND_DEFAULT,
    SIM_BACKEND_ENV,
    CoppeliaSettings,
    coppelia_settings,
)
from .state import ObjectState, SimState
from .types import Action, ActionResult

# ``evaluation.evaluate_scenario`` scripts exactly this many actions; its
# ``terminated`` flag is true only when all of them ran (a budget below this
# number ends the episode as "action budget exhausted").
SCRIPTED_ACTION_COUNT = 6
# ``evaluate_scenario`` reads ``sim.held is target`` after this action index.
GRASP_ACTION_INDEX = 2
TRACE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Tolerances:
    """Characterization tolerances for :func:`compare_traces` (gap analysis 3.1).

    Object and end-effector poses are compared after every action and after
    the release settle.  The initial snapshot (before action 0) is measured
    with the same tolerances but only reported, never gated: backends
    legitimately start differently (home joint configuration, settle).  These
    are *not* task-oracle thresholds: the oracle's 2 cm IK bound, 3/5 cm
    placement tolerance, 1.5 cm height, and velocity gates stay untouched on
    every backend.
    """
    object_xy_cm: float = 1.5
    object_z_cm: float = 1.0
    object_angle_deg: float = 12.0
    ee_position_cm: float = 2.0
    ee_orientation_deg: float = 12.0


DEFAULT_TOLERANCES = Tolerances()


# ---------------------------------------------------------------------------
# Trace model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameHashes:
    """sha256 of one camera frame's arrays: ``dtype|shape|bytes`` of each of
    ``rgb``, ``depth_m``, and ``segmentation_ids`` (the pixels are never kept)."""
    shape: tuple[int, ...]
    rgb: str
    depth_m: str
    segmentation_ids: str


@dataclass(frozen=True)
class CaptureHashes:
    """Hashes of the primary frame and every auxiliary frame of one ``capture()``."""
    primary: FrameHashes
    auxiliary: tuple[FrameHashes, ...]


@dataclass(frozen=True)
class ActionRecord:
    """One executed action with the simulator state around it.

    ``before``/``after`` are ``read_state()`` snapshots taken immediately
    around ``execute``; ``held_object_id`` is the wrapped simulator's ``held``
    object after the action (the same ``sim.held`` the evaluator reads) or
    ``None``; ``steps`` and ``sim_time_s`` are the step-counter and sim-time
    deltas; ``wall_time_s`` is the measured duration of ``execute``.  Wall
    time is volatile per run, so it is kept in memory and in the CLI report
    but never written to a trace file: a trace read from disk has
    ``wall_time_s=None`` for every action, and a regenerated fixture differs
    from the committed one only in ``recorded_at``.
    """
    index: int
    action: Action
    accepted: bool
    detail: str
    held_object_id: str | None
    steps: int
    sim_time_s: float
    wall_time_s: float | None
    before: SimState
    after: SimState


@dataclass(frozen=True)
class OutcomeRecord:
    """The ``TaskOutcome`` fields of a recorded episode (the action events live
    in :attr:`Trace.actions`, so no ``trace`` tuple is duplicated here)."""
    scenario: str
    seed: int
    target_id: str
    success: bool
    grasped: bool
    released: bool
    placed: bool
    terminated: bool
    action_count: int
    distance_cm: float | None
    detail: str

    def as_task_outcome(self, actions: Iterable[ActionRecord] = ()) -> TaskOutcome:
        """The ``TaskOutcome`` these fields describe, with ``actions`` as its event trace."""
        events = tuple(ActionEvent.record(r.index, r.action, ActionResult(r.accepted, r.detail)) for r in actions)
        # Parity traces always record the oracle-pinned scripted baseline
        # (§8.3), so the reconstructed outcome stamps that variant/mode (#260).
        return TaskOutcome(self.scenario, self.seed, self.target_id, self.success, self.grasped, self.released,
                           self.placed, self.terminated, self.action_count, self.distance_cm, self.detail, events,
                           perception_variant="scripted-oracle-identity", perception_mode="oracle")


@dataclass(frozen=True)
class Trace:
    """Everything a parity comparison needs about one scripted episode.

    ``origin`` is ``"record"`` (the backend issued its own actions through
    perception) or ``"replay"`` (a recorded action list was executed
    verbatim).  ``initial`` is the state before the first action, ``settled``
    the state after the placement oracle's release settle (``None`` when no
    placement was evaluated), ``placement`` the oracle's catalog-level score
    (``None`` likewise), ``captures`` the frame hashes of every ``capture()``
    the evaluator made, and ``environment`` the simulator dimension:
    :func:`roboarm.backends.simulator_metadata` for the backend, with the
    engine the simulator reported (and its application version when it
    declares one), plus the ``numpy``/``pybullet`` versions.  ``recorded_at``
    is the only volatile field: two recordings of one episode on one backend
    differ in nothing else, in memory (per-action ``wall_time_s`` is not
    compared) and on disk (it is not written).
    """
    schema_version: int
    origin: str
    recorded_at: str
    scenario: str
    seed: int
    variation_cm: float
    max_actions: int
    environment: dict[str, str | None] = field(hash=False)
    initial: SimState
    actions: tuple[ActionRecord, ...]
    outcome: OutcomeRecord
    placement: PlacementEvaluation | None
    settled: SimState | None
    captures: tuple[CaptureHashes, ...]

    def mean_sim_time_s(self) -> float:
        """Mean simulated seconds per action (0.0 for an episode without actions)."""
        return _mean(record.sim_time_s for record in self.actions)

    def mean_wall_time_s(self) -> float | None:
        """Mean wall-clock seconds per action, or ``None`` when no action
        carries a measured wall time (a trace read from a file, or an empty
        episode)."""
        measured = [record.wall_time_s for record in self.actions if record.wall_time_s is not None]
        return _mean(measured) if measured else None


def _mean(values: Iterable[float]) -> float:
    total, count = 0.0, 0
    for value in values:
        total += value
        count += 1
    return total / count if count else 0.0


# ---------------------------------------------------------------------------
# Recording proxy
# ---------------------------------------------------------------------------
@dataclass
class _Recorder:
    sim: Any
    initial: SimState
    actions: list[ActionRecord]
    captures: list[CaptureHashes]
    version: str | None = None


def array_sha256(array: Any) -> str:
    """sha256 of an array's dtype, shape, and raw bytes, without modifying it."""
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(f"{contiguous.dtype}|{contiguous.shape}|".encode("ascii"))
    digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _hash_frame(frame: Any) -> FrameHashes:
    return FrameHashes(tuple(int(n) for n in frame.rgb.shape), array_sha256(frame.rgb),
                       array_sha256(frame.depth_m), array_sha256(frame.segmentation_ids))


class RecordingSim:
    """Transparent recording proxy around any TableSim-compatible simulator.

    Everything the evaluator and the placement oracle read -- ``objects``,
    ``held`` (identity preserved, so ``sim.held is target`` keeps working),
    ``client``, ``p``, ``table_z``, ``_grasp_constraint``, ``_step`` and any
    other attribute -- is forwarded to the wrapped simulator on read and on
    write.  Only ``execute`` (snapshots ``read_state()`` before and after,
    measures wall time, and records the result) and ``capture`` (hashes the
    frames and returns them untouched) are intercepted.
    """

    def __init__(self, sim: Any):
        if not callable(getattr(sim, "read_state", None)):
            raise TypeError("simulator must expose read_state() (the shared TableSim surface)")
        object.__setattr__(
            self,
            "_recorder",
            _Recorder(sim, sim.read_state(), [], [], getattr(sim, "simulator_version", None)),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._recorder.sim, name)

    def __setattr__(self, name: str, value: Any) -> None:
        # ``__init__`` installs ``_recorder`` through ``object.__setattr__``;
        # every later write belongs to the wrapped simulator.
        setattr(self._recorder.sim, name, value)

    @property
    def initial(self) -> SimState:
        """State before the first action (snapshotted at construction)."""
        return self._recorder.initial

    @property
    def actions(self) -> tuple[ActionRecord, ...]:
        return tuple(self._recorder.actions)

    @property
    def captures(self) -> tuple[CaptureHashes, ...]:
        return tuple(self._recorder.captures)

    @property
    def version(self) -> str | None:
        """The application version the wrapped simulator declares, if any."""
        return getattr(self._recorder.sim, "simulator_version", None) or self._recorder.version

    def execute(self, action: Action) -> ActionResult:
        sim = self._recorder.sim
        before = sim.read_state()
        started = perf_counter()
        result = sim.execute(action)
        wall_time_s = perf_counter() - started
        after = sim.read_state()
        held = sim.held
        self._recorder.actions.append(ActionRecord(
            index=len(self._recorder.actions), action=action, accepted=result.accepted, detail=result.detail,
            held_object_id=held.object_id if held is not None else None,
            steps=after.step_count - before.step_count, sim_time_s=after.sim_time_s - before.sim_time_s,
            wall_time_s=wall_time_s, before=before, after=after))
        return result

    def capture(self) -> Any:
        """Return the wrapped simulator's frame untouched, remembering its hashes."""
        frame = self._recorder.sim.capture()
        auxiliary = tuple(_hash_frame(aux) for aux in getattr(frame, "auxiliary_frames", ()))
        self._recorder.captures.append(CaptureHashes(_hash_frame(frame), auxiliary))
        return frame


@contextmanager
def _capturing_placement() -> Iterator[dict[str, Any]]:
    """Remember the ``PlacementEvaluation`` the evaluator scores and the
    settled state it measured, by wrapping the ``evaluate_placement`` name
    ``roboarm.evaluation`` calls for the duration of the block."""
    slot: dict[str, Any] = {"placement": None, "settled": None}
    original = evaluation.evaluate_placement

    def capturing(*args: Any, **kwargs: Any) -> Any:
        score = original(*args, **kwargs)
        slot["placement"] = score
        slot["settled"] = args[0].read_state()
        return score

    evaluation.evaluate_placement = capturing
    try:
        yield slot
    finally:
        evaluation.evaluate_placement = original


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _environment(sim: RecordingSim) -> dict[str, str | None]:
    """The simulator dimension of a trace: ``simulator_metadata`` for the
    backend the simulator declared, plus the numpy/pybullet versions.  What
    actually ran wins over what was configured: the engine is the one the
    simulator reports and, when it declares an application version, that
    version replaces the metadata's.  A backend outside
    ``settings.SIM_BACKENDS`` (test doubles) is recorded by name with no
    versions."""
    initial = sim.initial
    if initial.backend in SIM_BACKENDS:
        if initial.backend == "coppeliasim" and initial.physics_engine in COPPELIA_ENGINES:
            metadata = simulator_metadata(initial.backend, settings=CoppeliaSettings(engine=initial.physics_engine))
        else:
            metadata = simulator_metadata(initial.backend)
    else:
        metadata = {"sim_backend": initial.backend, "simulator_version": None, "physics_engine": None,
                    "remote_api_version": None}
    reported = {"physics_engine": initial.physics_engine}
    if sim.version:
        reported["simulator_version"] = sim.version
    return {**metadata, **reported, "numpy": np.__version__, "pybullet": package_version("pybullet")}


def _outcome_record(outcome: TaskOutcome) -> OutcomeRecord:
    return OutcomeRecord(outcome.scenario, outcome.seed, outcome.target_id, outcome.success, outcome.grasped,
                         outcome.released, outcome.placed, outcome.terminated, outcome.action_count,
                         outcome.distance_cm, outcome.detail)


def _assemble(*, origin: str, recorded_at: str, variation_cm: float, max_actions: int, sim: RecordingSim,
              outcome: TaskOutcome, placement: PlacementEvaluation | None, settled: SimState | None) -> Trace:
    return Trace(
        schema_version=TRACE_SCHEMA_VERSION, origin=origin, recorded_at=recorded_at, scenario=outcome.scenario,
        seed=outcome.seed, variation_cm=float(variation_cm), max_actions=max_actions,
        environment=_environment(sim), initial=sim.initial, actions=sim.actions,
        outcome=_outcome_record(outcome), placement=placement, settled=settled, captures=sim.captures)


# ---------------------------------------------------------------------------
# Record and replay
# ---------------------------------------------------------------------------
def record_trace(scenario: str, *, seed: int, sim_factory: Callable[..., Any], variation_cm: float = 0.0,
                 max_actions: int = SCRIPTED_ACTION_COUNT) -> Trace:
    """Run the real ``evaluate_scenario`` on ``sim_factory`` and return its trace.

    ``sim_factory(scene, gui=False)`` builds the simulator (resolve it with
    :func:`roboarm.backends.sim_factory_for``); the episode runs through the
    unchanged evaluator with a :class:`RecordingSim` wrapped around the
    simulator it builds, so the actions are the ones this backend's own
    perception issued.  Honest failures are recorded as they happen: an
    episode the oracle rejects keeps its rejected action, missing placement,
    and failing outcome.
    """
    recorded_at = _utc_now()
    built: dict[str, RecordingSim] = {}

    def factory(scene, *, gui: bool = False) -> RecordingSim:
        proxy = RecordingSim(sim_factory(scene, gui=gui))
        built["sim"] = proxy
        return proxy

    with _capturing_placement() as slot:
        # Explicit oracle pin (§8.3/#227): parity fixtures are invariant under
        # any future perception_mode default flip.
        outcome = evaluate_scenario(scenario, seed=seed, variation_cm=variation_cm, max_actions=max_actions,
                                    sim_factory=factory, perception_mode="oracle")
    return _assemble(origin="record", recorded_at=recorded_at, variation_cm=variation_cm, max_actions=max_actions,
                     sim=built["sim"], outcome=outcome, placement=slot["placement"], settled=slot["settled"])


def replay_trace(trace: Trace, *, sim_factory: Callable[..., Any]) -> Trace:
    """Execute ``trace``'s recorded actions verbatim on ``sim_factory`` and return the new trace.

    The scenario is rebuilt with ``make_scenario(trace.scenario, trace.seed,
    trace.variation_cm)``; the recorded ``Action`` list runs in order and the
    episode stops at the first rejected action exactly like
    ``evaluate_scenario``.  The ``TaskOutcome`` flags are re-derived from the
    simulator (``grasped`` after the grasp action, ``terminated`` when all
    scripted actions ran) and ``evaluate_placement`` scores the end state only
    when the episode terminated.  No perception runs, so a divergence between
    ``trace`` and the replay is physics, not vision.
    """
    recorded_at = _utc_now()
    scene = make_scenario(trace.scenario, trace.seed, trace.variation_cm)
    proxy = RecordingSim(sim_factory(scene, gui=False))
    try:
        placement = None
        settled = None
        if not trace.actions:
            # evaluate_scenario issues no actions when the target is not visible.
            outcome = TaskOutcome(trace.scenario, trace.seed, scene.target_id, False, False, False, False, True, 0,
                                  None, "no recorded actions to replay", ())
        else:
            target = next((obj for obj in proxy.objects if obj.object_id == scene.target_id), None)
            if target is None:
                raise RuntimeError(f"target object {scene.target_id!r} not found in replayed scene")
            grasped = False
            action_count = 0
            outcome = None
            for index, record in enumerate(trace.actions):
                result = proxy.execute(record.action)
                action_count += 1
                if not result.accepted:
                    outcome = TaskOutcome(trace.scenario, trace.seed, scene.target_id, False, grasped, False, False,
                                          True, action_count, None, result.detail, ())
                    break
                if index == GRASP_ACTION_INDEX:
                    grasped = (proxy.held is target and (grasp_constraint_active(proxy) if (hasattr(proxy, 'grasp_constraint_active') or hasattr(proxy, '_grasp_constraint')) else True))
            if outcome is None:
                if action_count == SCRIPTED_ACTION_COUNT:
                    placement = evaluate_placement(proxy, scene.target_id, scene.goal_xy_cm)
                    settled = proxy.read_state()
                    released, placed = placement.released, placement.success
                    success = grasped and placed
                    detail = ("grasped, released, and placed within tolerance" if success
                              else "episode terminated; one or more manipulation stages failed")
                    outcome = TaskOutcome(trace.scenario, trace.seed, scene.target_id, success, grasped, released,
                                          placed, True, action_count, placement.distance_cm, detail, ())
                elif action_count > SCRIPTED_ACTION_COUNT:
                    outcome = TaskOutcome(trace.scenario, trace.seed, scene.target_id, False, grasped, False, False,
                                          False, action_count, None,
                                          f"unexpected action count ({action_count} > {SCRIPTED_ACTION_COUNT})", ())
                else:
                    outcome = TaskOutcome(trace.scenario, trace.seed, scene.target_id, False, grasped, False, False,
                                          False, action_count, None,
                                          f"action budget exhausted ({trace.max_actions})", ())
    finally:
        proxy.close()
    return _assemble(origin="replay", recorded_at=recorded_at, variation_cm=trace.variation_cm,
                     max_actions=trace.max_actions, sim=proxy, outcome=outcome, placement=placement, settled=settled)


def record_catalog(scenarios: Iterable[str], seeds: Iterable[int], *, sim_factory: Callable[..., Any],
                   variation_cm: float = 0.0, max_actions: int = SCRIPTED_ACTION_COUNT) -> tuple[Trace, ...]:
    """Record every scenario/seed pair, in the caller's scenario order then seed order."""
    return tuple(record_trace(name, seed=seed, sim_factory=sim_factory, variation_cm=variation_cm,
                              max_actions=max_actions)
                 for name in scenarios for seed in seeds)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectError:
    """Position/orientation error of one object between two backends' states."""
    object_id: str
    xy_cm: float
    z_cm: float
    angle_deg: float


@dataclass(frozen=True)
class StateComparison:
    """Errors between two traces at one snapshot (``label`` is ``initial``,
    ``action <i>``, or ``settled``; ``action_index`` is ``None`` outside actions)."""
    label: str
    action_index: int | None
    objects: tuple[ObjectError, ...]
    max_object_xy_cm: float
    max_object_z_cm: float
    max_object_angle_deg: float
    ee_position_cm: float
    ee_orientation_deg: float


@dataclass(frozen=True)
class ActionComparison:
    """Stage agreement for one action plus the comparison of its after-state
    (``after`` is ``None`` when only one trace issued the action)."""
    index: int
    kind: str
    reference_accepted: bool | None
    candidate_accepted: bool | None
    reference_held: str | None
    candidate_held: str | None
    after: StateComparison | None


@dataclass(frozen=True)
class Violation:
    """One reported divergence with its exact numbers.

    ``kind`` is one of ``object_xy``, ``object_z``, ``object_angle``,
    ``ee_position``, ``ee_orientation`` (metric kinds: ``error`` against
    ``tolerance``, the per-backend values in ``reference``/``candidate``),
    ``object_missing``/``object_unexpected`` (object set), ``stage_accepted``,
    ``stage_held``, ``action_missing`` (stage), ``settled_missing`` (settled
    snapshot), or ``final_<field>`` (an
    outcome boolean; ``reference``/``candidate`` are the two values).
    ``state`` names the snapshot (``initial``, ``action <i>``, ``settled``,
    or ``final``) and ``action_index`` the action for action-scoped kinds.
    A divergence at ``initial`` is informational only -- it is reported
    through ``ParityReport.initial_divergences``, never gated -- because
    backends legitimately start differently; every other snapshot is gated.
    Positions in ``reference``/``candidate`` are workspace cm (Z above the
    table); ``object_z`` carries the Z component and ``object_xy`` the
    ``(X, Y)`` pair.
    """
    kind: str
    state: str
    action_index: int | None
    object_id: str | None
    error: float | None
    tolerance: float | None
    reference: Any
    candidate: Any
    message: str


@dataclass(frozen=True)
class ActionDifference:
    """Where two traces' ``Action`` lists first differ.

    Informational only: a ``record`` trace carries the actions its backend's
    own perception issued, so two recordings of one episode may steer the
    arm to slightly different points while every compared state stays within
    tolerance.  The report prints this instead of leaving it to be inferred
    from the end-effector column; it is never a violation.  ``reference`` or
    ``candidate`` is ``None`` when that trace did not issue the action.
    """
    index: int
    reference: Action | None
    candidate: Action | None


@dataclass(frozen=True)
class StageDivergence:
    """The first action at which the two traces' stages diverged.

    That is the action of the first stage violation (``stage_accepted``,
    ``stage_held``, or ``action_missing``): one backend rejected a move the
    other accepted, grasped (or released) where the other did not, or stopped
    there so that every later action was issued on one side only.  ``index``
    is that action and ``kind`` its action kind; the ``reference_*`` and
    ``candidate_*`` fields carry each trace's accepted flag, held object, and
    ``ActionResult.detail`` string for it (``None`` for a trace that did not
    issue it) and its total number of actions.  The facts are gated through
    :attr:`ParityReport.violations` as before; the report repeats them first
    because every later row is a consequence of this action.
    """
    index: int
    kind: str
    reference_accepted: bool | None
    candidate_accepted: bool | None
    reference_held: str | None
    candidate_held: str | None
    reference_detail: str | None
    candidate_detail: str | None
    reference_action_count: int
    candidate_action_count: int


@dataclass(frozen=True)
class FinalComparison:
    """Outcome, distance, and timing of both traces (wall times are ``None``
    for a trace read from a file, which does not store them)."""
    reference: OutcomeRecord
    candidate: OutcomeRecord
    reference_distance_cm: float | None
    candidate_distance_cm: float | None
    reference_mean_sim_time_s: float
    candidate_mean_sim_time_s: float
    reference_mean_wall_time_s: float | None
    candidate_mean_wall_time_s: float | None

    def agrees(self, name: str) -> bool:
        """Whether both outcomes agree on outcome field ``name``."""
        return getattr(self.reference, name) == getattr(self.candidate, name)


_OUTCOME_FIELDS = ("success", "grasped", "released", "placed", "terminated")


@dataclass(frozen=True)
class ParityReport:
    """Result of :func:`compare_traces`: every error, every violation, and
    ``within_tolerance`` (True iff there are no violations).

    ``violations`` are gated: they decide ``within_tolerance`` and so the
    ``compare``/``replay`` exit code.  ``initial_divergences`` is what the
    initial snapshot (before action 0) would have contributed -- the same
    :class:`Violation` records with their exact numbers -- but it is
    informational only, like ``frame_hashes_identical`` (``None`` when either
    trace has no captures; ``captures`` holds the per-trace counts; different
    renderers never produce the same pixels): backends legitimately start
    differently (home joint configuration, settle), so gating the initial
    state would fail every cross-backend report whatever the actions do.  The
    initial deltas stay visible in ``initial`` and in the printed report.
    ``first_action_difference`` is likewise informational: the first index at
    which the two traces issued different ``Action`` values (``None`` when the
    lists are identical); the report prints it as a warning.
    ``first_stage_divergence`` is the first action whose stage flags differ
    (see :class:`StageDivergence`; ``None`` when every action agrees on
    acceptance and held object and both traces issued the same actions); the
    printed report opens with it.
    """
    scenario: str
    seed: int
    reference: str
    candidate: str
    tolerances: Tolerances
    within_tolerance: bool
    violations: tuple[Violation, ...]
    initial_divergences: tuple[Violation, ...]
    first_action_difference: ActionDifference | None
    first_stage_divergence: StageDivergence | None
    initial: StateComparison
    actions: tuple[ActionComparison, ...]
    settled: StateComparison | None
    final: FinalComparison
    frame_hashes_identical: bool | None
    frames_compared: int
    captures: tuple[int, int]


def _quaternion_angle_deg(a: Iterable[float], b: Iterable[float]) -> float:
    """Angle in degrees ([0, 180]) between two xyzw quaternions.

    Both are normalised first: the simulators report float32-normalised
    quaternions, and the plain ``2 * acos(|a . b|)`` would otherwise report a
    spurious angle (up to ~0.03 deg) for an identical pose."""
    a_t, b_t = tuple(a), tuple(b)
    if len(a_t) != 4 or len(b_t) != 4 or not all(math.isfinite(v) for v in a_t + b_t):
        return 180.0
    scale_a = max(abs(v) for v in a_t)
    scale_b = max(abs(v) for v in b_t)
    if scale_a == 0.0 or scale_b == 0.0:
        return 180.0
    if a_t == b_t:
        return 0.0
    scaled_a = tuple(v / scale_a for v in a_t)
    scaled_b = tuple(v / scale_b for v in b_t)
    norm_a = math.hypot(*scaled_a)
    norm_b = math.hypot(*scaled_b)
    ua = tuple(v / norm_a for v in scaled_a)
    ub = tuple(v / norm_b for v in scaled_b)
    dot = abs(sum(x * y for x, y in zip(ua, ub)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def _workspace_cm(position_m: Iterable[float]) -> tuple[float, float, float]:
    """A world-frame position as workspace cm: ``(x, y, height above the table)``."""
    x, y, z = position_m
    return ((x - WORKSPACE_ORIGIN_M[0]) * 100, (y - WORKSPACE_ORIGIN_M[1]) * 100, (z - TABLE_Z_M) * 100)


def _max_or_nan(values: Iterable[float]) -> float:
    """Maximum of ``values``, returning ``0.0`` when empty and propagating NaN regardless of position."""
    iterator = iter(values)
    try:
        best = next(iterator)
    except StopIteration:
        return 0.0
    if math.isnan(best):
        return best
    for value in iterator:
        if math.isnan(value):
            return value
        if value > best:
            best = value
    return best


def _compare_state(state: str, action_index: int | None, reference: SimState, candidate: SimState,
                   tol: Tolerances) -> tuple[StateComparison, list[Violation]]:
    violations: list[Violation] = []
    errors: list[ObjectError] = []
    by_id: dict[str, ObjectState] = {}
    for obj in candidate.objects:
        if obj.object_id in by_id:
            violations.append(Violation(
                "object_duplicate", state, action_index, obj.object_id, None, None, None, _workspace_cm(obj.position_m),
                f"{state}: duplicate object {obj.object_id!r} in candidate"))
            continue
        by_id[obj.object_id] = obj
    seen_ref: set[str] = set()
    for ref in reference.objects:
        if ref.object_id in seen_ref:
            violations.append(Violation(
                "object_duplicate", state, action_index, ref.object_id, None, None, _workspace_cm(ref.position_m), None,
                f"{state}: duplicate object {ref.object_id!r} in reference"))
            continue
        seen_ref.add(ref.object_id)
        cand = by_id.pop(ref.object_id, None)
        if cand is None:
            violations.append(Violation(
                "object_missing", state, action_index, ref.object_id, None, None, _workspace_cm(ref.position_m), None,
                f"{state}: object {ref.object_id!r} missing in candidate"))
            continue
        rx, ry, rz = _workspace_cm(ref.position_m)
        cx, cy, cz = _workspace_cm(cand.position_m)
        ref_pos_finite = all(math.isfinite(v) for v in ref.position_m)
        cand_pos_finite = all(math.isfinite(v) for v in cand.position_m)
        if not ref_pos_finite or not cand_pos_finite:
            xy = math.nan
            z = math.nan
        else:
            xy = math.hypot(cx - rx, cy - ry)
            z = abs(cz - rz)
        angle = _quaternion_angle_deg(ref.quaternion_xyzw, cand.quaternion_xyzw)
        errors.append(ObjectError(ref.object_id, xy, z, angle))
        if not ref_pos_finite or not cand_pos_finite or not math.isfinite(xy):
            violations.append(Violation(
                "object_xy", state, action_index, ref.object_id, xy, tol.object_xy_cm, (rx, ry), (cx, cy),
                f"{state} {ref.object_id}: XY error is non-finite ({xy}) "
                f"(reference ({rx:.2f}, {ry:.2f}) cm, candidate ({cx:.2f}, {cy:.2f}) cm)"))
        elif xy > tol.object_xy_cm:
            violations.append(Violation(
                "object_xy", state, action_index, ref.object_id, xy, tol.object_xy_cm, (rx, ry), (cx, cy),
                f"{state} {ref.object_id}: XY error {xy:.3f} cm exceeds {tol.object_xy_cm} cm "
                f"(reference ({rx:.2f}, {ry:.2f}) cm, candidate ({cx:.2f}, {cy:.2f}) cm)"))
        if not ref_pos_finite or not cand_pos_finite or not math.isfinite(z):
            violations.append(Violation(
                "object_z", state, action_index, ref.object_id, z, tol.object_z_cm, rz, cz,
                f"{state} {ref.object_id}: Z error is non-finite ({z}) "
                f"(reference {rz:.3f} cm, candidate {cz:.3f} cm above the table)"))
        elif z > tol.object_z_cm:
            violations.append(Violation(
                "object_z", state, action_index, ref.object_id, z, tol.object_z_cm, rz, cz,
                f"{state} {ref.object_id}: Z error {z:.3f} cm exceeds {tol.object_z_cm} cm "
                f"(reference {rz:.3f} cm, candidate {cz:.3f} cm above the table)"))
        if not math.isfinite(angle) or angle > tol.object_angle_deg:
            violations.append(Violation(
                "object_angle", state, action_index, ref.object_id, angle, tol.object_angle_deg, ref.quaternion_xyzw,
                cand.quaternion_xyzw,
                f"{state} {ref.object_id}: orientation error {angle:.2f} deg exceeds {tol.object_angle_deg} deg"))
    for object_id, obj in by_id.items():
        violations.append(Violation(
            "object_unexpected", state, action_index, object_id, None, None, None, _workspace_cm(obj.position_m),
            f"{state}: object {object_id!r} present only in candidate"))
    ee_ref_finite = all(math.isfinite(v) for v in reference.ee_position_m)
    ee_cand_finite = all(math.isfinite(v) for v in candidate.ee_position_m)
    if not ee_ref_finite or not ee_cand_finite:
        ee = math.nan
    else:
        ee = math.dist(reference.ee_position_m, candidate.ee_position_m) * 100
    ee_angle = _quaternion_angle_deg(reference.ee_quaternion_xyzw, candidate.ee_quaternion_xyzw)
    if not ee_ref_finite or not ee_cand_finite or not math.isfinite(ee):
        violations.append(Violation(
            "ee_position", state, action_index, None, ee, tol.ee_position_cm, _workspace_cm(reference.ee_position_m),
            _workspace_cm(candidate.ee_position_m),
            f"{state}: end-effector position error is non-finite ({ee})"))
    elif ee > tol.ee_position_cm:
        violations.append(Violation(
            "ee_position", state, action_index, None, ee, tol.ee_position_cm, _workspace_cm(reference.ee_position_m),
            _workspace_cm(candidate.ee_position_m),
            f"{state}: end-effector position error {ee:.3f} cm exceeds {tol.ee_position_cm} cm"))
    if not math.isfinite(ee_angle) or ee_angle > tol.ee_orientation_deg:
        violations.append(Violation(
            "ee_orientation", state, action_index, None, ee_angle, tol.ee_orientation_deg, reference.ee_quaternion_xyzw,
            candidate.ee_quaternion_xyzw,
            f"{state}: end-effector orientation error {ee_angle:.2f} deg exceeds {tol.ee_orientation_deg} deg"))
    comparison = StateComparison(
        state, action_index, tuple(errors),
        _max_or_nan(e.xy_cm for e in errors), _max_or_nan(e.z_cm for e in errors),
        _max_or_nan(e.angle_deg for e in errors), ee, ee_angle)
    return comparison, violations



def compare_traces(reference: Trace, candidate: Trace, *, tolerances: Tolerances = DEFAULT_TOLERANCES) -> ParityReport:
    """Compare a candidate trace against a reference trace, never hiding divergence.

    Both traces must describe the same scenario, seed, and variation.  States
    are compared at the initial snapshot, after every action both traces
    issued, and after the release settle; objects are matched by
    ``object_id``.  The initial snapshot is reported, not gated: backends
    legitimately start differently (home joint configuration, settle), so
    its deltas are listed in ``initial_divergences`` and never among the
    violations; the per-action and settled snapshots are gated.  An action
    one trace issued and the other did not (one backend rejected earlier) is
    reported as a stage divergence through ``action_missing``, never as a
    crash, and ``first_stage_divergence`` names the first action at which the
    stages differ.  ``within_tolerance`` is True only when there are no
    violations at all.  A difference between the two ``Action`` lists is not
    a violation (two ``record`` traces reflect their own backends'
    perception); it is reported through ``first_action_difference``.
    """
    _require_same_episode(reference, candidate)
    violations: list[Violation] = []
    initial, initial_divergences = _compare_state("initial", None, reference.initial, candidate.initial, tolerances)
    actions: list[ActionComparison] = []
    stage_divergence: StageDivergence | None = None
    for index in range(max(len(reference.actions), len(candidate.actions))):
        ref = reference.actions[index] if index < len(reference.actions) else None
        cand = candidate.actions[index] if index < len(candidate.actions) else None
        stage_found: list[Violation] = []
        if ref is None or cand is None:
            issued_in = "reference" if cand is None else "candidate"
            stage_found.append(Violation(
                "action_missing", f"action {index}", index, None, None, None, len(reference.actions),
                len(candidate.actions),
                f"action {index}: issued in {issued_in} only (reference {len(reference.actions)} actions, "
                f"candidate {len(candidate.actions)} actions)"))
            actions.append(ActionComparison(index, (ref or cand).action.kind, None, None, None, None, None))
            violations += stage_found
        else:
            if ref.accepted != cand.accepted:
                stage_found.append(Violation(
                    "stage_accepted", f"action {index}", index, None, None, None, ref.accepted, cand.accepted,
                    f"action {index}: reference accepted={ref.accepted}, candidate accepted={cand.accepted}"))
            if ref.held_object_id != cand.held_object_id:
                stage_found.append(Violation(
                    "stage_held", f"action {index}", index, None, None, None, ref.held_object_id, cand.held_object_id,
                    f"action {index}: held object reference={ref.held_object_id!r}, "
                    f"candidate={cand.held_object_id!r}"))
            after, found = _compare_state(f"action {index}", index, ref.after, cand.after, tolerances)
            violations += stage_found + found
            actions.append(ActionComparison(index, ref.action.kind, ref.accepted, cand.accepted, ref.held_object_id,
                                            cand.held_object_id, after))
        if stage_divergence is None and stage_found:
            stage_divergence = _stage_divergence(index, reference, candidate, ref, cand)
    settled = None
    if reference.settled is not None and candidate.settled is not None:
        settled, found = _compare_state("settled", None, reference.settled, candidate.settled, tolerances)
        violations += found
    elif reference.settled is not None or candidate.settled is not None:
        present = "reference" if candidate.settled is None else "candidate"
        violations.append(Violation(
            "settled_missing", "settled", None, None, None, None,
            reference.settled is not None, candidate.settled is not None,
            f"settled: present in {present} only"))
    final = FinalComparison(
        reference.outcome, candidate.outcome, reference.outcome.distance_cm, candidate.outcome.distance_cm,
        reference.mean_sim_time_s(), candidate.mean_sim_time_s(), reference.mean_wall_time_s(),
        candidate.mean_wall_time_s())
    for name in _OUTCOME_FIELDS:
        if not final.agrees(name):
            violations.append(Violation(
                f"final_{name}", "final", None, None, None, None, getattr(reference.outcome, name),
                getattr(candidate.outcome, name),
                f"final {name}: reference={getattr(reference.outcome, name)}, "
                f"candidate={getattr(candidate.outcome, name)}"))
    frames = min(len(reference.captures), len(candidate.captures))
    identical = reference.captures == candidate.captures if frames else None
    return ParityReport(
        scenario=reference.scenario, seed=reference.seed, reference=_backend_label(reference.environment),
        candidate=_backend_label(candidate.environment), tolerances=tolerances,
        within_tolerance=not violations, violations=tuple(violations),
        initial_divergences=tuple(initial_divergences),
        first_action_difference=_first_action_difference(reference, candidate),
        first_stage_divergence=stage_divergence, initial=initial,
        actions=tuple(actions), settled=settled, final=final, frame_hashes_identical=identical,
        frames_compared=frames, captures=(len(reference.captures), len(candidate.captures)))


def _stage_divergence(index: int, reference: Trace, candidate: Trace, ref: ActionRecord | None,
                      cand: ActionRecord | None) -> StageDivergence:
    """The :class:`StageDivergence` for action ``index``: each side's stage
    facts as it recorded them (``None`` for a side that did not issue the
    action), with both traces' action counts."""
    return StageDivergence(
        index=index, kind=(ref or cand).action.kind,
        reference_accepted=None if ref is None else ref.accepted,
        candidate_accepted=None if cand is None else cand.accepted,
        reference_held=None if ref is None else ref.held_object_id,
        candidate_held=None if cand is None else cand.held_object_id,
        reference_detail=None if ref is None else ref.detail,
        candidate_detail=None if cand is None else cand.detail,
        reference_action_count=len(reference.actions), candidate_action_count=len(candidate.actions))


_EPISODE_FIELDS = ("scenario", "seed", "variation_cm")


def _require_same_episode(reference: Trace, candidate: Trace) -> None:
    """Refuse to compare traces of different episodes, naming the field that
    differs.  ``variation_cm`` is checked as strictly as scenario and seed: a
    trace recorded at another variation describes another scene, so a
    reference regenerated without ``--variation-cm`` must never be compared
    (or replayed, which compares its own result) against the committed set."""
    for name in _EPISODE_FIELDS:
        ref, cand = getattr(reference, name), getattr(candidate, name)
        if ref != cand:
            raise ValueError(f"traces describe different episodes: {name} differs (reference {ref!r}, "
                             f"candidate {cand!r})")


def _first_action_difference(reference: Trace, candidate: Trace) -> ActionDifference | None:
    """The first index at which the traces issued different actions, if any."""
    for index in range(max(len(reference.actions), len(candidate.actions))):
        ref = reference.actions[index].action if index < len(reference.actions) else None
        cand = candidate.actions[index].action if index < len(candidate.actions) else None
        if ref != cand:
            return ActionDifference(index, ref, cand)
    return None


def _backend_label(environment: dict[str, str | None]) -> str:
    return (f"{environment.get('sim_backend')}/{environment.get('physics_engine')} "
            f"{environment.get('simulator_version')}")


def _opt(value: float | None) -> str:
    return "None" if value is None else f"{value:.3f}"


def _opt_time(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _action_text(action: Action | None) -> str:
    """An ``Action`` as its non-None fields (``none`` when it was not issued)."""
    return "none (not issued)" if action is None else json.dumps(_action_to_dict(action))


def _state_row(label: str, state: StateComparison, ref_accepted: bool | None, cand_accepted: bool | None,
               ref_held: str | None, cand_held: str | None) -> str:
    accepted = "-" if ref_accepted is None else f"{'yes' if ref_accepted else 'no'}/{'yes' if cand_accepted else 'no'}"
    held = "-" if ref_held is None and cand_held is None else f"{ref_held or '-'}/{cand_held or '-'}"
    return (f"| {label} | {state.max_object_xy_cm:.3f} | {state.max_object_z_cm:.3f} | "
            f"{state.max_object_angle_deg:.2f} | {state.ee_position_cm:.3f} | {state.ee_orientation_deg:.2f} "
            f"| {accepted} | {held} |")


def _without_label(message: str, state: str) -> str:
    """A violation message without its leading snapshot label (``initial:`` or
    ``initial <object>:``, ``action 3:`` ...), for lines that name the
    snapshot themselves."""
    return message[len(state):].lstrip(": ")


def _detail_text(detail: str | None) -> str:
    return "none (not issued)" if detail is None else json.dumps(detail)


def _stage_divergence_lines(divergence: StageDivergence | None) -> list[str]:
    """The lines that open the report when the traces' stages diverged: the
    first differing action index with how the stages differ, and both
    backends' ``detail`` strings for that action.  Nothing when they do not."""
    if divergence is None:
        return []
    reasons: list[str] = []
    if divergence.reference_accepted is None or divergence.candidate_accepted is None:
        reasons.append("issued in candidate only" if divergence.reference_accepted is None
                       else "issued in reference only")
    else:
        if divergence.reference_accepted != divergence.candidate_accepted:
            reasons.append(f"accepted reference={divergence.reference_accepted}, "
                           f"candidate={divergence.candidate_accepted}")
        if divergence.reference_held != divergence.candidate_held:
            reasons.append(f"held reference={divergence.reference_held!r}, candidate={divergence.candidate_held!r}")
    index = divergence.index
    counts = (f"(reference {divergence.reference_action_count} actions, "
              f"candidate {divergence.candidate_action_count} actions)")
    return [
        f"stage divergence: first differing action index {index} ({divergence.kind}): {'; '.join(reasons)} {counts}",
        f"stage divergence: action {index} detail reference={_detail_text(divergence.reference_detail)} "
        f"candidate={_detail_text(divergence.candidate_detail)}",
    ]


def _initial_difference_line(report: ParityReport) -> str | None:
    """The line reporting a differing initial state (``None`` when the initial
    snapshots agree within the tolerances).  It is informational: backends
    legitimately start differently, so the initial state is never gated."""
    if not report.initial_divergences:
        return None
    described = "; ".join(_without_label(divergence.message, divergence.state)
                          for divergence in report.initial_divergences)
    return f"initial state differs between backends (not gated): {described}"


def format_report(report: ParityReport) -> str:
    """The parity report as a markdown document (tables plus the violation list).

    A stage divergence (one trace stopped early, or an action's accepted flag
    or held object differs) opens the document -- the first differing action
    index and both backends' ``detail`` strings come first, because every
    later row follows from that action -- followed by the header, the
    informational lines (differing action lists; a differing initial state,
    reported but not gated), the tables, and the violations.
    """
    tol = report.tolerances
    final = report.final
    lines = _stage_divergence_lines(report.first_stage_divergence)
    lines += [
        f"parity: scenario={report.scenario} seed={report.seed} reference={report.reference} "
        f"candidate={report.candidate}",
        f"tolerances (characterization, not the task oracle): object XY {tol.object_xy_cm} cm, "
        f"Z {tol.object_z_cm} cm, angle {tol.object_angle_deg} deg; end-effector {tol.ee_position_cm} cm, "
        f"{tol.ee_orientation_deg} deg",
    ]
    if report.first_action_difference is not None:
        difference = report.first_action_difference
        lines.append(f"warning: the traces issued different actions (informational, not gated); first difference at "
                     f"action {difference.index}: reference {_action_text(difference.reference)}, "
                     f"candidate {_action_text(difference.candidate)}")
    initial_line = _initial_difference_line(report)
    if initial_line is not None:
        lines.append(initial_line)
    lines += [
        "",
        "| step | max object XY (cm) | max object Z (cm) | max object angle (deg) | EE position (cm) "
        "| EE angle (deg) | accepted (ref/cand) | held (ref/cand) |",
        "|---|---|---|---|---|---|---|---|",
        _state_row("initial", report.initial, None, None, None, None),
    ]
    for action in report.actions:
        if action.after is None:
            lines.append(f"| action {action.index} ({action.kind}) | issued on one side only | | | | | | |")
        else:
            lines.append(_state_row(f"action {action.index} ({action.kind})", action.after, action.reference_accepted,
                                    action.candidate_accepted, action.reference_held, action.candidate_held))
    if report.settled is not None:
        lines.append(_state_row("settled", report.settled, None, None, None, None))
    lines += ["", "| outcome | reference | candidate | agree |", "|---|---|---|---|"]
    for name in _OUTCOME_FIELDS:
        ref, cand = getattr(final.reference, name), getattr(final.candidate, name)
        lines.append(f"| {name} | {ref} | {cand} | {'yes' if ref == cand else 'NO'} |")
    lines.append(f"| distance to goal (cm) | {_opt(final.reference_distance_cm)} | "
                 f"{_opt(final.candidate_distance_cm)} | - |")
    lines.append(f"| mean sim time per action (s) | {final.reference_mean_sim_time_s:.4f} | "
                 f"{final.candidate_mean_sim_time_s:.4f} | - |")
    lines.append(f"| mean wall time per action (s) | {_opt_time(final.reference_mean_wall_time_s)} | "
                 f"{_opt_time(final.candidate_mean_wall_time_s)} | - |")
    if report.frame_hashes_identical is None:
        frames = f"not comparable ({report.captures[0]} reference / {report.captures[1]} candidate captures)"
    else:
        frames = f"{'identical' if report.frame_hashes_identical else 'different'} ({report.frames_compared} compared)"
        if report.captures[0] != report.captures[1]:
            frames += f"; capture count mismatch ({report.captures[0]} reference / {report.captures[1]} candidate)"
    lines.append(f"| frame hashes (informational) | {frames} | | |")
    lines.append("")
    if report.violations:
        lines.append(f"violations ({len(report.violations)}):")
        lines.extend(f"- {violation.message}" for violation in report.violations)
    else:
        lines.append("violations: none")
    lines.append(f"within_tolerance: {report.within_tolerance}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
_ACTION_FIELDS = ("kind", "x_cm", "y_cm", "z_cm", "state", "object_id", "goal_xy_cm")


def _action_to_dict(action: Action) -> dict[str, Any]:
    return {name: getattr(action, name) for name in _ACTION_FIELDS if getattr(action, name) is not None}


def _action_from_dict(data: Any, *, context: str = "action") -> Action:
    if not isinstance(data, dict):
        raise ValueError(f"invalid parity trace: expected object at {context}, got {type(data).__name__}")
    kind = _req(data, "kind", context)
    coords: dict[str, float | None] = {}
    for coord in ("x_cm", "y_cm", "z_cm"):
        raw = data.get(coord)
        if raw is not None:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise ValueError(f"invalid parity trace: {context}.{coord} must be a finite number, got {raw!r}")
            coords[coord] = float(raw)
        else:
            coords[coord] = None
    goal = data.get("goal_xy_cm")
    goal_pair = None if goal is None else _req_floats(data, "goal_xy_cm", context, length=2)
    return Action(kind, coords["x_cm"], coords["y_cm"], coords["z_cm"], data.get("state"),
                  data.get("object_id"), goal_pair)


def trace_to_dict(trace: Trace) -> dict[str, Any]:
    """JSON-ready dict with a fixed key order.  Identical snapshots are stored
    once: ``states[0]`` is ``initial`` and every action references its
    ``before``/``after`` state by index (``settled`` too).  ``wall_time_s`` is
    deliberately absent: it is the one per-run volatile measurement besides
    ``recorded_at``, and leaving it out keeps a regenerated fixture's diff down
    to that single line."""
    states: list[SimState] = []
    indices: dict[SimState, int] = {}

    def intern(state: SimState) -> int:
        if state not in indices:
            indices[state] = len(states)
            states.append(state)
        return indices[state]

    intern(trace.initial)
    actions = [{"index": record.index, "action": _action_to_dict(record.action), "accepted": record.accepted,
                "detail": record.detail, "held_object_id": record.held_object_id, "steps": record.steps,
                "sim_time_s": record.sim_time_s, "before": intern(record.before), "after": intern(record.after)}
               for record in trace.actions]
    settled = None if trace.settled is None else intern(trace.settled)
    return {
        "schema_version": trace.schema_version,
        "origin": trace.origin,
        "recorded_at": trace.recorded_at,
        "scenario": trace.scenario,
        "seed": trace.seed,
        "variation_cm": trace.variation_cm,
        "max_actions": trace.max_actions,
        "environment": dict(trace.environment),
        "states": [asdict(state) for state in states],
        "actions": actions,
        "outcome": asdict(trace.outcome),
        "placement": None if trace.placement is None else asdict(trace.placement),
        "settled": settled,
        "captures": [{"primary": asdict(capture.primary), "auxiliary": [asdict(aux) for aux in capture.auxiliary]}
                     for capture in trace.captures],
    }


def _floats(values: Iterable[Any]) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"invalid parity trace: non-finite JSON constant {token!r}")


def _req(data: Any, key: str, context: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"invalid parity trace: expected object at {context}, got {type(data).__name__}")
    if key not in data:
        raise ValueError(f"invalid parity trace: missing required field {context}.{key!r}")
    return data[key]


def _req_bool(data: dict[str, Any], key: str, context: str) -> bool:
    value = _req(data, key, context)
    if not isinstance(value, bool):
        raise ValueError(f"invalid parity trace: {context}.{key} must be a bool, got {type(value).__name__}")
    return value


def _req_finite_number(data: dict[str, Any], key: str, context: str) -> float:
    value = _req(data, key, context)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid parity trace: {context}.{key} must be a finite number, got {value!r}")
    return float(value)


def _req_int(data: dict[str, Any], key: str, context: str) -> int:
    value = _req(data, key, context)
    if type(value) is not int:
        raise ValueError(f"invalid parity trace: {context}.{key} must be an int, got {value!r}")
    return value


def _req_str(data: dict[str, Any], key: str, context: str) -> str:
    value = _req(data, key, context)
    if not isinstance(value, str):
        raise ValueError(f"invalid parity trace: {context}.{key} must be a str, got {type(value).__name__}")
    return value


def _req_floats(data: dict[str, Any], key: str, context: str, *, length: int | None = None) -> tuple[float, ...]:
    value = _req(data, key, context)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"invalid parity trace: {context}.{key} must be a sequence, got {type(value).__name__}")
    if length is not None and len(value) != length:
        raise ValueError(f"invalid parity trace: {context}.{key} must have length {length}, got {len(value)}")
    result: list[float] = []
    for idx, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(
                f"invalid parity trace: {context}.{key}[{idx}] must be a finite number, got {item!r}"
            )
        result.append(float(item))
    return tuple(result)


def _req_state_index(value: Any, state_count: int, context: str) -> int:
    if type(value) is not int:
        raise ValueError(
            f"invalid parity trace: {context} must be a non-bool int state index, got {value!r}"
        )
    if not (0 <= value < state_count):
        raise IndexError(
            f"{context} state index {value} out of range [0, {state_count})"
        )
    return value


def _req_xy_pair(data: dict[str, Any], key: str, context: str) -> tuple[float, float]:
    pair = _req_floats(data, key, context, length=2)
    return (pair[0], pair[1])


def _state_from_dict(data: dict[str, Any], *, context: str = "state") -> SimState:
    raw_objects = _req(data, "objects", context)
    if not isinstance(raw_objects, (list, tuple)):
        raise ValueError(f"invalid parity trace: {context}.objects must be a list")
    objects = tuple(
        ObjectState(
            _req_int(o, "body_id", f"{context}.objects[{i}]"),
            _req(o, "object_id", f"{context}.objects[{i}]"),
            _req(o, "color", f"{context}.objects[{i}]"),
            _req_floats(o, "position_m", f"{context}.objects[{i}]", length=3),
            _req_floats(o, "quaternion_xyzw", f"{context}.objects[{i}]", length=4),
            _req_floats(o, "linear_velocity", f"{context}.objects[{i}]", length=3),
            _req_floats(o, "angular_velocity", f"{context}.objects[{i}]", length=3),
            _req_bool(o, "held", f"{context}.objects[{i}]"),
        )
        for i, o in enumerate(raw_objects))
    held_id = _req(data, "held_id", context)
    return SimState(
        _req(data, "backend", context),
        _req(data, "physics_engine", context),
        _req_finite_number(data, "sim_time_s", context),
        _req_int(data, "step_count", context),
        _req_floats(data, "joint_positions_rad", context),
        _req_floats(data, "finger_positions", context),
        _req_floats(data, "ee_position_m", context, length=3),
        _req_floats(data, "ee_quaternion_xyzw", context, length=4),
        objects,
        None if held_id is None else _req_int(data, "held_id", context),
    )


def _frame_from_dict(data: dict[str, Any], *, context: str = "frame") -> FrameHashes:
    raw_shape = _req(data, "shape", context)
    if not isinstance(raw_shape, (list, tuple)):
        raise ValueError(f"invalid parity trace: {context}.shape must be a sequence, got {type(raw_shape).__name__}")
    shape: list[int] = []
    for idx, dim in enumerate(raw_shape):
        if type(dim) is not int:
            raise ValueError(f"invalid parity trace: {context}.shape[{idx}] must be an int, got {dim!r}")
        shape.append(dim)
    return FrameHashes(
        tuple(shape),
        _req_str(data, "rgb", context),
        _req_str(data, "depth_m", context),
        _req_str(data, "segmentation_ids", context),
    )


_TRACE_KEYS = ("origin", "recorded_at", "scenario", "seed", "variation_cm", "max_actions", "environment",
               "states", "actions", "outcome", "placement", "settled", "captures")


_OUTCOME_BOOL_FIELDS = ("success", "grasped", "released", "placed", "terminated")
_PLACEMENT_BOOL_FIELDS = ("success", "released", "at_target", "on_table", "stationary")
_PLACEMENT_XY_FIELDS = ("target_xy_cm", "actual_xy_cm")
_PLACEMENT_NUMBER_FIELDS = ("distance_cm", "tolerance_cm")


def _trace_from_validated(data: dict[str, Any]) -> Trace:
    environment = data["environment"]
    if not isinstance(environment, dict):
        raise ValueError(f"invalid parity trace: expected object at environment, got {type(environment).__name__}")
    states = [_state_from_dict(item, context=f"states[{i}]") for i, item in enumerate(data["states"])]
    state_count = len(states)
    raw_settled = data["settled"]
    settled_state = None if raw_settled is None else states[_req_state_index(raw_settled, state_count, "settled")]
    placement = data["placement"]
    placement_obj: PlacementEvaluation | None = None
    if placement is not None:
        if not isinstance(placement, dict):
            raise ValueError(f"invalid parity trace: expected object at placement, got {type(placement).__name__}")
        if "tolerance_cm" not in placement:
            # Traces recorded before PlacementEvaluation grew tolerance_cm (#143)
            # omit it; every parity recording path applies the catalog default.
            placement = {**placement,
                         "tolerance_cm": PlacementEvaluation.__dataclass_fields__["tolerance_cm"].default}
        placement_kwargs: dict[str, Any] = {}
        for name in PlacementEvaluation.__dataclass_fields__:
            if name in _PLACEMENT_XY_FIELDS:
                placement_kwargs[name] = _req_xy_pair(placement, name, "placement")
            elif name in _PLACEMENT_BOOL_FIELDS:
                placement_kwargs[name] = _req_bool(placement, name, "placement")
            elif name in _PLACEMENT_NUMBER_FIELDS:
                placement_kwargs[name] = _req_finite_number(placement, name, "placement")
            else:
                placement_kwargs[name] = _req(placement, name, "placement")
        placement_obj = PlacementEvaluation(**placement_kwargs)
    raw_outcome = data["outcome"]
    if not isinstance(raw_outcome, dict):
        raise ValueError(f"invalid parity trace: expected object at outcome, got {type(raw_outcome).__name__}")
    outcome_kwargs: dict[str, Any] = {}
    for name in OutcomeRecord.__dataclass_fields__:
        if name in _OUTCOME_BOOL_FIELDS:
            outcome_kwargs[name] = _req_bool(raw_outcome, name, "outcome")
        elif name == "distance_cm":
            raw_dist = _req(raw_outcome, name, "outcome")
            if raw_dist is not None:
                if (isinstance(raw_dist, bool) or not isinstance(raw_dist, (int, float))
                        or not math.isfinite(raw_dist)):
                    raise ValueError(
                        f"invalid parity trace: outcome.distance_cm must be None or a finite number, got {raw_dist!r}"
                    )
                raw_dist = float(raw_dist)
            outcome_kwargs[name] = raw_dist
        else:
            outcome_kwargs[name] = _req(raw_outcome, name, "outcome")
    captures: list[CaptureHashes] = []
    for i, capture in enumerate(data["captures"]):
        capture_ctx = f"captures[{i}]"
        raw_aux = _req(capture, "auxiliary", capture_ctx)
        if not isinstance(raw_aux, (list, tuple)):
            raise ValueError(
                f"invalid parity trace: {capture_ctx}.auxiliary must be a sequence, got {type(raw_aux).__name__}"
            )
        captures.append(CaptureHashes(
            _frame_from_dict(_req(capture, "primary", capture_ctx), context=f"{capture_ctx}.primary"),
            tuple(_frame_from_dict(aux, context=f"{capture_ctx}.auxiliary[{j}]") for j, aux in enumerate(raw_aux)),
        ))
    raw_seed = data["seed"]
    if type(raw_seed) is not int:
        raise ValueError(f"trace.seed must be an int, got {raw_seed!r}")
    return Trace(
        schema_version=data["schema_version"], origin=data["origin"], recorded_at=data["recorded_at"],
        scenario=data["scenario"], seed=raw_seed,
        variation_cm=_req_finite_number(data, "variation_cm", "trace"),
        max_actions=_req_int(data, "max_actions", "trace"), environment=dict(environment), initial=states[0],
        actions=tuple(
            ActionRecord(
                _req_int(item, "index", f"actions[{i}]"),
                _action_from_dict(_req(item, "action", f"actions[{i}]"), context=f"actions[{i}].action"),
                _req_bool(item, "accepted", f"actions[{i}]"),
                _req(item, "detail", f"actions[{i}]"),
                _req(item, "held_object_id", f"actions[{i}]"),
                _req_int(item, "steps", f"actions[{i}]"),
                _req_finite_number(item, "sim_time_s", f"actions[{i}]"),
                # Wall time is not stored; a trace read from disk reports none.
                None,
                states[_req_state_index(_req(item, "before", f"actions[{i}]"), state_count, f"actions[{i}].before")],
                states[_req_state_index(_req(item, "after", f"actions[{i}]"), state_count, f"actions[{i}].after")],
            )
            for i, item in enumerate(data["actions"])),
        outcome=OutcomeRecord(**outcome_kwargs),
        placement=placement_obj,
        settled=settled_state,
        captures=tuple(captures))


def trace_from_dict(data: Any) -> Trace:
    """Rebuild a :class:`Trace` from :func:`trace_to_dict` output.

    Validates the schema version and the trace's shape, so that a parseable
    but shape-invalid document (a truncated or hand-edited file, some other
    JSON) is reported as a data error -- a ``ValueError`` naming what is
    wrong -- instead of surfacing as a ``KeyError``/``IndexError`` from deep
    inside the parser.  ``wall_time_s`` is not part of the file format; every
    restored action has ``wall_time_s=None``.
    """
    if not isinstance(data, dict):
        raise ValueError(f"not a parity trace: expected a JSON object, got {type(data).__name__}")
    version = data.get("schema_version")
    if type(version) is not int or version != TRACE_SCHEMA_VERSION:
        raise ValueError(f"unsupported trace schema_version {version!r}; expected {TRACE_SCHEMA_VERSION}")
    missing = [key for key in _TRACE_KEYS if key not in data]
    if missing:
        raise ValueError(f"not a parity trace: missing {', '.join(repr(key) for key in missing)}")
    for key in ("states", "actions", "captures"):
        if not isinstance(data[key], (list, tuple)):
            raise ValueError(
                f"invalid parity trace: {key!r} must be a list or tuple, got {type(data[key]).__name__}"
            )
    if not data["states"]:
        raise ValueError("not a parity trace: 'states' is empty (states[0] is the initial state)")
    try:
        return _trace_from_validated(data)
    except ValueError as exc:
        if str(exc).startswith("invalid parity trace:"):
            raise
        raise ValueError(f"malformed parity trace: {type(exc).__name__}: {exc}") from exc
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"malformed parity trace: {type(exc).__name__}: {exc}") from exc


def _scalar_array(value: Any) -> bool:
    """A list/tuple holding only scalars (a pose, a velocity, a frame shape)."""
    return isinstance(value, (list, tuple)) and not any(isinstance(item, (dict, list, tuple)) for item in value)


def _flat_dict(value: Any) -> bool:
    """A dict whose values are all scalars or scalar arrays (an object, an outcome)."""
    return isinstance(value, dict) and all(
        not isinstance(item, (dict, list, tuple)) or _scalar_array(item) for item in value.values())


def _json_text(value: Any, indent: int = 0) -> str:
    """Deterministic JSON text: scalar arrays and flat dicts (one object, one
    action, one outcome) stay on a single line and everything else gets one
    item per line, so a trace stays small and a regenerated fixture diffs
    field by field."""
    pad = " " * indent
    if isinstance(value, dict):
        if _flat_dict(value):
            return json.dumps(value, allow_nan=False)
        items = [f"{pad} {json.dumps(key)}: {_json_text(item, indent + 1)}" for key, item in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, (list, tuple)):
        if _scalar_array(value):
            return json.dumps(value, allow_nan=False)
        items = [f"{pad} {_json_text(item, indent + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, allow_nan=False)


def write_trace(trace: Trace, path: str | Path) -> None:
    """Write ``trace`` as JSON (see :func:`_json_text`) with a trailing newline."""
    Path(path).write_text(_json_text(trace_to_dict(trace)) + "\n", encoding="utf-8")


def read_trace(path: str | Path) -> Trace:
    """Read a trace written by :func:`write_trace`."""
    return trace_from_dict(
        json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    )


def fixture_name(scenario: str, seed: int) -> str:
    """File name of the parity fixture for one scenario/seed (``<scenario>-<seed>.json``)."""
    return f"{scenario}-{seed}.json"


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _sim_factory(backend: str | None, engine: str | None) -> tuple[str, Callable[..., Any]]:
    """Resolve ``(backend, sim_factory)`` for the CLI: an explicit backend wins,
    else ``ROBOARM_SIM_BACKEND`` (PyBullet by default).  ``engine`` overrides
    the CoppeliaSim engine only; the factory always comes from ``sim_factory_for``."""
    resolved = resolve_sim_backend(backend)
    if engine is None:
        return resolved, sim_factory_for(resolved)
    if resolved != "coppeliasim":
        raise ValueError("--engine applies to --sim-backend coppeliasim only")
    current = coppelia_settings()
    settings = replace(current, engine=engine)
    return resolved, sim_factory_for(resolved, settings)


def _seed_list(text: str) -> list[int]:
    """Parse ``"0,1,2"`` into ``[0, 1, 2]`` (non-empty, unique, integer seeds only)."""
    try:
        seeds = [int(item) for item in text.split(",")]
    except ValueError:
        seeds = []
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f"must be a comma-separated list of unique integers, got {text!r}")
    return seeds


def _simulator_line(environment: dict[str, str | None]) -> str:
    return (f"simulator={environment.get('sim_backend')} engine={environment.get('physics_engine')} "
            f"version={environment.get('simulator_version')}")


def _outcome_line(trace: Trace) -> str:
    outcome = trace.outcome
    return (f"scenario={outcome.scenario} seed={outcome.seed} success={outcome.success} "
            f"grasped={outcome.grasped} released={outcome.released} placed={outcome.placed} "
            f"terminated={outcome.terminated} actions={outcome.action_count} "
            f"distance_cm={outcome.distance_cm} detail={outcome.detail}")


def _write(trace: Trace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(trace, path)


def _build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """``(parser, subparsers)`` for ``python -m roboarm.parity``."""
    parser = argparse.ArgumentParser(
        prog="python -m roboarm.parity",
        description="Cross-backend parity for the scripted baseline: record action traces, replay them on "
                    "another simulator backend, and compare with characterization tolerances (the task oracle "
                    "is never changed). compare and replay exit 1 when the traces diverge.")
    backend = argparse.ArgumentParser(add_help=False)
    backend.add_argument("--sim-backend", choices=list(SIM_BACKENDS),
                         help=f"simulator backend for every episode (default: {SIM_BACKEND_DEFAULT}, or the "
                              f"{SIM_BACKEND_ENV} environment variable when set)")
    backend.add_argument("--engine", type=str.lower, choices=list(COPPELIA_ENGINES),
                         help=f"physics engine for the coppeliasim backend, case-insensitive (default: "
                              f"{COPPELIA_ENGINE_ENV}, or {COPPELIA_ENGINE_DEFAULT}); requires "
                              f"--sim-backend coppeliasim")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="{record,replay,compare,catalog}")
    subparser_of = {name: subparsers.add_parser(name, parents=[backend] if name != "compare" else [],
                                                help=help) for name, help in (
        ("record", "run the scripted baseline and write its trace"),
        ("replay", "execute a recorded action list verbatim on a backend and compare"),
        ("compare", "compare two trace JSON files and print the parity table"),
        ("catalog", "record every scenario for every seed into a directory"),
    )}
    record = subparser_of["record"]
    record.add_argument("--scenario", choices=scenario_names(), required=True)
    record.add_argument("--seed", type=int, required=True)
    record.add_argument("--out", type=Path, required=True, help="trace JSON to write")
    record.add_argument("--variation-cm", type=float, default=0.0)
    replay = subparser_of["replay"]
    replay.add_argument("--reference", type=Path, required=True, help="trace JSON whose actions are replayed")
    replay.add_argument("--out", type=Path, help="also write the replayed trace JSON")
    compare = subparser_of["compare"]
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    catalog = subparser_of["catalog"]
    catalog.add_argument("--seeds", type=_seed_list, required=True, help="comma-separated seeds, e.g. 0,1,2")
    catalog.add_argument("--out-dir", type=Path, required=True,
                         help="directory receiving <scenario>-<seed>.json for every episode")
    catalog.add_argument("--variation-cm", type=float, default=0.0)
    return parser, subparser_of


def _run(args: argparse.Namespace, subparser: argparse.ArgumentParser) -> int:
    try:
        return _dispatch(args)
    except (OSError, ValueError) as exc:
        subparser.error(str(exc))


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "record":
        _backend, factory = _sim_factory(args.sim_backend, args.engine)
        trace = record_trace(args.scenario, seed=args.seed, sim_factory=factory, variation_cm=args.variation_cm)
        _write(trace, args.out)
        print(_simulator_line(trace.environment))
        print(_outcome_line(trace))
        print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
        return 0
    if args.command == "replay":
        reference = read_trace(args.reference)
        _backend, factory = _sim_factory(args.sim_backend, args.engine)
        trace = replay_trace(reference, sim_factory=factory)
        if args.out is not None:
            _write(trace, args.out)
        report = compare_traces(reference, trace)
        print(format_report(report))
        return 0 if report.within_tolerance else 1
    if args.command == "compare":
        report = compare_traces(read_trace(args.reference), read_trace(args.candidate))
        print(format_report(report))
        return 0 if report.within_tolerance else 1
    _backend, factory = _sim_factory(args.sim_backend, args.engine)
    traces = record_catalog(scenario_names(), args.seeds, sim_factory=factory, variation_cm=args.variation_cm)
    for trace in traces:
        _write(trace, args.out_dir / fixture_name(trace.scenario, trace.seed))
    print(_simulator_line(traces[0].environment))
    print("| scenario | seed | success | grasped | released | placed | terminated | actions | distance_cm | detail |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for trace in traces:
        outcome = trace.outcome
        print(f"| {outcome.scenario} | {outcome.seed} | {outcome.success} | {outcome.grasped} | "
              f"{outcome.released} | {outcome.placed} | {outcome.terminated} | {outcome.action_count} | "
              f"{outcome.distance_cm} | {outcome.detail} |")
    print(f"wrote {len(traces)} traces to {args.out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand and return its exit status: ``compare``/``replay``
    return 0 within tolerance and 1 on divergence; usage and data errors exit 2."""
    parser, subparser_of = _build_parser()
    args = parser.parse_args(argv)
    return _run(args, subparser_of[args.command])


if __name__ == "__main__":
    sys.exit(main())
