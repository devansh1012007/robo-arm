"""Cross-backend parity harness: recording proxy, replay, comparison, serialization, CLI.

The committed PyBullet fixtures under ``tests/backend/fixtures/parity`` are the
reference: every run re-records and replays them on the default backend and
fails with the exact deltas when it drifts.  They were recorded with
``--variation-cm 2``, so each seed is a distinct seeded scene and the set keeps
its honest failures (episodes the oracle rejects).  The comparison,
serialization, CLI, and fixture-gate paths are unit-tested with a physics-free
``FakeSim`` (a divergence is built by hand, not by waiting for physics), and
the CoppeliaSim branch is exercised through a stub module injected into
``sys.modules`` -- neither the real backend nor its ZeroMQ client is imported
here.
"""
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from roboarm import evaluation, parity
from roboarm.backends import default_sim_factory, package_version, sim_factory_for
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.evaluation import evaluate_scenario
from roboarm.parity import DEFAULT_TOLERANCES
from roboarm.scenarios import make_scenario, scenario_names
from roboarm.settings import (
    COPPELIA_CLIENT_PACKAGE,
    COPPELIA_ENGINE_ENV,
    COPPELIA_HOST_ENV,
    COPPELIA_PORT_ENV,
    SIM_BACKEND_ENV,
)
from roboarm.state import ObjectState, SimState
from roboarm.types import Action, ActionResult, CameraFrame, ObjectEstimate

_REPOSITORY = Path(__file__).resolve().parents[2]
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "parity"
FIXTURE_SEEDS = (0, 1, 2)
# The committed set is recorded with ``catalog --variation-cm 2``: at variation 0
# ``make_scenario`` returns the base layout for every seed, so the three fixtures
# per scenario would be the same scene and the set would hold no honest failure.
FIXTURE_VARIATION_CM = 2.0
FIXTURE_SIZE_LIMIT_BYTES = 25_000
_OUTCOME_FIELDS = ("success", "grasped", "released", "placed", "terminated")
_SIMULATOR_VARIABLES = (SIM_BACKEND_ENV, COPPELIA_HOST_ENV, COPPELIA_PORT_ENV, COPPELIA_ENGINE_ENV)
try:
    _CLIENT_VERSION = metadata.version(COPPELIA_CLIENT_PACKAGE)
except metadata.PackageNotFoundError:
    _CLIENT_VERSION = None
# ``FakeSim`` numbers the target body 10; the scripted evaluator must see it.
_ESTIMATE = ObjectEstimate("body-10", "blue", 28.0, 18.0, 5.0, 5.0, 1.0, True, 10)


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------
def _frame(seed=0):
    """A tiny deterministic CameraFrame with one auxiliary view."""
    def make(frame_id):
        return CameraFrame(frame_id, 0.0, np.full((4, 4, 3), seed + frame_id, dtype=np.uint8),
                           np.full((4, 4), 0.5 + seed, dtype=np.float32),
                           np.full((4, 4), frame_id, dtype=np.int32), SimpleNamespace())
    return replace(make(1), auxiliary_frames=(make(2),))


class FakeSim:
    """Physics-free TableSim stand-in: every move is accepted, closing the
    gripper holds the target, opening it sets the target down at ``drop_xy``
    (the scenario goal unless given), and ``read_state`` reports all of it
    through ``SimState``.  ``reject_at`` rejects that action index before
    stepping, like a fingertip-guard rejection.  The ``p`` shim answers the
    shared placement oracle's reads (pose, velocity, AABB, settle steps)."""

    def __init__(self, scene, *, reject_at=None, drop_xy=None, backend="pybullet"):
        self.scene = scene
        self.objects = [SimpleNamespace(object_id=object_id, color=color, body_id=10 + index, height_cm=height)
                        for index, (object_id, color, _x, _y, height) in enumerate(scene.objects)]
        self.target = self.objects[0]
        # workspace cm: [x, y]; the body rests on the table.
        self.xy = {obj.object_id: [x, y] for obj, (_id, _c, x, y, _h) in zip(self.objects, scene.objects)}
        self.drop_xy = list(scene.goal_xy_cm if drop_xy is None else drop_xy)
        self.held = None
        self._grasp_constraint = None
        self.client = "fake-client"
        self.table_z = TABLE_Z_M
        self.backend = backend
        self.physics_engine = "bullet"
        self.simulator_version = None
        self.step_count = 0
        self.closed = False
        self.executed = []
        self.reject_at = reject_at
        self.frame = _frame()
        self.p = SimpleNamespace(
            stepSimulation=Mock(),
            getBasePositionAndOrientation=Mock(side_effect=self._body_pose),
            getBaseVelocity=Mock(return_value=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
            getAABB=Mock(return_value=((0.0, 0.0, TABLE_Z_M), (0.0, 0.0, TABLE_Z_M))),
        )

    def _position(self, obj):
        x, y = self.xy[obj.object_id]
        return (WORKSPACE_ORIGIN_M[0] + x / 100, WORKSPACE_ORIGIN_M[1] + y / 100,
                TABLE_Z_M + obj.height_cm / 200)

    def _body_pose(self, body_id, **_kwargs):
        obj = next(o for o in self.objects if o.body_id == body_id)
        return self._position(obj), (0.0, 0.0, 0.0, 1.0)

    def read_state(self):
        def state(obj):
            return ObjectState(obj.body_id, obj.object_id, obj.color, self._position(obj), (0.0, 0.0, 0.0, 1.0),
                               (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), obj is self.held)
        held_id = self.held.body_id if self.held is not None else None
        steps = self.step_count
        return SimState(self.backend, self.physics_engine, steps / 240, steps,
                        tuple(steps / 10000 + joint for joint in range(7)), (0.04, 0.04),
                        (0.4 + steps / 100000, -0.4, 1.05), (1.0, 0.0, 0.0, 0.0),
                        tuple(state(obj) for obj in self.objects), held_id)

    def _step(self, count):
        for _ in range(count):
            self.p.stepSimulation(physicsClientId=self.client)
        self.step_count += count

    def execute(self, action):
        self.executed.append(action)
        if self.reject_at == len(self.executed) - 1:
            return ActionResult(False, f"move rejected: fake rejection at {self.reject_at}")
        if action.kind == "gripper":
            if action.state == "closed":
                self.held = self.target
                self._grasp_constraint = 99
            else:
                self.held = None
                self._grasp_constraint = None
                self.xy[self.target.object_id] = list(self.drop_xy)
            self._step(120)
        else:
            self._step(180)
        return ActionResult(True, "accepted")

    def capture(self):
        return self.frame

    def close(self):
        self.closed = True


def fake_factory(record, **options):
    """A sim_factory building ``FakeSim`` instances and remembering ``(scene, gui, sim)``."""
    def factory(scene, *, gui=False):
        sim = FakeSim(scene, **options)
        record.append((scene, gui, sim))
        return sim
    return factory


def record_fake(*, record=None, scenario="two_object_sort", seed=0, max_actions=6, **options):
    """``record_trace`` on a ``FakeSim`` whose target the evaluator can see."""
    with patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(_ESTIMATE,))):
        factory = fake_factory([] if record is None else record, **options)
        return parity.record_trace(scenario, seed=seed, sim_factory=factory, max_actions=max_actions)


def replay_fake(trace, record=None, **options):
    return parity.replay_trace(trace, sim_factory=fake_factory([] if record is None else record, **options))


def coppelia_stub(record, sim_for):
    """``roboarm.coppelia_sim`` stand-in whose ``from_scenario`` records its keyword arguments."""
    stub = ModuleType("roboarm.backends.coppelia.sim")

    class CoppeliaTableSim:
        backend = "coppeliasim"

        @classmethod
        def from_scenario(cls, scene, *, gui=False, host, port, engine):
            record.append({"scene": scene, "gui": gui, "host": host, "port": port, "engine": engine})
            sim = sim_for(scene)
            sim.backend, sim.physics_engine = "coppeliasim", engine
            return sim

    stub.CoppeliaTableSim = CoppeliaTableSim
    return stub


@contextmanager
def simulator_env(**env):
    """Simulator variables cleared, no ``.env`` consulted, then ``env`` applied."""
    with patch.dict(os.environ), patch("roboarm.settings.load_local_env"):
        for name in _SIMULATOR_VARIABLES:
            os.environ.pop(name, None)
        os.environ.update(env)
        yield


def _with_object(state, object_id, *, dx_cm=0.0, dy_cm=0.0, dz_cm=0.0, yaw_deg=0.0, body_id=None):
    """``state`` with one object shifted/yawed (and optionally re-numbered)."""
    half = math.radians(yaw_deg) / 2
    def moved(obj):
        if obj.object_id != object_id:
            return obj
        x, y, z = obj.position_m
        return replace(obj, position_m=(x + dx_cm / 100, y + dy_cm / 100, z + dz_cm / 100),
                       quaternion_xyzw=(0.0, 0.0, math.sin(half), math.cos(half)),
                       body_id=obj.body_id if body_id is None else body_id)
    return replace(state, objects=tuple(moved(obj) for obj in state.objects))


def _after_perturbed(trace, index, object_id, **shift):
    """``trace`` with object ``object_id`` shifted in the after-state of action ``index``."""
    record = trace.actions[index]
    actions = list(trace.actions)
    actions[index] = replace(record, after=_with_object(record.after, object_id, **shift))
    return replace(trace, actions=tuple(actions))


def _with_initial_ee(trace, *, dx_cm=0.0, tilt_deg=0.0):
    """``trace`` whose initial end-effector is shifted and tilted, like another
    backend's home joint configuration."""
    initial = trace.initial
    x, y, z = initial.ee_position_m
    half = math.radians(tilt_deg) / 2
    return replace(trace, initial=replace(
        initial, ee_position_m=(x + dx_cm / 100, y, z),
        ee_quaternion_xyzw=(math.cos(half), 0.0, 0.0, math.sin(half))))


def _kinds(report):
    return [violation.kind for violation in report.violations]


def _compared_states(report):
    states = [report.initial] + [action.after for action in report.actions if action.after is not None]
    if report.settled is not None:
        states.append(report.settled)
    return states


def _max_deltas(report):
    fields = ("max_object_xy_cm", "max_object_z_cm", "max_object_angle_deg", "ee_position_cm", "ee_orientation_deg")
    return {field: max(getattr(state, field) for state in _compared_states(report)) for field in fields}


def _without_wall_time(trace):
    """``trace`` as it reads back from a file: wall time is measured per run
    and is not stored, so every action's ``wall_time_s`` is ``None``."""
    return replace(trace, actions=tuple(replace(record_, wall_time_s=None) for record_ in trace.actions))


# ---------------------------------------------------------------------------
# The build-stable fixture gate (shared by the FakeSim tests below and the PyBullet fixture tests)
# ---------------------------------------------------------------------------
# Move targets come from each backend's own perception.  Across pybullet builds
# they differ in the fifth decimal (measured on the CI runner: 0.00004 cm); a
# larger difference is a different action, not jitter.
ACTION_TARGET_TOLERANCE_CM = 0.5


def _goal(action):
    return None if action.goal_xy_cm is None else tuple(action.goal_xy_cm)


def _move_target(action):
    return (action.x_cm, action.y_cm, action.z_cm)


def _action_list_differences(reference, candidate):
    """How the two traces' ``Action`` lists differ beyond perception jitter:
    ``(index, reference action or None, candidate action or None, reason)``."""
    differences = []
    for index in range(max(len(reference.actions), len(candidate.actions))):
        ref = reference.actions[index].action if index < len(reference.actions) else None
        cand = candidate.actions[index].action if index < len(candidate.actions) else None
        if ref is None or cand is None:
            differences.append((index, ref, cand, "issued on one side only"))
        elif (ref.kind, ref.state, ref.object_id, _goal(ref)) != (cand.kind, cand.state, cand.object_id, _goal(cand)):
            differences.append((index, ref, cand, "kind, state, object, or goal differs"))
        elif ref.kind == "move" and math.dist(_move_target(ref), _move_target(cand)) > ACTION_TARGET_TOLERANCE_CM:
            differences.append((index, ref, cand, f"move target more than {ACTION_TARGET_TOLERANCE_CM} cm apart"))
    return differences


def _max_move_target_delta(reference, candidate):
    """Largest distance (cm) between the move targets of matching actions."""
    deltas = [math.dist(_move_target(ref.action), _move_target(cand.action))
              for ref, cand in zip(reference.actions, candidate.actions)
              if ref.action.kind == cand.action.kind == "move"]
    return max(deltas, default=0.0)


def _ee_deltas(report):
    """Largest end-effector position (cm) and orientation (deg) error over every compared state."""
    states = _compared_states(report)
    return (max(state.ee_position_cm for state in states), max(state.ee_orientation_deg for state in states))


def _assert_build_stable(test, name, fixture, trace, report):
    """Gate on what is stable across pybullet builds and print one summary line.

    Two recordings on one machine agree bit for bit, but pybullet is not
    bit-reproducible across builds: on the CI runner (pip-built with the
    runner's compiler) the arm, the target cube, and every oracle verdict
    agree with these fixtures, the move targets perception issues differ in
    the fifth decimal, and a bystander cube that the carried or released
    target touches can come to rest in a different pose (14.2 cm away in
    ``tall_and_short-2``; knocked off the table, 62.5 cm below it, in
    ``dense_cluster-0``).  The fixture test therefore gates only on what the
    builds agree on: (a) the recorded action list -- same kinds, states,
    objects, and goals, with move targets within
    ``ACTION_TARGET_TOLERANCE_CM``; (b) the accepted flag and held object of
    every action; (c) the final oracle booleans, outcome and placement; and
    (d) the end-effector trajectory within ``DEFAULT_TOLERANCES``.  Object
    position and orientation deltas are printed per fixture, not gated here.
    ``compare_traces`` itself stays strict for every gated snapshot (the
    initial state is reported, not gated) -- it is what ``python -m
    roboarm.parity compare`` applies, and the right comparison whenever both
    traces come from one build.
    """
    objects = _max_deltas(report)
    ee_position, ee_orientation = _ee_deltas(report)
    frames = ("n/a" if report.frame_hashes_identical is None
              else "identical" if report.frame_hashes_identical else "DIFFERENT")
    print(f"{name}: gated max EE {ee_position:.4f} cm / {ee_orientation:.4f} deg, move targets "
          f"{_max_move_target_delta(fixture, trace):.4f} cm; reported, not gated: max object XY "
          f"{objects['max_object_xy_cm']:.4f} cm, Z {objects['max_object_z_cm']:.4f} cm, "
          f"angle {objects['max_object_angle_deg']:.4f} deg; frame hashes {frames}")
    problems = []
    for index, ref, cand, reason in _action_list_differences(fixture, trace):
        problems.append(f"{name}: action {index}: {reason} (reference {parity._action_text(ref)}, "
                        f"candidate {parity._action_text(cand)})")
    for index, (ref, cand) in enumerate(zip(fixture.actions, trace.actions)):
        if ref.accepted != cand.accepted:
            problems.append(f"{name}: action {index}: accepted flag differs (reference {ref.accepted}, "
                            f"candidate {cand.accepted})")
        if ref.held_object_id != cand.held_object_id:
            problems.append(f"{name}: action {index}: held object differs (reference {ref.held_object_id!r}, "
                            f"candidate {cand.held_object_id!r})")
    for field in _OUTCOME_FIELDS:
        if getattr(fixture.outcome, field) != getattr(trace.outcome, field):
            problems.append(f"{name}: outcome.{field} differs (reference {getattr(fixture.outcome, field)}, "
                            f"candidate {getattr(trace.outcome, field)})")
    if fixture.outcome.action_count != trace.outcome.action_count:
        problems.append(f"{name}: outcome.action_count differs (reference {fixture.outcome.action_count}, "
                        f"candidate {trace.outcome.action_count})")
    if (fixture.placement is None) != (trace.placement is None):
        problems.append(f"{name}: placement presence differs (reference "
                        f"{'scored' if fixture.placement is not None else 'none'}, candidate "
                        f"{'scored' if trace.placement is not None else 'none'})")
    elif fixture.placement is not None:
        for field in ("success", "released", "on_table", "stationary"):
            if getattr(fixture.placement, field) != getattr(trace.placement, field):
                problems.append(f"{name}: placement.{field} differs (reference "
                                f"{getattr(fixture.placement, field)}, candidate {getattr(trace.placement, field)})")
    tol = report.tolerances
    for state in _compared_states(report):
        if state.ee_position_cm > tol.ee_position_cm:
            problems.append(f"{name}: {state.label}: end-effector position error {state.ee_position_cm:.3f} cm "
                            f"exceeds {tol.ee_position_cm} cm")
        if state.ee_orientation_deg > tol.ee_orientation_deg:
            problems.append(f"{name}: {state.label}: end-effector orientation error {state.ee_orientation_deg:.2f} "
                            f"deg exceeds {tol.ee_orientation_deg} deg")
    test.assertEqual(problems, [], "\n" + "\n".join(problems))


# ---------------------------------------------------------------------------
# Recording proxy
# ---------------------------------------------------------------------------
class RecordingSimTests(unittest.TestCase):
    def setUp(self):
        self.sim = FakeSim(make_scenario("two_object_sort"))
        self.proxy = parity.RecordingSim(self.sim)

    def test_reads_are_forwarded_and_held_keeps_its_identity(self):
        self.assertIs(self.proxy.client, self.sim.client)
        self.assertIs(self.proxy.p, self.sim.p)
        self.assertIs(self.proxy.objects, self.sim.objects)
        self.assertIs(self.proxy._grasp_constraint, None)
        self.assertEqual(self.proxy.table_z, TABLE_Z_M)
        target = self.sim.objects[0]
        self.sim.held = target
        self.assertIs(self.proxy.held, target)
        self.assertTrue(self.proxy.held is target)
        self.sim._grasp_constraint = 7
        self.assertEqual(self.proxy._grasp_constraint, 7)
        # verify_placement reads the step hook through getattr(sim, "_step"): it must be the wrapped sim's.
        self.assertIs(self.proxy._step.__self__, self.sim)

    def test_writes_are_forwarded_to_the_wrapped_sim(self):
        self.proxy.held = "marker"
        self.proxy._grasp_constraint = 5
        self.assertEqual((self.sim.held, self.sim._grasp_constraint), ("marker", 5))
        self.assertNotIn("held", vars(self.proxy))

    def test_simulator_without_read_state_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "read_state"):
            parity.RecordingSim(SimpleNamespace())

    def test_execute_snapshots_before_and_after_each_action(self):
        self.assertEqual(self.proxy.initial.step_count, 0)
        self.assertEqual(self.proxy.actions, ())
        result = self.proxy.execute(Action("move", 28.0, 18.0, 14.6))
        self.assertTrue(result.accepted)
        record, = self.proxy.actions
        self.assertEqual((record.index, record.action, record.accepted, record.detail),
                         (0, Action("move", 28.0, 18.0, 14.6), True, "accepted"))
        self.assertEqual((record.before.step_count, record.after.step_count, record.steps), (0, 180, 180))
        self.assertAlmostEqual(record.sim_time_s, 0.75)
        self.assertEqual(record.held_object_id, None)
        self.assertGreaterEqual(record.wall_time_s, 0.0)
        self.proxy.execute(Action("gripper", state="closed"))
        second = self.proxy.actions[1]
        self.assertEqual((second.held_object_id, second.steps, second.before), ("blue-cube", 120, record.after))
        self.assertAlmostEqual(second.sim_time_s, 0.5)
        self.assertTrue(next(o for o in second.after.objects if o.object_id == "blue-cube").held)

    def test_capture_hashes_frames_without_changing_them(self):
        frame = self.sim.frame
        copies = [getattr(frame, name).copy() for name in ("rgb", "depth_m", "segmentation_ids")]
        self.assertIs(self.proxy.capture(), frame)
        capture, = self.proxy.captures
        self.assertEqual(capture.primary.shape, (4, 4, 3))
        self.assertEqual(capture.primary.rgb, parity.array_sha256(copies[0]))
        self.assertEqual(capture.primary.depth_m, parity.array_sha256(copies[1]))
        self.assertEqual(capture.primary.segmentation_ids, parity.array_sha256(copies[2]))
        self.assertEqual(len(capture.auxiliary), 1)
        self.assertNotEqual(capture.auxiliary[0].rgb, capture.primary.rgb)
        for name, before in zip(("rgb", "depth_m", "segmentation_ids"), copies):
            np.testing.assert_array_equal(getattr(frame, name), before)
        self.assertEqual((frame.rgb.dtype, frame.depth_m.dtype), (np.uint8, np.float32))
        # A one-pixel change changes the hash; a non-contiguous view hashes like its copy.
        self.assertNotEqual(parity.array_sha256(copies[0] + 1), capture.primary.rgb)
        view = copies[0][:, :2, :]
        self.assertEqual(parity.array_sha256(view), parity.array_sha256(np.ascontiguousarray(view)))

    def test_record_trace_runs_the_real_evaluator_through_the_proxy(self):
        record = []
        original = evaluation.evaluate_placement
        trace = record_fake(record=record)
        (scene, gui, sim), = record
        self.assertEqual((scene, gui), (make_scenario("two_object_sort", 0), False))
        self.assertEqual([record_.action.kind for record_ in trace.actions],
                         ["move", "move", "gripper", "move", "move", "gripper"])
        self.assertTrue(all(record_.accepted for record_ in trace.actions))
        self.assertEqual(trace.outcome.success, True)
        self.assertEqual((trace.outcome.grasped, trace.outcome.released, trace.outcome.placed, trace.outcome.terminated),
                         (True, True, True, True))
        # The oracle's reads went to the injected sim (its ``p`` and ``client``), including the settle.
        sim.p.getBasePositionAndOrientation.assert_called_with(10, physicsClientId="fake-client")
        sim.p.getAABB.assert_called_with(10, -1, physicsClientId="fake-client")
        self.assertEqual(sim.p.stepSimulation.call_count, 1080)
        self.assertEqual(trace.settled.step_count - trace.actions[-1].after.step_count, 120)
        self.assertEqual(trace.placement.success, True)
        self.assertAlmostEqual(trace.placement.distance_cm, 0.0)
        self.assertEqual(trace.settled.step_count, 1080)
        self.assertEqual(len(trace.captures), 1)
        self.assertTrue(sim.closed)
        self.assertIs(evaluation.evaluate_placement, original)

    def test_rejected_episode_is_recorded_honestly(self):
        trace = record_fake(reject_at=1)
        self.assertEqual(len(trace.actions), 2)
        self.assertEqual((trace.actions[1].accepted, trace.actions[1].detail),
                         (False, "move rejected: fake rejection at 1"))
        self.assertEqual(trace.actions[1].before, trace.actions[1].after)
        self.assertEqual((trace.outcome.success, trace.outcome.terminated, trace.outcome.action_count), (False, True, 2))
        self.assertEqual(trace.outcome.detail, "move rejected: fake rejection at 1")
        self.assertIsNone(trace.placement)
        self.assertIsNone(trace.settled)

    def test_placement_hook_is_restored_when_the_episode_raises(self):
        original = evaluation.evaluate_placement

        def failing(scene, *, gui=False):
            raise RuntimeError("boom")

        with patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(_ESTIMATE,))):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                parity.record_trace("two_object_sort", seed=0, sim_factory=failing)
        self.assertIs(evaluation.evaluate_placement, original)

    def test_environment_block_records_the_simulator_dimension(self):
        trace = record_fake()
        self.assertEqual(trace.environment, {
            "sim_backend": "pybullet", "simulator_version": package_version("pybullet"), "physics_engine": "bullet",
            "remote_api_version": _CLIENT_VERSION, "numpy": np.__version__, "pybullet": package_version("pybullet")})
        # A backend outside settings.SIM_BACKENDS (a test double) is recorded by name without versions.
        unknown = record_fake(backend="stub")
        self.assertEqual({key: unknown.environment[key] for key in
                          ("sim_backend", "simulator_version", "physics_engine", "remote_api_version")},
                         {"sim_backend": "stub", "simulator_version": None, "physics_engine": "bullet",
                          "remote_api_version": None})


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
class CompareTracesTests(unittest.TestCase):
    def setUp(self):
        self.reference = record_fake()

    def test_identical_traces_are_within_tolerance(self):
        report = parity.compare_traces(self.reference, record_fake())
        self.assertTrue(report.within_tolerance)
        self.assertEqual(report.violations, ())
        self.assertEqual([action.index for action in report.actions], list(range(6)))
        self.assertEqual(_max_deltas(report), {field: 0.0 for field in _max_deltas(report)})
        self.assertIsNotNone(report.settled)
        self.assertTrue(all(report.final.agrees(name) for name in _OUTCOME_FIELDS))
        self.assertTrue(report.frame_hashes_identical)
        self.assertEqual((report.frames_compared, report.captures), (1, (1, 1)))
        self.assertEqual((report.reference, report.candidate), ("pybullet/bullet " + package_version("pybullet"),) * 2)

    def test_objects_are_matched_by_object_id_not_body_id(self):
        candidate = self.reference
        for index in range(6):
            record = candidate.actions[index]
            after = replace(record.after, objects=tuple(replace(obj, body_id=obj.body_id + 500)
                                                      for obj in record.after.objects))
            candidate = replace(candidate, actions=candidate.actions[:index] + (replace(record, after=after),)
                                + candidate.actions[index + 1:])
        self.assertNotEqual(candidate.actions[0].after.objects[0].body_id,
                            self.reference.actions[0].after.objects[0].body_id)
        self.assertTrue(parity.compare_traces(self.reference, candidate).within_tolerance)

    def test_xy_error_beyond_tolerance_is_listed_with_exact_numbers(self):
        report = parity.compare_traces(self.reference, _after_perturbed(self.reference, 1, "blue-cube", dx_cm=1.6))
        self.assertFalse(report.within_tolerance)
        self.assertEqual(_kinds(report), ["object_xy"])
        violation, = report.violations
        self.assertEqual((violation.state, violation.action_index, violation.object_id), ("action 1", 1, "blue-cube"))
        self.assertAlmostEqual(violation.error, 1.6)
        self.assertAlmostEqual(violation.reference[0], 28.0)  # workspace cm
        self.assertAlmostEqual(violation.reference[1], 18.0)
        self.assertEqual(violation.tolerance, DEFAULT_TOLERANCES.object_xy_cm)
        self.assertAlmostEqual(violation.candidate[0] - violation.reference[0], 1.6)
        self.assertIn("action 1 blue-cube: XY error 1.600 cm exceeds 1.5 cm", violation.message)
        self.assertAlmostEqual(report.actions[1].after.max_object_xy_cm, 1.6)

    def test_z_error_beyond_tolerance_is_listed(self):
        report = parity.compare_traces(self.reference, _after_perturbed(self.reference, 2, "red-cube", dz_cm=-1.2))
        self.assertEqual(_kinds(report), ["object_z"])
        violation, = report.violations
        self.assertEqual((violation.state, violation.action_index, violation.object_id), ("action 2", 2, "red-cube"))
        self.assertAlmostEqual(violation.error, 1.2)
        self.assertAlmostEqual(violation.reference, 3.5)  # a 7 cm cube rests 3.5 cm above the table
        self.assertAlmostEqual(violation.candidate, 3.5 - 1.2)
        self.assertEqual(violation.tolerance, DEFAULT_TOLERANCES.object_z_cm)
        self.assertIn("Z error 1.200 cm exceeds 1.0 cm (reference 3.500 cm, candidate 2.300 cm above the table)",
                      violation.message)

    def test_orientation_error_beyond_tolerance_is_listed(self):
        report = parity.compare_traces(self.reference, _after_perturbed(self.reference, 4, "blue-cube", yaw_deg=15.0))
        self.assertEqual(_kinds(report), ["object_angle"])
        violation, = report.violations
        self.assertAlmostEqual(violation.error, 15.0)
        self.assertEqual(violation.tolerance, DEFAULT_TOLERANCES.object_angle_deg)
        self.assertIn("orientation error 15.00 deg exceeds 12.0 deg", violation.message)

    def test_end_effector_errors_beyond_tolerance_are_listed(self):
        record = self.reference.actions[3]
        x, y, z = record.after.ee_position_m
        shifted = replace(record.after, ee_position_m=(x + 0.021, y, z),
                          ee_quaternion_xyzw=(math.cos(math.radians(7)), 0.0, 0.0, math.sin(math.radians(7))))
        candidate = replace(self.reference, actions=self.reference.actions[:3] + (replace(record, after=shifted),)
                            + self.reference.actions[4:])
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual(_kinds(report), ["ee_position", "ee_orientation"])
        self.assertAlmostEqual(report.violations[0].error, 2.1)
        self.assertAlmostEqual(report.violations[1].error, 14.0)
        self.assertIn("end-effector position error 2.100 cm exceeds 2.0 cm", report.violations[0].message)
        self.assertIn("end-effector orientation error 14.00 deg exceeds 12.0 deg", report.violations[1].message)

    def test_perturbations_inside_the_tolerances_are_not_violations(self):
        candidate = _after_perturbed(self.reference, 1, "blue-cube", dx_cm=1.4, dz_cm=0.9, yaw_deg=11.0)
        candidate = replace(candidate, settled=_with_object(candidate.settled, "blue-cube", dx_cm=-1.5, dz_cm=0.9))
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual(report.violations, ())
        self.assertTrue(report.within_tolerance)
        self.assertAlmostEqual(report.actions[1].after.max_object_xy_cm, 1.4)
        self.assertAlmostEqual(report.settled.max_object_z_cm, 0.9)

    def test_custom_tolerances_decide(self):
        candidate = _after_perturbed(self.reference, 1, "blue-cube", dx_cm=1.6)
        relaxed = parity.compare_traces(self.reference, candidate, tolerances=parity.Tolerances(object_xy_cm=2.0))
        self.assertTrue(relaxed.within_tolerance)
        self.assertEqual(relaxed.tolerances, parity.Tolerances(object_xy_cm=2.0))
        tightened = parity.compare_traces(self.reference, _after_perturbed(self.reference, 1, "blue-cube", dx_cm=1.4),
                                          tolerances=parity.Tolerances(object_xy_cm=1.0))
        self.assertEqual(_kinds(tightened), ["object_xy"])
        self.assertEqual(DEFAULT_TOLERANCES, parity.Tolerances(1.5, 1.0, 12.0, 2.0, 12.0))

    def test_earlier_rejection_is_a_stage_divergence_not_a_crash(self):
        candidate = record_fake(reject_at=3)
        self.assertEqual(len(candidate.actions), 4)
        report = parity.compare_traces(self.reference, candidate)
        kinds = _kinds(report)
        self.assertFalse(report.within_tolerance)
        self.assertEqual(kinds.count("stage_accepted"), 1)
        self.assertEqual(kinds.count("action_missing"), 2)
        for kind in ("final_success", "final_released", "final_placed"):
            self.assertIn(kind, kinds)
        self.assertNotIn("final_grasped", kinds)
        self.assertEqual([action.index for action in report.actions if action.after is None], [4, 5])
        self.assertIsNone(report.settled)
        accepted = next(v for v in report.violations if v.kind == "stage_accepted")
        self.assertEqual((accepted.state, accepted.action_index, accepted.reference, accepted.candidate),
                         ("action 3", 3, True, False))
        missing = next(v for v in report.violations if v.kind == "action_missing")
        self.assertEqual(missing.message, "action 4: issued in reference only (reference 6 actions, candidate 4 actions)")
        self.assertEqual((missing.state, missing.reference, missing.candidate), ("action 4", 6, 4))
        # The candidate issuing more actions is reported the same way.
        longer = parity.compare_traces(candidate, self.reference)
        self.assertIn("action 4: issued in candidate only (reference 4 actions, candidate 6 actions)",
                      [v.message for v in longer.violations])

    def test_held_object_disagreement_is_a_stage_divergence(self):
        record = self.reference.actions[3]
        candidate = replace(self.reference, actions=self.reference.actions[:3] + (replace(record, held_object_id=None),)
                            + self.reference.actions[4:])
        report = parity.compare_traces(self.reference, candidate)
        violation, = [v for v in report.violations if v.kind == "stage_held"]
        self.assertEqual((violation.state, violation.action_index, violation.reference, violation.candidate),
                         ("action 3", 3, "blue-cube", None))
        self.assertIn("action 3: held object reference='blue-cube', candidate=None", violation.message)
        self.assertFalse(report.within_tolerance)

    def test_object_set_differences_are_reported(self):
        record = self.reference.actions[0]
        fewer = replace(record.after, objects=tuple(o for o in record.after.objects if o.object_id != "red-cube"))
        candidate = replace(self.reference, actions=(replace(record, after=fewer),) + self.reference.actions[1:])
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual(_kinds(report), ["object_missing"])
        self.assertIn("action 0: object 'red-cube' missing in candidate", report.violations[0].message)
        intruder = replace(record.after.objects[0], object_id="green-cube", body_id=99)
        extra = replace(record.after, objects=record.after.objects + (intruder,))
        candidate = replace(self.reference, actions=(replace(record, after=extra),) + self.reference.actions[1:])
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual(_kinds(report), ["object_unexpected"])
        self.assertIn("action 0: object 'green-cube' present only in candidate", report.violations[0].message)

    def test_orientation_metric_normalises_and_ignores_sign(self):
        # Bullet reports float32-normalised quaternions: an identical pose must compare as 0 deg.
        skew = (1.0 + 3e-8, 0.0073, -5e-6, 7e-7)
        self.assertEqual(parity._quaternion_angle_deg(skew, skew), 0.0)
        self.assertAlmostEqual(parity._quaternion_angle_deg(skew, tuple(-v for v in skew)), 0.0)
        yaw = (0.0, 0.0, math.sin(math.radians(10)), math.cos(math.radians(10)))
        self.assertAlmostEqual(parity._quaternion_angle_deg((0.0, 0.0, 0.0, 1.0), yaw), 20.0)
        self.assertAlmostEqual(parity._quaternion_angle_deg((0.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0)), 180.0)
        self.assertAlmostEqual(parity._quaternion_angle_deg((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 0.0)), 180.0)

    def test_settled_state_is_gated_and_the_initial_state_is_reported_not_gated(self):
        candidate = replace(self.reference, settled=_with_object(self.reference.settled, "blue-cube", dx_cm=3.0))
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual([(v.kind, v.state, v.action_index) for v in report.violations], [("object_xy", "settled", None)])
        self.assertIn("settled blue-cube: XY error 3.000 cm exceeds 1.5 cm (reference (54.00, 8.00) cm, "
                      "candidate (57.00, 8.00) cm)", report.violations[0].message)
        # The same shift before action 0 is a legitimate backend difference: reported with its
        # exact numbers, never a violation.
        candidate = replace(self.reference, initial=_with_object(self.reference.initial, "blue-cube", dx_cm=3.0))
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual(report.violations, ())
        self.assertTrue(report.within_tolerance)
        self.assertEqual([(v.kind, v.state) for v in report.initial_divergences], [("object_xy", "initial")])
        self.assertIn("initial blue-cube: XY error 3.000 cm", report.initial_divergences[0].message)

    def test_initial_state_is_reported_not_gated(self):
        # Backends legitimately start differently (home joint configuration, how the scene
        # settles): an initial end-effector 9 cm and 35 deg away is data for the report and
        # never a violation, whatever the tolerances.
        candidate = _with_initial_ee(self.reference, dx_cm=9.0, tilt_deg=35.0)
        candidate = replace(candidate, initial=_with_object(candidate.initial, "red-cube", dx_cm=3.0, yaw_deg=20.0))
        report = parity.compare_traces(self.reference, candidate)
        self.assertTrue(report.within_tolerance)
        self.assertEqual(report.violations, ())
        # The exact deltas stay in the report's ``initial`` block ...
        self.assertAlmostEqual(report.initial.ee_position_cm, 9.0)
        self.assertAlmostEqual(report.initial.ee_orientation_deg, 35.0)
        self.assertEqual([(e.object_id, round(e.xy_cm, 6), round(e.angle_deg, 6)) for e in report.initial.objects],
                         [("blue-cube", 0.0, 0.0), ("red-cube", 3.0, 20.0)])
        # ... and what the tolerances would have flagged is kept next to them, informational.
        self.assertEqual([(v.kind, v.state, v.action_index, v.object_id) for v in report.initial_divergences],
                         [("object_xy", "initial", None, "red-cube"), ("object_angle", "initial", None, "red-cube"),
                          ("ee_position", "initial", None, None), ("ee_orientation", "initial", None, None)])
        self.assertEqual([v.tolerance for v in report.initial_divergences], [1.5, 12.0, 2.0, 12.0])
        self.assertEqual([round(v.error, 6) for v in report.initial_divergences], [3.0, 20.0, 9.0, 35.0])
        self.assertAlmostEqual(report.initial_divergences[2].reference[0], report.initial_divergences[2].candidate[0] - 9.0)
        text = parity.format_report(report)
        self.assertIn("initial state differs between backends (not gated): red-cube: XY error 3.000 cm exceeds 1.5 cm "
                      "(reference (46.00, 43.00) cm, candidate (49.00, 43.00) cm); red-cube: orientation error 20.00 "
                      "deg exceeds 12.0 deg; end-effector position error 9.000 cm exceeds 2.0 cm; end-effector "
                      "orientation error 35.00 deg exceeds 12.0 deg", text)
        self.assertIn("| initial | 3.000 | 0.000 | 20.00 | 9.000 | 35.00 | - | - |", text)
        self.assertIn("violations: none\nwithin_tolerance: True", text)
        # The line sits with the other informational lines, before the table.
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("parity: scenario="))
        self.assertEqual([line for line in lines if line.startswith("initial state differs")], [
            "initial state differs between backends (not gated): red-cube: XY error 3.000 cm exceeds 1.5 cm "
            "(reference (46.00, 43.00) cm, candidate (49.00, 43.00) cm); red-cube: orientation error 20.00 deg "
            "exceeds 12.0 deg; end-effector position error 9.000 cm exceeds 2.0 cm; end-effector orientation "
            "error 35.00 deg exceeds 12.0 deg"])
        position = next(i for i, line in enumerate(lines) if line.startswith("initial state differs"))
        self.assertLess(position, next(i for i, line in enumerate(lines) if line.startswith("| step |")))
        # The very same perturbation after an action is gated exactly as before.
        record = candidate.actions[3]
        x, y, z = record.after.ee_position_m
        tilted = replace(record.after, ee_position_m=(x + 0.09, y, z),
                         ee_quaternion_xyzw=(math.cos(math.radians(17.5)), 0.0, 0.0, math.sin(math.radians(17.5))))
        perturbed = replace(self.reference, actions=self.reference.actions[:3] + (replace(record, after=tilted),)
                            + self.reference.actions[4:])
        report = parity.compare_traces(self.reference, perturbed)
        self.assertEqual([(v.kind, v.state) for v in report.violations],
                         [("ee_position", "action 3"), ("ee_orientation", "action 3")])
        self.assertFalse(report.within_tolerance)
        # An initial state within the tolerances is reported in the ``initial`` block only: no line, nothing to flag.
        report = parity.compare_traces(self.reference, _with_initial_ee(self.reference, dx_cm=1.0, tilt_deg=10.0))
        self.assertEqual(report.initial_divergences, ())
        self.assertAlmostEqual(report.initial.ee_position_cm, 1.0)
        self.assertNotIn("initial state differs", parity.format_report(report))

    def test_initial_object_set_differences_are_reported_not_gated(self):
        # The whole initial snapshot is informational, the object set included; the first gated
        # snapshot (after action 0) lists an object that is still missing.
        fewer = tuple(o for o in self.reference.initial.objects if o.object_id != "red-cube")
        intruder = replace(self.reference.initial.objects[0], object_id="green-cube", body_id=99)
        for label, objects, kinds, line in (
            ("missing", fewer, ["object_missing"], "object 'red-cube' missing in candidate"),
            ("unexpected", self.reference.initial.objects + (intruder,), ["object_unexpected"],
             "object 'green-cube' present only in candidate"),
        ):
            with self.subTest(difference=label):
                report = parity.compare_traces(self.reference, replace(self.reference, initial=replace(
                    self.reference.initial, objects=objects)))
                self.assertEqual(report.violations, ())
                self.assertEqual([v.kind for v in report.initial_divergences], kinds)
                self.assertIn("initial state differs between backends (not gated): " + line, parity.format_report(report))
        after = replace(self.reference.actions[0], after=replace(self.reference.actions[0].after, objects=fewer))
        candidate = replace(self.reference, actions=(after,) + self.reference.actions[1:])
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual([(v.kind, v.state) for v in report.violations], [("object_missing", "action 0")])

    def test_final_outcome_booleans_are_gated_but_distances_and_timings_are_reported(self):
        replayed = replay_fake(self.reference, drop_xy=(40.0, 30.0))
        self.assertFalse(replayed.outcome.placed)
        report = parity.compare_traces(self.reference, replayed)
        self.assertEqual(sorted(k for k in _kinds(report) if k.startswith("final_")), ["final_placed", "final_success"])
        self.assertAlmostEqual(report.final.candidate_distance_cm, math.hypot(54 - 40, 8 - 30))
        self.assertAlmostEqual(report.final.reference_distance_cm, 0.0)
        for name in ("reference_mean_sim_time_s", "candidate_mean_sim_time_s"):
            self.assertAlmostEqual(getattr(report.final, name), 960 / 6 / 240)
        self.assertGreaterEqual(report.final.reference_mean_wall_time_s, 0.0)

    def test_traces_of_different_episodes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "different episodes: seed differs \\(reference 0, candidate 1\\)"):
            parity.compare_traces(self.reference, record_fake(seed=1))
        with self.assertRaisesRegex(ValueError, "scenario differs \\(reference 'two_object_sort', "
                                                "candidate 'dense_cluster'\\)"):
            parity.compare_traces(self.reference, record_fake(scenario="dense_cluster"))
        # The variation is part of the episode's identity: a trace recorded at
        # another variation is another scene, never a candidate for comparison.
        varied = replace(self.reference, variation_cm=2.0)
        with self.assertRaisesRegex(ValueError, "different episodes: variation_cm differs \\(reference 0.0, "
                                                "candidate 2.0\\)"):
            parity.compare_traces(self.reference, varied)
        with self.assertRaisesRegex(ValueError, "variation_cm differs \\(reference 2.0, candidate 0.0\\)"):
            parity.compare_traces(varied, self.reference)

    def test_differing_action_lists_are_reported_as_a_warning_not_a_violation(self):
        # Each backend's own perception issued its actions: the same episode may
        # steer the arm to slightly different points.  That is visible in the
        # report (first differing index and both actions) and never gated.
        shifted = replace(self.reference.actions[0], action=Action("move", 28.5, 18.0, 15.6))
        candidate = replace(self.reference, actions=(shifted,) + self.reference.actions[1:])
        report = parity.compare_traces(self.reference, candidate)
        self.assertTrue(report.within_tolerance)
        self.assertEqual(report.violations, ())
        difference = report.first_action_difference
        self.assertEqual(difference, parity.ActionDifference(0, Action("move", 28.0, 18.0, 15.6),
                                                             Action("move", 28.5, 18.0, 15.6)))
        text = parity.format_report(report)
        self.assertIn("warning: the traces issued different actions (informational, not gated); first difference at "
                      "action 0: reference {\"kind\": \"move\", \"x_cm\": 28.0, \"y_cm\": 18.0, \"z_cm\": 15.6}, "
                      "candidate {\"kind\": \"move\", \"x_cm\": 28.5, \"y_cm\": 18.0, \"z_cm\": 15.6}", text)
        self.assertTrue(text.endswith("within_tolerance: True"))
        # The first difference is the one reported; the rest of the list is not re-listed.
        later = replace(self.reference.actions[3], action=Action("move", 54.0, 9.0, 15))
        candidate = replace(candidate, actions=candidate.actions[:3] + (later,) + candidate.actions[4:])
        self.assertEqual(parity.compare_traces(self.reference, candidate).first_action_difference, difference)
        # Identical action lists carry no warning at all.
        for clean in (parity.compare_traces(self.reference, record_fake()),
                      parity.compare_traces(self.reference, replay_fake(self.reference))):
            self.assertIsNone(clean.first_action_difference)
            self.assertNotIn("warning:", parity.format_report(clean))

    def test_action_list_length_difference_names_the_side_that_stopped_early(self):
        candidate = record_fake(reject_at=3)
        report = parity.compare_traces(self.reference, candidate)
        # Actions 0-3 are identical (the rejection is an accepted-flag divergence, not an action one);
        # the reference alone issued action 4.
        self.assertEqual(report.first_action_difference,
                         parity.ActionDifference(4, self.reference.actions[4].action, None))
        self.assertIn(f"first difference at action 4: reference "
                      f"{json.dumps(parity._action_to_dict(self.reference.actions[4].action))}, "
                      f"candidate none (not issued)", parity.format_report(report))
        self.assertFalse(report.within_tolerance)  # the exit code is still driven by the violations
        reversed_report = parity.compare_traces(candidate, self.reference)
        self.assertEqual(reversed_report.first_action_difference,
                         parity.ActionDifference(4, None, self.reference.actions[4].action))
        self.assertIn("first difference at action 4: reference none (not issued), candidate ",
                      parity.format_report(reversed_report))

    def test_stage_divergence_opens_the_report_with_the_first_differing_action_and_both_details(self):
        # A replay that stops early (here: the candidate rejects action 3) makes every later row a
        # consequence of that action, so the report opens with its index and what each backend said.
        candidate = record_fake(reject_at=3)
        report = parity.compare_traces(self.reference, candidate)
        divergence = parity.StageDivergence(
            index=3, kind="move", reference_accepted=True, candidate_accepted=False,
            reference_held="blue-cube", candidate_held="blue-cube", reference_detail="accepted",
            candidate_detail="move rejected: fake rejection at 3", reference_action_count=6, candidate_action_count=4)
        self.assertEqual(report.first_stage_divergence, divergence)
        # The stage facts stay gated exactly as before: they are violations and drive the exit code.
        self.assertEqual([v.kind for v in report.violations if v.action_index == 3], ["stage_accepted"])
        self.assertFalse(report.within_tolerance)
        lines = parity.format_report(report).splitlines()
        self.assertEqual(lines[:2], [
            "stage divergence: first differing action index 3 (move): accepted reference=True, candidate=False "
            "(reference 6 actions, candidate 4 actions)",
            'stage divergence: action 3 detail reference="accepted" candidate="move rejected: fake rejection at 3"'])
        self.assertTrue(lines[2].startswith("parity: scenario=two_object_sort seed=0 "))
        self.assertEqual(sum(line.startswith("stage divergence:") for line in lines), 2)
        # A rejection at the very first action, and the reference being the side that stopped early.
        report = parity.compare_traces(self.reference, record_fake(reject_at=0))
        self.assertEqual((report.first_stage_divergence.index, report.first_stage_divergence.reference_action_count,
                          report.first_stage_divergence.candidate_action_count), (0, 6, 1))
        self.assertEqual(parity.format_report(report).splitlines()[0],
                         "stage divergence: first differing action index 0 (move): accepted reference=True, "
                         "candidate=False (reference 6 actions, candidate 1 actions)")
        reversed_report = parity.compare_traces(candidate, self.reference)
        self.assertEqual(reversed_report.first_stage_divergence, replace(
            divergence, reference_accepted=False, candidate_accepted=True,
            reference_detail="move rejected: fake rejection at 3", candidate_detail="accepted",
            reference_action_count=4, candidate_action_count=6))
        self.assertEqual(parity.format_report(reversed_report).splitlines()[:2], [
            "stage divergence: first differing action index 3 (move): accepted reference=False, candidate=True "
            "(reference 4 actions, candidate 6 actions)",
            'stage divergence: action 3 detail reference="move rejected: fake rejection at 3" candidate="accepted"'])
        # A trace that simply ends earlier (no rejected action recorded) diverges where it ends.
        truncated = replace(self.reference, actions=self.reference.actions[:2])
        report = parity.compare_traces(self.reference, truncated)
        self.assertEqual(report.first_stage_divergence, parity.StageDivergence(
            2, "gripper", True, None, "blue-cube", None, "accepted", None, 6, 2))
        self.assertEqual(parity.format_report(report).splitlines()[:2], [
            "stage divergence: first differing action index 2 (gripper): issued in reference only "
            "(reference 6 actions, candidate 2 actions)",
            'stage divergence: action 2 detail reference="accepted" candidate=none (not issued)'])
        self.assertEqual(parity.format_report(parity.compare_traces(truncated, self.reference)).splitlines()[:2], [
            "stage divergence: first differing action index 2 (gripper): issued in candidate only "
            "(reference 2 actions, candidate 6 actions)",
            'stage divergence: action 2 detail reference=none (not issued) candidate="accepted"'])
        # A held-object disagreement with both sides accepting is a stage divergence too.
        record = self.reference.actions[3]
        dropped = replace(self.reference, actions=self.reference.actions[:3] + (replace(record, held_object_id=None),)
                          + self.reference.actions[4:])
        report = parity.compare_traces(self.reference, dropped)
        self.assertEqual(report.first_stage_divergence, replace(divergence, candidate_accepted=True,
                                                               candidate_held=None, candidate_detail="accepted",
                                                               candidate_action_count=6))
        self.assertEqual(parity.format_report(report).splitlines()[:2], [
            "stage divergence: first differing action index 3 (move): held reference='blue-cube', candidate=None "
            "(reference 6 actions, candidate 6 actions)",
            'stage divergence: action 3 detail reference="accepted" candidate="accepted"'])
        # Without a stage divergence there is no such block: identical traces, metric-only violations,
        # and a differing final verdict all keep opening with the header.
        flipped = replace(self.reference, outcome=replace(self.reference.outcome, success=False))
        for clean in (parity.compare_traces(self.reference, record_fake()),
                      parity.compare_traces(self.reference, _after_perturbed(self.reference, 1, "blue-cube", dx_cm=1.6)),
                      parity.compare_traces(self.reference, _with_initial_ee(self.reference, dx_cm=9.0)),
                      parity.compare_traces(self.reference, flipped)):
            self.assertIsNone(clean.first_stage_divergence)
            self.assertTrue(parity.format_report(clean).splitlines()[0].startswith("parity: scenario="))

    def test_format_report_prints_tables_and_violations(self):
        clean = parity.format_report(parity.compare_traces(self.reference, record_fake()))
        self.assertIn("| initial | 0.000 | 0.000 | 0.00 | 0.000 | 0.00 | - | - |", clean)
        self.assertIn("| action 2 (gripper) | 0.000 | 0.000 | 0.00 | 0.000 | 0.00 | yes/yes | "
                      "blue-cube/blue-cube |", clean)
        self.assertIn("| settled | 0.000 |", clean)
        self.assertIn("| success | True | True | yes |", clean)
        self.assertIn("| distance to goal (cm) | 0.000 | 0.000 | - |", clean)
        self.assertIn("| mean sim time per action (s) | 0.6667 | 0.6667 | - |", clean)
        self.assertIn("| frame hashes (informational) | identical (1 compared) |", clean)
        self.assertIn("tolerances (characterization, not the task oracle)", clean)
        self.assertIn("violations: none\nwithin_tolerance: True", clean)
        divergent = parity.format_report(parity.compare_traces(self.reference, record_fake(reject_at=3)))
        self.assertIn("| action 3 (move) |", divergent)
        self.assertIn("| action 4 (move) | issued on one side only |", divergent)
        self.assertIn("| released | True | False | NO |", divergent)
        self.assertIn("violations (", divergent)
        self.assertIn("- action 4: issued in reference only (reference 6 actions, candidate 4 actions)", divergent)
        self.assertTrue(divergent.endswith("within_tolerance: False"))
        replayed = parity.format_report(parity.compare_traces(self.reference, replay_fake(self.reference)))
        self.assertIn("| frame hashes (informational) | not comparable (1 reference / 0 candidate captures) |", replayed)


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------
class ReplayTests(unittest.TestCase):
    def test_replay_executes_the_recorded_actions_verbatim_and_reproduces_the_outcome(self):
        reference = record_fake()
        record = []
        replayed = replay_fake(reference, record)
        (scene, gui, sim), = record
        self.assertEqual((scene, gui), (make_scenario("two_object_sort", 0), False))
        self.assertEqual(sim.executed, [record_.action for record_ in reference.actions])
        self.assertEqual(replayed.outcome, reference.outcome)
        self.assertEqual(replayed.placement, reference.placement)
        self.assertEqual((replayed.origin, replayed.captures), ("replay", ()))
        self.assertTrue(sim.closed)
        report = parity.compare_traces(reference, replayed)
        self.assertTrue(report.within_tolerance)
        self.assertIsNone(report.frame_hashes_identical)

    def test_replay_stops_at_the_first_rejected_action_like_the_evaluator(self):
        reference = record_fake()
        record = []
        replayed = replay_fake(reference, record, reject_at=2)
        sim = record[0][2]
        self.assertEqual(len(sim.executed), 3)
        self.assertEqual(replayed.outcome, replace(reference.outcome, success=False, grasped=False, released=False,
                                                   placed=False, action_count=3, distance_cm=None,
                                                   detail="move rejected: fake rejection at 2"))
        self.assertEqual((replayed.outcome.grasped, replayed.outcome.terminated), (False, True))
        self.assertIsNone(replayed.placement)
        self.assertIsNone(replayed.settled)
        self.assertTrue(sim.closed)

    def test_replay_mirrors_the_action_budget_rule(self):
        reference = record_fake(max_actions=3)
        self.assertEqual(len(reference.actions), 3)
        self.assertEqual((reference.outcome.terminated, reference.outcome.success), (False, False))
        self.assertEqual(reference.outcome.detail, "action budget exhausted (3)")
        self.assertIsNone(reference.placement)
        replayed = replay_fake(reference)
        self.assertEqual(replayed.outcome, reference.outcome)
        self.assertIsNone(replayed.placement)

    def test_replay_of_an_empty_action_list_terminates_without_placing(self):
        with patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=())):
            reference = parity.record_trace("two_object_sort", seed=0, sim_factory=fake_factory([]))
        self.assertEqual(reference.actions, ())
        self.assertEqual((reference.outcome.terminated, reference.outcome.action_count), (True, 0))
        self.assertIsNone(reference.placement)
        replayed = replay_fake(reference)
        self.assertEqual(replayed.actions, ())
        self.assertEqual((replayed.outcome.terminated, replayed.outcome.action_count, replayed.outcome.detail),
                         (True, 0, "no recorded actions to replay"))
        self.assertTrue(parity.compare_traces(reference, replayed).within_tolerance)

    def test_replay_records_a_placement_failure_honestly(self):
        reference = record_fake()
        replayed = replay_fake(reference, drop_xy=(40.0, 30.0))
        self.assertIsNotNone(replayed.placement)
        self.assertEqual((replayed.placement.success, replayed.placement.released), (False, True))
        self.assertAlmostEqual(replayed.outcome.distance_cm, math.hypot(14, 22))
        self.assertEqual((replayed.outcome.success, replayed.outcome.placed, replayed.outcome.released),
                         (False, False, True))
        self.assertEqual(replayed.outcome.detail, "episode terminated; one or more manipulation stages failed")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
class SerializationTests(unittest.TestCase):
    def setUp(self):
        self.trace = record_fake()

    def test_json_round_trip(self):
        data = parity.trace_to_dict(self.trace)
        self.assertEqual(parity.trace_from_dict(json.loads(json.dumps(data))), _without_wall_time(self.trace))
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "trace.json"
            parity.write_trace(self.trace, path)
            self.assertEqual(parity.read_trace(path), _without_wall_time(self.trace))
            text = path.read_text(encoding="utf-8")
            self.assertEqual(parity._json_text(json.loads(text)) + "\n", text)
            self.assertEqual(self.trace.actions[0].action, Action("move", 28.0, 18.0, 15.6))
            self.assertIsInstance(self.trace.actions[0].after.objects[0].position_m, tuple)
            # What was measured in memory is not what the file keeps.
            self.assertTrue(all(record_.wall_time_s > 0.0 for record_ in self.trace.actions))
            self.assertTrue(all(record_.wall_time_s is None for record_ in parity.read_trace(path).actions))
            self.assertIsNone(parity.read_trace(path).mean_wall_time_s())
            self.assertAlmostEqual(self.trace.mean_wall_time_s(),
                                   sum(r.wall_time_s for r in self.trace.actions) / len(self.trace.actions))

    def test_every_action_field_round_trips(self):
        done = replace(self.trace.actions[0], action=Action("done", object_id="blue-cube", goal_xy_cm=(1.0, 2.0)))
        sparse = replace(self.trace.actions[1], action=Action("gripper", state="open"))
        trace = replace(self.trace, actions=(done, sparse) + self.trace.actions[2:])
        restored = parity.trace_from_dict(json.loads(json.dumps(parity.trace_to_dict(trace))))
        self.assertEqual(restored.actions[0].action, Action("done", object_id="blue-cube", goal_xy_cm=(1.0, 2.0)))
        self.assertEqual(parity.trace_to_dict(trace)["actions"][1]["action"], {"kind": "gripper", "state": "open"})
        self.assertEqual(restored, _without_wall_time(trace))

    def test_identical_snapshots_are_stored_once(self):
        data = parity.trace_to_dict(self.trace)
        self.assertEqual(len(data["states"]), 8)  # initial + six after-states + settled
        self.assertEqual(data["actions"][0]["before"], 0)
        self.assertEqual(data["actions"][1]["before"], data["actions"][0]["after"])
        self.assertEqual(data["settled"], 7)
        rejected = parity.trace_to_dict(record_fake(reject_at=1))["actions"][1]
        self.assertEqual(rejected["before"], rejected["after"])

    def test_key_order_and_content_are_deterministic(self):
        keys = ["schema_version", "origin", "recorded_at", "scenario", "seed", "variation_cm", "max_actions",
                "environment", "states", "actions", "outcome", "placement", "settled", "captures"]
        self.assertEqual(list(parity.trace_to_dict(self.trace)), keys)
        self.assertEqual(list(parity.trace_to_dict(self.trace)["actions"][0]),
                         ["index", "action", "accepted", "detail", "held_object_id", "steps", "sim_time_s", "before",
                          "after"])
        first, second = parity.trace_to_dict(record_fake()), parity.trace_to_dict(record_fake())
        # ``recorded_at`` is the only per-run field: two recordings of one episode differ in nothing else,
        # so a regenerated fixture's diff is exactly that one line (wall time is measured but not written).
        first.pop("recorded_at"), second.pop("recorded_at")
        self.assertEqual(first, second)
        self.assertNotIn("wall_time_s", json.dumps(first))
        self.assertEqual(self.trace.schema_version, 1)

    def test_unsupported_schema_version_is_rejected(self):
        data = parity.trace_to_dict(self.trace)
        data["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "schema_version 2"):
            parity.trace_from_dict(data)

    def test_shape_invalid_traces_are_rejected_as_value_errors(self):
        # Parseable JSON that is not a trace must be a data error (exit 2 on the
        # command line), never a KeyError/IndexError from inside the parser.
        data = parity.trace_to_dict(self.trace)
        for document, message in (
            ({"schema_version": 1, "origin": "record"}, "missing 'recorded_at', 'scenario', 'seed', 'variation_cm'"),
            ({**data, "states": []}, "not a parity trace: 'states' is empty"),
            ({**data, "actions": [{"index": 0}]}, "missing required field actions\\[0\\]\\.'action'"),
            ({**data, "actions": [{"index": 0, "action": {"kind": "move"}, "accepted": True, "detail": "x",
                                   "held_object_id": None, "steps": 1, "sim_time_s": 0.1, "before": 0, "after": 99}]},
             "malformed parity trace: IndexError"),
            ({**data, "seed": "abc"}, "malformed parity trace: ValueError"),
            ({**data, "outcome": {"success": True}}, "missing required field outcome\\.'scenario'"),
            ([1, 2, 3], "not a parity trace: expected a JSON object, got list"),
            ([], "expected a JSON object, got list"),
        ):
            with self.subTest(document=document):
                with self.assertRaisesRegex(ValueError, message):
                    parity.trace_from_dict(document)

    def test_a_trace_file_without_wall_time_still_reads(self):
        # Traces written before wall time was dropped from the format carry the field; it is ignored.
        data = parity.trace_to_dict(self.trace)
        for item in data["actions"]:
            item["wall_time_s"] = 0.5
        self.assertEqual(parity.trace_from_dict(data), _without_wall_time(self.trace))

    def test_json_text_keeps_scalars_inline_and_items_on_their_own_lines(self):
        text = parity._json_text({"a": [], "b": {}, "c": [[1, 2], [3]], "d": None, "e": "x", "f": 1.5, "g": (1, 2)})
        self.assertEqual(text, '{\n "a": [],\n "b": {},\n "c": [\n  [1, 2],\n  [3]\n ],\n "d": null,\n "e": "x",'
                                '\n "f": 1.5,\n "g": [1, 2]\n}')
        self.assertEqual(json.loads(text),
                         {"a": [], "b": {}, "c": [[1, 2], [3]], "d": None, "e": "x", "f": 1.5, "g": [1, 2]})


# ---------------------------------------------------------------------------
# CoppeliaSim factory resolution (stub module; the real client is never imported)
# ---------------------------------------------------------------------------
class CoppeliaFactoryTests(unittest.TestCase):
    def test_explicit_engine_reaches_the_stub_backend_through_sim_factory_for(self):
        record = []
        stub = coppelia_stub(record, sim_for=lambda scene: FakeSim(scene))
        with simulator_env(), patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": stub}):
            _backend, factory = parity._sim_factory("coppeliasim", "Bullet")
            sim = factory(make_scenario("two_object_sort"), gui=False)
        self.assertEqual(record, [{"scene": make_scenario("two_object_sort"), "gui": False,
                                   "host": "127.0.0.1", "port": 23000, "engine": "bullet"}])
        self.assertEqual((sim.backend, sim.physics_engine), ("coppeliasim", "bullet"))

    def test_engine_defaults_to_the_environment(self):
        record = []
        stub = coppelia_stub(record, sim_for=lambda scene: FakeSim(scene))
        for value, expected in (("MuJoCo", "mujoco"), ("bullet", "bullet")):
            with self.subTest(value=value), simulator_env(**{COPPELIA_ENGINE_ENV: value}), \
                    patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": stub}):
                parity._sim_factory("coppeliasim", None)[1](make_scenario("two_object_sort"))
                self.assertEqual(record[-1]["engine"], expected)

    def test_backend_defaults_to_the_environment(self):
        record = []
        stub = coppelia_stub(record, sim_for=lambda scene: FakeSim(scene))
        with simulator_env(**{SIM_BACKEND_ENV: "coppeliasim"}), patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": stub}):
            backend, factory = parity._sim_factory(None, None)
            factory(make_scenario("two_object_sort"))
        self.assertEqual(backend, "coppeliasim")
        self.assertEqual(record[0]["engine"], "mujoco")

    def test_engine_is_for_coppeliasim_only(self):
        with self.assertRaisesRegex(ValueError, "coppeliasim only"):
            parity._sim_factory("pybullet", "Bullet")
        self.assertEqual(parity._sim_factory("pybullet", None), ("pybullet", default_sim_factory))

    def test_trace_records_the_engine_and_version_the_simulator_reported(self):
        # ``--engine Bullet`` differs from the configured engine, so the trace
        # must say what ran, and the app version the backend declares wins.
        def sim_for(scene):
            sim = FakeSim(scene)
            sim.simulator_version = "4.10.0-rev0"
            return sim
        stub = coppelia_stub([], sim_for=sim_for)
        with simulator_env(**{COPPELIA_ENGINE_ENV: "mujoco"}), patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": stub}), \
                patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(_ESTIMATE,))):
            _backend, factory = parity._sim_factory("coppeliasim", "Bullet")
            trace = parity.record_trace("two_object_sort", seed=0, sim_factory=factory)
        self.assertEqual({key: trace.environment[key] for key in
                          ("sim_backend", "simulator_version", "physics_engine", "remote_api_version")},
                         {"sim_backend": "coppeliasim", "simulator_version": "4.10.0-rev0", "physics_engine": "bullet",
                          "remote_api_version": _CLIENT_VERSION})
        self.assertEqual(trace.initial.physics_engine, "bullet")

    def test_missing_backend_module_raises_import_error(self):
        with patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": None}):
            with self.assertRaises(ImportError):
                parity._sim_factory("coppeliasim", None)

    def test_module_imports_without_the_optional_backend_or_its_client(self):
        script = (
            "import sys\n"
            "import roboarm.parity\n"
            "assert 'roboarm.backends.coppelia.sim' not in sys.modules, 'optional backend imported eagerly'\n"
            "assert not [m for m in sys.modules if m == 'zmq' or m.startswith('zmq.')], 'zmq imported eagerly'\n"
            "assert 'coppeliasim_zmqremoteapi_client' not in sys.modules\n"
            "print('lazy-import-ok')\n"
        )
        completed = subprocess.run([sys.executable, "-c", script], cwd=_REPOSITORY, env={
            "PYTHONPATH": str(_REPOSITORY / "src" / "backend"), "PYTHONUTF8": "1"}, capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("lazy-import-ok", completed.stdout)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
class ParityCliTests(unittest.TestCase):
    def run_main(self, argv):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = parity.main(argv)
        return code, stdout.getvalue()

    def assert_exits(self, argv, code):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                parity.main(argv)
        self.assertEqual(caught.exception.code, code)
        return stderr.getvalue()

    @contextmanager
    def stub_backend(self, **env):
        record = []
        stub = coppelia_stub(record, sim_for=lambda scene: FakeSim(scene))
        with simulator_env(**env), patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": stub}), \
                patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(_ESTIMATE,))):
            yield record

    def test_record_on_the_stub_backend_writes_the_configured_engine(self):
        with tempfile.TemporaryDirectory() as tempdir, self.stub_backend() as record:
            out = Path(tempdir) / "nested" / "trace.json"
            code, stdout = self.run_main(["record", "--scenario", "two_object_sort", "--seed", "0",
                                          "--out", str(out),
                                          "--sim-backend", "coppeliasim", "--engine", "MuJoCo", "--variation-cm", "0"])
            self.assertEqual(code, 0)
            self.assertEqual(record[0]["engine"], "mujoco")
            trace = parity.read_trace(out)
            self.assertEqual({key: trace.environment[key] for key in
                              ("sim_backend", "simulator_version", "physics_engine", "remote_api_version")},
                             {"sim_backend": "coppeliasim", "simulator_version": None, "physics_engine": "mujoco",
                              "remote_api_version": _CLIENT_VERSION})
            self.assertIn("simulator=coppeliasim engine=mujoco version=None", stdout)
            self.assertIn("scenario=two_object_sort seed=0 success=True grasped=True released=True placed=True "
                          "terminated=True actions=6 ", stdout)
            self.assertIn(f"wrote {out} ({out.stat().st_size} bytes)", stdout)
            self.assertEqual(trace.outcome.success, True)

    def test_replay_and_compare_exit_zero_when_within_tolerance_and_one_otherwise(self):
        with tempfile.TemporaryDirectory() as tempdir, self.stub_backend():
            reference, replayed = Path(tempdir) / "ref.json", Path(tempdir) / "replay.json"
            self.run_main(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", str(reference),
                           "--sim-backend", "coppeliasim"])
            code, stdout = self.run_main(["replay", "--reference", str(reference), "--out", str(replayed),
                                          "--sim-backend", "coppeliasim", "--engine", "Bullet"])
            self.assertEqual(code, 0)
            self.assertTrue(replayed.exists())
            self.assertIn("reference=coppeliasim/mujoco None candidate=coppeliasim/bullet None", stdout)
            self.assertIn("within_tolerance: True", stdout)
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(replayed)])
            self.assertEqual(code, 0)
            self.assertIn("violations: none", stdout)
            # A replay that drops the cube elsewhere leaves the tolerances.
            data = json.loads(replayed.read_text())
            for state in data["states"][3:]:
                state["objects"][0]["position_m"][0] += 0.03
            perturbed = Path(tempdir) / "perturbed.json"
            perturbed.write_text(json.dumps(data))
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(perturbed)])
            self.assertEqual(code, 1)
            self.assertIn("within_tolerance: False", stdout)
            self.assertIn("XY error 3.000 cm exceeds 1.5 cm", stdout)

    def test_catalog_records_every_scenario_for_every_seed(self):
        with tempfile.TemporaryDirectory() as tempdir, self.stub_backend():
            out_dir = Path(tempdir) / "fixtures"
            code, stdout = self.run_main(["catalog", "--seeds", "0,1", "--out-dir", str(out_dir), "--sim-backend",
                                          "coppeliasim"])
            self.assertEqual(code, 0)
            expected = {parity.fixture_name(name, seed) for name in scenario_names() for seed in (0, 1)}
            self.assertEqual({path.name for path in out_dir.glob("*.json")}, expected)
            self.assertIn("| scenario | seed | success | grasped | released | placed | terminated | actions | distance_cm "
                          "| detail |", stdout)
            self.assertIn("| dense_cluster | 1 | True | True | True | True | True | 6 |", stdout)
            self.assertIn("| grasped, released, and placed within tolerance |\n", stdout)
            self.assertEqual(stdout.count("| True | True | True | True | True | 6 |"), 14)
            self.assertIn("wrote 14 traces to " + str(out_dir), stdout)
            self.assertIn("simulator=coppeliasim engine=mujoco version=None", stdout)

    def test_record_replay_compare_on_pybullet(self):
        with tempfile.TemporaryDirectory() as tempdir:
            reference, replayed = Path(tempdir) / "ref.json", Path(tempdir) / "replay.json"
            code, stdout = self.run_main(["record", "--scenario", "two_object_sort", "--seed", "0",
                                          "--out", str(reference)])
            self.assertEqual(code, 0)
            self.assertIn("simulator=pybullet engine=bullet version=" + package_version("pybullet"), stdout)
            self.assertIn("success=True", stdout)
            code, stdout = self.run_main(["replay", "--reference", str(reference), "--out", str(replayed),
                                          "--sim-backend", "pybullet"])
            self.assertEqual(code, 0)
            self.assertIn("violations: none", stdout)
            self.assertEqual(parity.read_trace(replayed).outcome.success, True)
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(replayed)])
            self.assertEqual(code, 0)
            self.assertIn("| action 5 (gripper) |", stdout)

    def test_compare_on_two_fixture_files_exits_0_and_on_a_perturbed_copy_exits_1(self):
        fixture = FIXTURE_DIR / parity.fixture_name("two_object_sort", 0)
        code, stdout = self.run_main(["compare", "--reference", str(fixture), "--candidate", str(fixture)])
        self.assertEqual(code, 0, stdout)
        self.assertIn("within_tolerance: True", stdout)
        data = json.loads(fixture.read_text())
        data["states"][3]["objects"][0]["position_m"][0] += 0.02
        with tempfile.TemporaryDirectory() as tempdir:
            perturbed = Path(tempdir) / "perturbed.json"
            perturbed.write_text(json.dumps(data))
            code, stdout = self.run_main(["compare", "--reference", str(fixture), "--candidate", str(perturbed)])
        self.assertEqual(code, 1)
        self.assertIn("action 2 blue-cube: XY error 2.000 cm exceeds 1.5 cm", stdout)
        self.assertIn("within_tolerance: False", stdout)

    def test_help_exits_zero_for_the_module_and_every_subcommand(self):
        for argv, expected in (([], "{record,replay,compare,catalog}"), (["record"], "--scenario"),
                               (["replay"], "--reference"), (["compare"], "--candidate"),
                               (["catalog"], "--out-dir")):
            with self.subTest(argv=argv):
                completed = subprocess.run([sys.executable, "-m", "roboarm.parity", *argv, "--help"], cwd=_REPOSITORY,
                                           env={"PYTHONPATH": str(_REPOSITORY / "src" / "backend"), "PYTHONUTF8": "1"},
                                           capture_output=True, text=True, timeout=120)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn(expected, completed.stdout)
                if argv and argv != ["compare"]:  # record/replay/catalog select the backend through the shared flags
                    self.assertIn("--sim-backend {pybullet,coppeliasim}", completed.stdout)
                    self.assertIn("--engine {mujoco,bullet}", completed.stdout)
        completed = subprocess.run([sys.executable, "-m", "roboarm.parity"], cwd=_REPOSITORY, env={
            "PYTHONPATH": str(_REPOSITORY / "src" / "backend"), "PYTHONUTF8": "1"}, capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 2)

    def test_usage_and_data_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as tempdir:
            out = str(Path(tempdir) / "x.json")
            message = self.assert_exits(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", out,
                                         "--engine", "MuJoCo"], 2)
            self.assertIn("--engine applies to --sim-backend coppeliasim only", message)
            message = self.assert_exits(["record", "--scenario", "two_object_sort", "--seed", "0"], 2)
            self.assertIn("the following arguments are required: --out", message)
            message = self.assert_exits(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", out,
                                         "--variation-cm", "9"], 2)
            self.assertIn("variation_cm must be between 0 and 6", message)
            message = self.assert_exits(["record", "--scenario", "nope", "--seed", "0", "--out", out], 2)
            self.assertIn("invalid choice: 'nope'", message)
            message = self.assert_exits(["catalog", "--seeds", "0,0", "--out-dir", tempdir], 2)
            self.assertIn("must be a comma-separated list of unique integers, got '0,0'", message)
            message = self.assert_exits(["catalog", "--seeds", "a,b", "--out-dir", tempdir], 2)
            self.assertIn("must be a comma-separated list of unique integers, got 'a,b'", message)
            message = self.assert_exits(["catalog", "--seeds", "", "--out-dir", tempdir], 2)
            self.assertIn("unique integers", message)
            message = self.assert_exits(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", out,
                                         "--engine", "ODE"], 2)
            self.assertRegex(message, r"invalid choice: 'ode' \(choose from '?mujoco'?, '?bullet'?\)")
            message = self.assert_exits(["compare", "--reference", str(Path(tempdir) / "missing.json"),
                                         "--candidate", str(Path(tempdir) / "missing.json")], 2)
            self.assertIn("No such file or directory", message)
            fixture = FIXTURE_DIR / parity.fixture_name("two_object_sort", 0)
            bad = Path(tempdir) / "bad.json"
            bad.write_text(json.dumps({"schema_version": 99}))
            message = self.assert_exits(["compare", "--reference", str(fixture), "--candidate", str(bad)], 2)
            self.assertIn("unsupported trace schema_version 99", message)
            other = FIXTURE_DIR / parity.fixture_name("two_object_sort", 1)
            message = self.assert_exits(["compare", "--reference", str(fixture), "--candidate", str(other)], 2)
            self.assertIn("traces describe different episodes: seed differs (reference 0, candidate 1)", message)

    def test_a_trace_of_another_variation_is_refused_by_name(self):
        # ``variation_cm`` is part of the episode's identity: a trace recorded at
        # another variation is another scene, so comparing it against the committed
        # set is a data error (exit 2) that names the field, never a divergence.
        fixture = FIXTURE_DIR / parity.fixture_name("two_object_sort", 0)
        with tempfile.TemporaryDirectory() as tempdir, self.stub_backend():
            self.assertEqual(parity.read_trace(fixture).variation_cm, FIXTURE_VARIATION_CM)
            # A reference recorded without ``--variation-cm`` (the default is 0) ...
            var0 = Path(tempdir) / "var0.json"
            code, stdout = self.run_main(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", str(var0),
                                          "--sim-backend", "coppeliasim"])
            self.assertEqual(code, 0, stdout)
            self.assertEqual(parity.read_trace(var0).variation_cm, 0.0)
            # ... is refused as a candidate for the committed set, and vice versa.
            for reference, candidate in ((fixture, var0), (var0, fixture)):
                with self.subTest(reference=reference.name):
                    message = self.assert_exits(["compare", "--reference", str(reference), "--candidate",
                                                 str(candidate)], 2)
                    self.assertIn("traces describe different episodes: variation_cm differs", message)
            # A replay always runs at its reference's variation and stays comparable with it ...
            replayed = Path(tempdir) / "replayed.json"
            code, stdout = self.run_main(["replay", "--reference", str(var0), "--out", str(replayed),
                                          "--sim-backend", "coppeliasim", "--engine", "Bullet"])
            self.assertEqual(code, 0, stdout)
            self.assertEqual(parity.read_trace(replayed).variation_cm, 0.0)
            # ... but its result is refused as a candidate for a reference of another variation.
            message = self.assert_exits(["compare", "--reference", str(fixture), "--candidate", str(replayed)], 2)
            self.assertIn("variation_cm differs (reference 2.0, candidate 0.0)", message)

    def test_parseable_but_shape_invalid_trace_exits_2(self):
        # Exit 2 (data error), never 1 (the divergence code a script would read
        # as a parity failure) and never a traceback.
        fixture = FIXTURE_DIR / parity.fixture_name("two_object_sort", 0)
        with tempfile.TemporaryDirectory() as tempdir:
            bad = Path(tempdir) / "bad.json"
            truncated = json.loads(fixture.read_text())
            truncated["actions"][1]["after"] = 99
            for document, expected in (({"schema_version": 1, "origin": "record"},
                                        "not a parity trace: missing 'recorded_at', 'scenario', 'seed', "
                                        "'variation_cm'"),
                                       ({**json.loads(fixture.read_text()), "states": []},
                                        "not a parity trace: 'states' is empty"),
                                       ([1, 2, 3], "not a parity trace: expected a JSON object, got list"),
                                       (truncated, "malformed parity trace: IndexError")):
                with self.subTest(expected=expected):
                    bad.write_text(json.dumps(document))
                    message = self.assert_exits(["compare", "--reference", str(fixture), "--candidate", str(bad)], 2)
                    self.assertIn(expected, message)
            # The replay path reads the reference through the same parser.
            with self.stub_backend():
                message = self.assert_exits(["replay", "--reference", str(bad), "--sim-backend", "coppeliasim"], 2)
            self.assertIn("malformed parity trace: IndexError", message)

    def test_compare_prints_a_warning_when_action_lists_differ_without_changing_the_exit_code(self):
        with tempfile.TemporaryDirectory() as tempdir, self.stub_backend():
            reference, other = Path(tempdir) / "ref.json", Path(tempdir) / "other.json"
            self.run_main(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", str(reference),
                           "--sim-backend", "coppeliasim"])
            data = json.loads(reference.read_text())
            data["actions"][0]["action"]["x_cm"] += 1.0
            # The after-state follows the shifted move (end effector included), so no tolerance is left.
            ee = data["states"][data["actions"][0]["after"]]["ee_position_m"]
            data["states"][data["actions"][0]["after"]]["ee_position_m"] = [ee[0] + 0.01, ee[1], ee[2]]
            other.write_text(json.dumps(data))
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(other)])
            self.assertEqual(code, 0, stdout)
            self.assertIn("violations: none", stdout)
            self.assertIn("warning: the traces issued different actions (informational, not gated); first difference "
                          "at action 0: reference {\"kind\": \"move\", \"x_cm\": 28.0, \"y_cm\": 18.0, "
                          "\"z_cm\": 15.6}, candidate {\"kind\": \"move\", \"x_cm\": 29.0, \"y_cm\": 18.0, "
                          "\"z_cm\": 15.6}", stdout)
            self.assertIn("within_tolerance: True", stdout)
            # Wall time is not stored in a trace file, so a file-vs-file comparison reports none.
            self.assertIn("| mean wall time per action (s) | n/a | n/a | - |", stdout)
            # Identical action lists: no warning line.
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(reference)])
            self.assertEqual(code, 0, stdout)
            self.assertNotIn("warning:", stdout)
            # A replay in memory still reports its measured wall time next to the reference's absent one.
            code, stdout = self.run_main(["replay", "--reference", str(reference), "--out", str(other),
                                          "--sim-backend", "coppeliasim"])
            self.assertEqual(code, 0, stdout)
            self.assertNotIn("warning:", stdout)
            self.assertRegex(stdout, r"\| mean wall time per action \(s\) \| n/a \| 0\.\d{4} \| - \|")
            # The exit code stays driven by the tolerance result: a real divergence still exits 1.
            data["states"][data["actions"][0]["after"]]["ee_position_m"] = [ee[0] + 0.05, ee[1], ee[2]]
            other.write_text(json.dumps(data))
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(other)])
            self.assertEqual(code, 1)
            self.assertIn("first difference at action 0", stdout)
            self.assertIn("within_tolerance: False", stdout)

    def test_compare_reports_a_differing_initial_state_without_failing(self):
        with tempfile.TemporaryDirectory() as tempdir, self.stub_backend():
            reference, other = Path(tempdir) / "ref.json", Path(tempdir) / "other.json"
            self.run_main(["record", "--scenario", "two_object_sort", "--seed", "0", "--out", str(reference),
                           "--sim-backend", "coppeliasim"])
            data = json.loads(reference.read_text())
            # states[0] is the initial state: the candidate starts with its end effector 9 cm away and
            # turned 180 deg, like another backend's home configuration.
            data["states"][0]["ee_position_m"][0] += 0.09
            data["states"][0]["ee_quaternion_xyzw"] = [0.0, 0.0, 0.0, 1.0]
            other.write_text(json.dumps(data))
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(other)])
            self.assertEqual(code, 0, stdout)
            self.assertIn("initial state differs between backends (not gated): end-effector position error 9.000 cm "
                          "exceeds 2.0 cm; end-effector orientation error 180.00 deg exceeds 12.0 deg", stdout)
            self.assertIn("| initial | 0.000 | 0.000 | 0.00 | 9.000 | 180.00 | - | - |", stdout)
            self.assertIn("violations: none\nwithin_tolerance: True", stdout)
            self.assertNotIn("- initial:", stdout)
            # Agreeing initial states print no such line, and a divergence after an action is still
            # gated (exit 1) next to a reported initial one.
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(reference)])
            self.assertEqual(code, 0, stdout)
            self.assertNotIn("initial state differs", stdout)
            data["states"][1]["ee_position_m"][0] += 0.03  # states[1] is the after-state of action 0
            other.write_text(json.dumps(data))
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(other)])
            self.assertEqual(code, 1)
            self.assertIn("initial state differs between backends (not gated)", stdout)
            self.assertIn("- action 0: end-effector position error 3.000 cm exceeds 2.0 cm", stdout)
            self.assertIn("within_tolerance: False", stdout)

    def test_compare_and_replay_print_a_stage_divergence_first_and_still_exit_1(self):
        record = []
        stub = coppelia_stub(record, sim_for=lambda scene: FakeSim(scene, reject_at=3))
        with tempfile.TemporaryDirectory() as tempdir, \
                simulator_env(), patch.dict(sys.modules, {"roboarm.backends.coppelia.sim": stub}), \
                patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(_ESTIMATE,))):
            reference, stopped = Path(tempdir) / "ref.json", Path(tempdir) / "stopped.json"
            parity.write_trace(record_fake(), reference)
            parity.write_trace(record_fake(reject_at=3), stopped)
            expected = [
                "stage divergence: first differing action index 3 (move): accepted reference=True, candidate=False "
                "(reference 6 actions, candidate 4 actions)",
                'stage divergence: action 3 detail reference="accepted" candidate="move rejected: fake rejection at 3"',
            ]
            code, stdout = self.run_main(["compare", "--reference", str(reference), "--candidate", str(stopped)])
            self.assertEqual(code, 1)
            self.assertEqual(stdout.splitlines()[:3], expected + [
                "parity: scenario=two_object_sort seed=0 reference=pybullet/bullet "
                + package_version("pybullet") + " candidate=pybullet/bullet " + package_version("pybullet")])
            self.assertIn("- action 3: reference accepted=True, candidate accepted=False", stdout)
            self.assertIn("within_tolerance: False", stdout)
            # The same block opens a replay whose candidate backend rejects the action.
            code, stdout = self.run_main(["replay", "--reference", str(reference), "--sim-backend", "coppeliasim"])
            self.assertEqual(code, 1)
            self.assertEqual(stdout.splitlines()[:2], expected)
            self.assertEqual(len(record), 1)


# ---------------------------------------------------------------------------
# The build-stable fixture gate, pinned with FakeSim
# ---------------------------------------------------------------------------
class BuildStableGateTests(unittest.TestCase):
    """``_assert_build_stable`` is the gate the committed fixtures are held to
    on every run.  On the machine that recorded them nothing diverges at all,
    so what it gates -- and what it only reports -- is pinned here with
    hand-built traces."""

    def setUp(self):
        self.fixture = record_fake()
        self.target = self.fixture.outcome.target_id
        self.bystander = next(obj.object_id for obj in self.fixture.settled.objects if obj.object_id != self.target)
        self.assertNotEqual(self.bystander, self.target)
        self.assertTrue(self.fixture.outcome.success)

    def gate(self, candidate):
        """Run the fixture gate on ``candidate``; return ``(report, printed
        output, problems)`` with ``problems`` the gate's message list (``[]`` when it passed)."""
        report = parity.compare_traces(self.fixture, candidate)
        output = io.StringIO()
        with redirect_stdout(output):
            _assert_build_stable(self, "fake-0", self.fixture, candidate, report)
        return report, output.getvalue()

    def assert_gated(self, candidate, *messages):
        with self.assertRaises(AssertionError) as caught:
            self.gate(candidate)
        for message in messages:
            self.assertIn(message, str(caught.exception))

    @staticmethod
    def _with_action(trace, index, action):
        return replace(trace, actions=trace.actions[:index] + (replace(trace.actions[index], action=action),)
                       + trace.actions[index + 1:])

    @staticmethod
    def _with_ee(trace, index, dx_cm=0.0, tilt_deg=0.0):
        record = trace.actions[index]
        x, y, z = record.after.ee_position_m
        half = math.radians(tilt_deg) / 2
        after = replace(record.after, ee_position_m=(x + dx_cm / 100, y, z),
                        ee_quaternion_xyzw=(math.cos(half), 0.0, 0.0, math.sin(half)))
        return replace(trace, actions=trace.actions[:index] + (replace(record, after=after),)
                       + trace.actions[index + 1:])

    def test_identical_and_replayed_traces_pass_with_one_summary_line(self):
        for candidate, frames in ((record_fake(), "identical"), (replay_fake(self.fixture), "n/a")):
            with self.subTest(frames=frames):
                report, output = self.gate(candidate)
                self.assertEqual(len(output.strip().splitlines()), 1)
                self.assertIn("fake-0: gated max EE 0.0000 cm / 0.0000 deg, move targets 0.0000 cm; "
                              "reported, not gated: max object XY 0.0000 cm, Z 0.0000 cm, angle 0.0000 deg; "
                              f"frame hashes {frames}", output)
                self.assertTrue(report.within_tolerance)

    def test_object_deltas_are_reported_not_gated(self):
        # The cross-build pybullet divergence is object pose: the gate prints it and never fails on it,
        # for the target and bystanders alike, while ``compare_traces`` keeps listing every violation.
        settled = self.fixture.settled
        for label, candidate, line in (
            ("bystander XY at settle", replace(self.fixture, settled=_with_object(settled, self.bystander, dx_cm=6.0)),
             "max object XY 6.0000 cm"),
            ("bystander Z at settle", replace(self.fixture, settled=_with_object(settled, self.bystander, dz_cm=5.0)),
             "Z 5.0000 cm"),
            ("bystander orientation at settle",
             replace(self.fixture, settled=_with_object(settled, self.bystander, yaw_deg=15.0)), "angle 15.0000 deg"),
            ("target at settle", replace(self.fixture, settled=_with_object(settled, self.target, dx_cm=2.0)),
             "max object XY 2.0000 cm"),
            ("bystander before the settle", _after_perturbed(self.fixture, 2, self.bystander, dx_cm=6.0),
             "max object XY 6.0000 cm"),
        ):
            with self.subTest(perturbation=label):
                report, output = self.gate(candidate)
                self.assertTrue(report.violations, "compare_traces stays strict")
                self.assertFalse(report.within_tolerance)
                self.assertIn(line, output)
                self.assertIn("gated max EE 0.0000 cm / 0.0000 deg, move targets 0.0000 cm", output)

    def test_action_list_is_gated_up_to_perception_jitter(self):
        move = self.fixture.actions[0].action
        x, y, z = move.x_cm, move.y_cm, move.z_cm
        for label, action, gated in (
            ("jitter inside 0.5 cm", Action("move", x + 0.3, y + 0.3, z), False),
            ("target 0.6 cm apart", Action("move", x + 0.6, y, z), True),
            ("other kind", Action("gripper", state="closed"), True),
            ("other state on the gripper", None, True),
            ("other object on a done action", Action("done", object_id="red-cube"), True),
        ):
            with self.subTest(action=label):
                candidate = self._with_action(self.fixture, 0, action) if action is not None else \
                    self._with_action(self.fixture, 2, Action("gripper", state="open"))
                if gated:
                    self.assert_gated(candidate, "fake-0: action 0:" if action is not None else "fake-0: action 2:")
                else:
                    _report, output = self.gate(candidate)
                    self.assertIn("move targets 0.4243 cm", output)
        # An episode that stops early (a rejection on one build only) issues fewer actions.
        self.assert_gated(record_fake(reject_at=3), "fake-0: action 3: accepted flag differs", "fake-0: action 4: "
                        "issued on one side only", "fake-0: action 5: issued on one side only")

    def test_accepted_flags_and_held_objects_are_gated(self):
        record = self.fixture.actions[2]
        rejected = replace(self.fixture, actions=self.fixture.actions[:2] + (replace(record, accepted=False),)
                           + self.fixture.actions[3:])
        self.assert_gated(rejected, "fake-0: action 2: accepted flag differs (reference True, candidate False)")
        record = self.fixture.actions[3]
        dropped = replace(self.fixture, actions=self.fixture.actions[:3] + (replace(record, held_object_id=None),)
                          + self.fixture.actions[4:])
        self.assert_gated(dropped, "fake-0: action 3: held object differs (reference 'blue-cube', candidate None)")

    def test_final_oracle_booleans_are_gated(self):
        flipped = replace(self.fixture, outcome=replace(self.fixture.outcome, placed=False, success=False))
        self.assert_gated(flipped, "fake-0: outcome.placed differs (reference True, candidate False)",
                          "fake-0: outcome.success differs (reference True, candidate False)")
        shorter = replace(self.fixture, outcome=replace(self.fixture.outcome, action_count=5))
        self.assert_gated(shorter, "fake-0: outcome.action_count differs (reference 6, candidate 5)")
        unscored = replace(self.fixture, placement=None)
        self.assert_gated(unscored, "fake-0: placement presence differs (reference scored, candidate none)")
        failed = replace(self.fixture, placement=replace(self.fixture.placement, success=False))
        self.assert_gated(failed, "fake-0: placement.success differs (reference True, candidate False)")

    def test_end_effector_trajectory_is_gated_within_the_tolerances(self):
        _report, output = self.gate(self._with_ee(self.fixture, 3, dx_cm=1.9, tilt_deg=11.0))
        self.assertIn("gated max EE 1.9000 cm / 11.0000 deg", output)
        self.assert_gated(self._with_ee(self.fixture, 3, dx_cm=2.1),
                          "fake-0: action 3: end-effector position error 2.100 cm exceeds 2.0 cm")
        self.assert_gated(self._with_ee(self.fixture, 3, tilt_deg=14.0),
                          "fake-0: action 3: end-effector orientation error 14.00 deg exceeds 12.0 deg")

    def test_every_problem_is_listed_in_one_failure(self):
        broken = self._with_action(self._with_ee(self.fixture, 3, dx_cm=2.5), 0, Action("gripper", state="closed"))
        broken = replace(broken, outcome=replace(broken.outcome, success=False))
        self.assert_gated(broken, "fake-0: action 0: kind, state, object, or goal differs",
                          "fake-0: action 3: end-effector position error 2.500 cm exceeds 2.0 cm",
                          "fake-0: outcome.success differs")


# ---------------------------------------------------------------------------
# The committed PyBullet fixtures
# ---------------------------------------------------------------------------
class PyBulletFixtureTests(unittest.TestCase):
    """The committed fixtures are the PyBullet reference: every run re-records
    and replays them on the default backend and holds the result to the
    build-stable gate (see ``_assert_build_stable``), printing every object
    delta per fixture."""

    @staticmethod
    def fixtures():
        for scenario in scenario_names():
            for seed in FIXTURE_SEEDS:
                yield parity.fixture_name(scenario, seed), scenario, seed

    def test_fixture_set_covers_every_scenario_and_seed_and_stays_small(self):
        expected = {parity.fixture_name(scenario, seed) for scenario in scenario_names() for seed in FIXTURE_SEEDS}
        self.assertEqual({path.name for path in FIXTURE_DIR.glob("*.json")}, expected)
        for name, _scenario, _seed in self.fixtures():
            path = FIXTURE_DIR / name
            self.assertLess(path.stat().st_size, FIXTURE_SIZE_LIMIT_BYTES, name)
            fixture = parity.read_trace(path)
            self.assertEqual((fixture.origin, fixture.schema_version), ("record", 1))
            self.assertEqual(fixture.environment["sim_backend"], "pybullet")
            self.assertEqual(fixture.environment["simulator_version"], package_version("pybullet"),
                             f"{name} was recorded with another pybullet; regenerate the fixtures")
            # The set is the variation-2 catalog: regenerating without
            # ``--variation-cm 2`` would silently replace it with the base layout.
            self.assertEqual(fixture.variation_cm, FIXTURE_VARIATION_CM, name)

    def test_fixture_seeds_are_distinct_scenes_and_honest_failures_are_kept(self):
        by_scenario = {}
        for name, scenario, _seed in self.fixtures():
            by_scenario.setdefault(scenario, []).append(parity.read_trace(FIXTURE_DIR / name))
        for scenario, traces in by_scenario.items():
            with self.subTest(scenario=scenario):
                layouts = {tuple(tuple(obj.position_m) for obj in trace.initial.objects) for trace in traces}
                self.assertEqual(len(layouts), len(FIXTURE_SEEDS), f"{scenario}: seeds share one layout")
        failures = [trace for traces in by_scenario.values() for trace in traces if not trace.outcome.success]
        self.assertTrue(failures, "no honest failure in the fixture set")
        for trace in failures:
            # An honest failure keeps its rejected action, has no placement, and was not relaxed.
            self.assertFalse(trace.actions[-1].accepted, trace.outcome)
            self.assertEqual(trace.outcome.detail, trace.actions[-1].detail)
            self.assertEqual(trace.outcome.action_count, len(trace.actions))
            self.assertIsNone(trace.placement)
            self.assertIsNone(trace.settled)
            self.assertFalse(trace.outcome.success)

    def test_record_trace_leaves_the_episode_unchanged(self):
        trace = parity.record_trace("two_object_sort", seed=0, sim_factory=sim_factory_for("pybullet"))
        self.assertEqual(trace.outcome.as_task_outcome(trace.actions), evaluate_scenario("two_object_sort", seed=0))
        self.assertEqual(trace.environment["physics_engine"], "bullet")
        self.assertEqual(len(trace.captures), 1)
        self.assertEqual(trace.captures[0].primary.shape, (240, 320, 3))
        self.assertEqual(len(trace.captures[0].auxiliary), 1)

    def test_every_fixture_re_records_on_pybullet_build_stable(self):
        for name, scenario, seed in self.fixtures():
            with self.subTest(fixture=name):
                fixture = parity.read_trace(FIXTURE_DIR / name)
                trace = parity.record_trace(scenario, seed=seed, variation_cm=fixture.variation_cm,
                                            sim_factory=sim_factory_for("pybullet"))
                _assert_build_stable(self, name, fixture, trace, parity.compare_traces(fixture, trace))

    def test_every_fixture_replays_on_pybullet_build_stable(self):
        for name, _scenario, _seed in self.fixtures():
            with self.subTest(fixture=name):
                fixture = parity.read_trace(FIXTURE_DIR / name)
                replayed = parity.replay_trace(fixture, sim_factory=sim_factory_for("pybullet"))
                self.assertEqual(replayed.variation_cm, fixture.variation_cm)
                _assert_build_stable(self, name, fixture, replayed, parity.compare_traces(fixture, replayed))

    def test_recordings_compare_strictly_at_zero_delta_on_the_recording_build(self):
        # ``compare_traces`` is the strict comparison the CLI applies.  On the
        # pybullet build that recorded the fixtures it holds bit for bit, frame
        # hashes included; another build (the CI runner's) does not reproduce
        # the frames, and there the build-stable gate above is what holds.
        fixture = parity.read_trace(FIXTURE_DIR / "two_object_sort-0.json")
        trace = parity.record_trace("two_object_sort", seed=0, variation_cm=fixture.variation_cm,
                                    sim_factory=sim_factory_for("pybullet"))
        if trace.captures != fixture.captures:
            self.skipTest("this pybullet build does not reproduce the committed frame hashes; the strict "
                          "zero-delta check runs only on the build that recorded the fixtures")
        for name, scenario, seed in (("two_object_sort-0.json", "two_object_sort", 0),
                                     ("edge_to_edge-2.json", "edge_to_edge", 2)):
            with self.subTest(fixture=name):
                fixture = parity.read_trace(FIXTURE_DIR / name)
                trace = parity.record_trace(scenario, seed=seed, variation_cm=fixture.variation_cm,
                                            sim_factory=sim_factory_for("pybullet"))
                report = parity.compare_traces(fixture, trace)
                self.assertTrue(report.within_tolerance, parity.format_report(report))
                self.assertEqual(report.violations, ())
                self.assertIsNone(report.first_action_difference)
                self.assertTrue(report.frame_hashes_identical)
                self.assertEqual(_max_deltas(report), {field: 0.0 for field in _max_deltas(report)})


class RecordingSimVersionSnapshotTests(unittest.TestCase):
    def test_version_survives_wrapped_sim_clearing_it_on_close(self):
        class ClearingSim(FakeSim):
            def __init__(self, scene):
                super().__init__(scene, backend="coppeliasim")
                self.physics_engine = "mujoco"
                self.simulator_version = "4.10.0 rev0"

            def close(self):
                super().close()
                self.simulator_version = None

        raw = ClearingSim(make_scenario("two_object_sort", seed=0))
        proxy = parity.RecordingSim(raw)
        proxy.close()
        self.assertIsNone(raw.simulator_version)
        self.assertEqual(proxy.version, "4.10.0 rev0")

if __name__ == "__main__":
    unittest.main()
