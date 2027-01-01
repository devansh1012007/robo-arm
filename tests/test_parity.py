"""Cross-backend parity harness: recording proxy, replay, comparison, serialization, CLI.

The committed PyBullet fixtures under ``tests/fixtures/parity`` are the
reference: every run re-records and replays them on the default backend and
fails with the exact deltas when it drifts.  The comparison, serialization,
and CLI paths are unit-tested with a physics-free ``FakeSim`` (a divergence is
built by hand, not by waiting for physics), and the CoppeliaSim branch is
exercised through a stub module injected into ``sys.modules`` -- neither the
real backend nor its ZeroMQ client is imported here.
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

_REPOSITORY = Path(__file__).resolve().parents[1]
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "parity"
FIXTURE_SEEDS = (0, 1, 2)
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
        self.physics_engine = "Bullet"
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
    stub = ModuleType("roboarm.coppelia_sim")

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


def _kinds(report):
    return [violation.kind for violation in report.violations]


def _max_deltas(report):
    states = [report.initial] + [action.after for action in report.actions if action.after is not None]
    if report.settled is not None:
        states.append(report.settled)
    fields = ("max_object_xy_cm", "max_object_z_cm", "max_object_angle_deg", "ee_position_cm", "ee_orientation_deg")
    return {field: max(getattr(state, field) for state in states) for field in fields}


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
            "sim_backend": "pybullet", "simulator_version": package_version("pybullet"), "physics_engine": "Bullet",
            "remote_api_version": _CLIENT_VERSION, "numpy": np.__version__, "pybullet": package_version("pybullet")})
        # A backend outside settings.SIM_BACKENDS (a test double) is recorded by name without versions.
        unknown = record_fake(backend="stub")
        self.assertEqual({key: unknown.environment[key] for key in
                          ("sim_backend", "simulator_version", "physics_engine", "remote_api_version")},
                         {"sim_backend": "stub", "simulator_version": None, "physics_engine": "Bullet",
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
        self.assertEqual((report.reference, report.candidate), ("pybullet/Bullet " + package_version("pybullet"),) * 2)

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

    def test_settled_state_is_compared_and_initial_state_too(self):
        candidate = replace(self.reference, settled=_with_object(self.reference.settled, "blue-cube", dx_cm=3.0))
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual([(v.kind, v.state, v.action_index) for v in report.violations], [("object_xy", "settled", None)])
        self.assertIn("settled blue-cube: XY error 3.000 cm exceeds 1.5 cm (reference (54.00, 8.00) cm, "
                      "candidate (57.00, 8.00) cm)", report.violations[0].message)
        candidate = replace(self.reference, initial=_with_object(self.reference.initial, "blue-cube", dx_cm=3.0))
        report = parity.compare_traces(self.reference, candidate)
        self.assertEqual((report.violations[0].kind, report.violations[0].state), ("object_xy", "initial"))
        self.assertIn("initial blue-cube: XY error 3.000 cm", report.violations[0].message)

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
        with self.assertRaisesRegex(ValueError, "different episodes"):
            parity.compare_traces(self.reference, record_fake(seed=1))
        with self.assertRaisesRegex(ValueError, "different episodes"):
            parity.compare_traces(self.reference, record_fake(scenario="dense_cluster"))
        varied = replace(self.reference, variation_cm=2.0)
        with self.assertRaisesRegex(ValueError, "different episodes"):
            parity.compare_traces(self.reference, varied)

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
        self.assertEqual(parity.trace_from_dict(json.loads(json.dumps(data))), self.trace)
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "trace.json"
            parity.write_trace(self.trace, path)
            self.assertEqual(parity.read_trace(path), self.trace)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(parity._json_text(json.loads(text)) + "\n", text)
            self.assertEqual(self.trace.actions[0].action, Action("move", 28.0, 18.0, 15.6))
            self.assertIsInstance(self.trace.actions[0].after.objects[0].position_m, tuple)

    def test_every_action_field_round_trips(self):
        done = replace(self.trace.actions[0], action=Action("done", object_id="blue-cube", goal_xy_cm=(1.0, 2.0)))
        sparse = replace(self.trace.actions[1], action=Action("gripper", state="open"))
        trace = replace(self.trace, actions=(done, sparse) + self.trace.actions[2:])
        restored = parity.trace_from_dict(json.loads(json.dumps(parity.trace_to_dict(trace))))
        self.assertEqual(restored.actions[0].action, Action("done", object_id="blue-cube", goal_xy_cm=(1.0, 2.0)))
        self.assertEqual(parity.trace_to_dict(trace)["actions"][1]["action"], {"kind": "gripper", "state": "open"})
        self.assertEqual(restored, trace)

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
        first, second = parity.trace_to_dict(record_fake()), parity.trace_to_dict(record_fake())
        for data in (first, second):
            data.pop("recorded_at")
            for item in data["actions"]:
                item.pop("wall_time_s")
        self.assertEqual(first, second)
        self.assertEqual(self.trace.schema_version, 1)

    def test_unsupported_schema_version_is_rejected(self):
        data = parity.trace_to_dict(self.trace)
        data["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "schema_version 2"):
            parity.trace_from_dict(data)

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
        with simulator_env(), patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}):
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
                    patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}):
                parity._sim_factory("coppeliasim", None)[1](make_scenario("two_object_sort"))
                self.assertEqual(record[-1]["engine"], expected)

    def test_backend_defaults_to_the_environment(self):
        record = []
        stub = coppelia_stub(record, sim_for=lambda scene: FakeSim(scene))
        with simulator_env(**{SIM_BACKEND_ENV: "coppeliasim"}), patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}):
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
        with simulator_env(**{COPPELIA_ENGINE_ENV: "mujoco"}), patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}), \
                patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(_ESTIMATE,))):
            _backend, factory = parity._sim_factory("coppeliasim", "Bullet")
            trace = parity.record_trace("two_object_sort", seed=0, sim_factory=factory)
        self.assertEqual({key: trace.environment[key] for key in
                          ("sim_backend", "simulator_version", "physics_engine", "remote_api_version")},
                         {"sim_backend": "coppeliasim", "simulator_version": "4.10.0-rev0", "physics_engine": "bullet",
                          "remote_api_version": _CLIENT_VERSION})
        self.assertEqual(trace.initial.physics_engine, "bullet")

    def test_missing_backend_module_raises_import_error(self):
        with patch.dict(sys.modules, {"roboarm.coppelia_sim": None}):
            with self.assertRaises(ImportError):
                parity._sim_factory("coppeliasim", None)

    def test_module_imports_without_the_optional_backend_or_its_client(self):
        script = (
            "import sys\n"
            "import roboarm.parity\n"
            "assert 'roboarm.coppelia_sim' not in sys.modules, 'optional backend imported eagerly'\n"
            "assert not [m for m in sys.modules if m == 'zmq' or m.startswith('zmq.')], 'zmq imported eagerly'\n"
            "assert 'coppeliasim_zmqremoteapi_client' not in sys.modules\n"
            "print('lazy-import-ok')\n"
        )
        completed = subprocess.run([sys.executable, "-c", script], cwd=_REPOSITORY, env={
            "PYTHONPATH": str(_REPOSITORY), "PYTHONUTF8": "1"}, capture_output=True, text=True, timeout=120)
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
        with simulator_env(**env), patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}), \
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
            self.assertIn("simulator=pybullet engine=Bullet version=" + package_version("pybullet"), stdout)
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
                                           env={"PYTHONPATH": str(_REPOSITORY), "PYTHONUTF8": "1"},
                                           capture_output=True, text=True, timeout=120)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn(expected, completed.stdout)
                if argv and argv != ["compare"]:  # record/replay/catalog select the backend through the shared flags
                    self.assertIn("--sim-backend {pybullet,coppeliasim}", completed.stdout)
                    self.assertIn("--engine {mujoco,bullet}", completed.stdout)
        completed = subprocess.run([sys.executable, "-m", "roboarm.parity"], cwd=_REPOSITORY, env={
            "PYTHONPATH": str(_REPOSITORY), "PYTHONUTF8": "1"}, capture_output=True, text=True, timeout=120)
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
            self.assertIn("invalid choice: 'ode' (choose from mujoco, bullet)", message)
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
            self.assertIn("traces describe different episodes", message)


# ---------------------------------------------------------------------------
# The committed PyBullet fixtures
# ---------------------------------------------------------------------------
class PyBulletFixtureTests(unittest.TestCase):
    """The committed fixtures are the PyBullet reference: every run re-records
    and replays them on the default backend and fails with the exact deltas."""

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

    @staticmethod
    def _is_settled_bystander(violation, fixture):
        """A non-target object at the post-release settle (see ``_assert_agreement``)."""
        return (violation.state == "settled" and violation.object_id is not None
                and violation.object_id != fixture.outcome.target_id)

    def _assert_agreement(self, name, fixture, trace, report):
        """Gate on what is stable across pybullet builds and print everything.

        Two recordings on one machine agree bit for bit, but pybullet is not
        bit-reproducible across builds: on the CI runner (pip-built with the
        runner's compiler) the arm and target trajectories agree with these
        fixtures to within 0.35 cm / 3.2 deg, while in ``edge_to_edge`` the
        released cube lands next to a bystander that comes to rest 6.2 cm
        apart between the two builds.  The gate therefore requires every
        outcome, placement, accepted, and held boolean to be identical and
        every compared state to be within the characterization tolerances,
        except for non-target objects at the settle, whose deltas are printed
        and not gated.  ``compare_traces`` itself stays strict.
        """
        reported = [v for v in report.violations if self._is_settled_bystander(v, fixture)]
        gated = [v for v in report.violations if not self._is_settled_bystander(v, fixture)]
        deltas = _max_deltas(report)
        frames = ("n/a" if report.frame_hashes_identical is None
                  else "identical" if report.frame_hashes_identical else "DIFFERENT")
        print(f"{name}: max object XY {deltas['max_object_xy_cm']:.4f} cm, Z {deltas['max_object_z_cm']:.4f} cm, "
              f"angle {deltas['max_object_angle_deg']:.4f} deg; EE {deltas['ee_position_cm']:.4f} cm / "
              f"{deltas['ee_orientation_deg']:.4f} deg; frame hashes {frames}")
        for violation in reported:
            print(f"{name}: settled bystander (reported, not gated): {violation.message}")
        self.assertEqual(gated, [], f"{name} left the tolerances:\n{parity.format_report(report)}")
        for field in _OUTCOME_FIELDS:
            self.assertEqual(getattr(fixture.outcome, field), getattr(trace.outcome, field),
                             f"{name}: outcome.{field} differs ({fixture.outcome} vs {trace.outcome})")
        self.assertEqual(fixture.outcome.action_count, trace.outcome.action_count)
        self.assertEqual([record_.accepted for record_ in fixture.actions],
                         [record_.accepted for record_ in trace.actions])
        self.assertEqual([record_.held_object_id for record_ in fixture.actions],
                         [record_.held_object_id for record_ in trace.actions], name)
        self.assertEqual(fixture.placement is None, trace.placement is None, name)
        if fixture.placement is not None:
            for field in ("success", "released", "on_table", "stationary"):
                self.assertEqual(getattr(fixture.placement, field), getattr(trace.placement, field),
                                 f"{name}: placement.{field} differs")

    def test_record_trace_leaves_the_episode_unchanged(self):
        trace = parity.record_trace("two_object_sort", seed=0, sim_factory=sim_factory_for("pybullet"))
        self.assertEqual(trace.outcome.as_task_outcome(trace.actions), evaluate_scenario("two_object_sort", seed=0))
        self.assertEqual(trace.environment["physics_engine"], "Bullet")
        self.assertEqual(len(trace.captures), 1)
        self.assertEqual(trace.captures[0].primary.shape, (240, 320, 3))
        self.assertEqual(len(trace.captures[0].auxiliary), 1)

    def test_every_fixture_re_records_on_pybullet_within_tolerance(self):
        for name, scenario, seed in self.fixtures():
            with self.subTest(fixture=name):
                fixture = parity.read_trace(FIXTURE_DIR / name)
                trace = parity.record_trace(scenario, seed=seed, sim_factory=sim_factory_for("pybullet"))
                self._assert_agreement(name, fixture, trace, parity.compare_traces(fixture, trace))

    def test_every_fixture_replays_on_pybullet_within_tolerance(self):
        for name, _scenario, _seed in self.fixtures():
            with self.subTest(fixture=name):
                fixture = parity.read_trace(FIXTURE_DIR / name)
                replayed = parity.replay_trace(fixture, sim_factory=sim_factory_for("pybullet"))
                self._assert_agreement(name, fixture, replayed, parity.compare_traces(fixture, replayed))


if __name__ == "__main__":
    unittest.main()
