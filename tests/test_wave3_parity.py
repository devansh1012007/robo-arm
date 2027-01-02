"""Regression tests for Wave 3 parity validation and comparison hardening."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from roboarm import parity
from roboarm.scenarios import make_scenario
from roboarm.state import ObjectState, SimState
from roboarm.types import Action, ActionResult


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "parity"


def _make_obj(
    object_id: str = "blue-cube",
    *,
    body_id: int = 1,
    position_m: tuple[float, float, float] = (0.5, 0.0, 0.025),
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    held: bool = False,
) -> ObjectState:
    return ObjectState(
        body_id=body_id,
        object_id=object_id,
        color="blue",
        position_m=position_m,
        quaternion_xyzw=quaternion_xyzw,
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        held=held,
    )


def _make_state(
    objects: tuple[ObjectState, ...] | None = None,
    *,
    ee_position_m: tuple[float, float, float] = (0.5, 0.0, 0.2),
    ee_quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    held_id: int | None = None,
) -> SimState:
    if objects is None:
        objects = (_make_obj(),)
    return SimState(
        backend="pybullet",
        physics_engine="bullet",
        sim_time_s=0.0,
        step_count=0,
        joint_positions_rad=(0.0, 0.0),
        finger_positions=(0.0, 0.0),
        ee_position_m=ee_position_m,
        ee_quaternion_xyzw=ee_quaternion_xyzw,
        objects=objects,
        held_id=held_id,
    )


def _make_frame() -> parity.FrameHashes:
    return parity.FrameHashes(shape=(4, 4, 3), rgb="a" * 64, depth_m="b" * 64, segmentation_ids="c" * 64)


def _make_action_record(index: int = 0, state: SimState | None = None, *, kind: str = "open_gripper") -> parity.ActionRecord:
    s = state if state is not None else _make_state()
    return parity.ActionRecord(
        index=index,
        action=Action(kind=kind),
        accepted=True,
        detail="ok",
        held_object_id=None,
        steps=10,
        sim_time_s=0.1,
        wall_time_s=0.01,
        before=s,
        after=s,
    )


def _make_trace(
    *,
    initial: SimState | None = None,
    actions: tuple[parity.ActionRecord, ...] | None = None,
    captures: tuple[parity.CaptureHashes, ...] = (),
    settled: SimState | None = None,
    scenario: str = "two_object_sort",
    seed: int = 0,
    variation_cm: float = 0.0,
    max_actions: int = 6,
) -> parity.Trace:
    state = initial if initial is not None else _make_state()
    acts = actions if actions is not None else (_make_action_record(0, state),)
    outcome = parity.OutcomeRecord(
        scenario=scenario,
        seed=seed,
        target_id="blue-cube",
        success=True,
        grasped=True,
        released=True,
        placed=True,
        terminated=True,
        action_count=len(acts),
        distance_cm=0.5,
        detail="ok",
    )
    return parity.Trace(
        schema_version=parity.TRACE_SCHEMA_VERSION,
        origin="record",
        recorded_at="2027-01-01T00:00:00+00:00",
        scenario=scenario,
        seed=seed,
        variation_cm=variation_cm,
        max_actions=max_actions,
        environment={
            "sim_backend": "pybullet",
            "physics_engine": "bullet",
            "simulator_version": "3.2.5",
            "remote_api_version": None,
            "numpy": "1.0",
            "pybullet": "3.2.5",
        },
        initial=state,
        actions=acts,
        outcome=outcome,
        placement=None,
        settled=settled,
        captures=captures,
    )


class _DummySim:
    def __init__(self, state: SimState, objects: list[SimpleNamespace]):
        self._state = state
        self.objects = objects
        self.held = None
        self.closed = False

    def read_state(self) -> SimState:
        return self._state

    def execute(self, action: Action) -> ActionResult:
        return ActionResult(True, "ok")

    def close(self) -> None:
        self.closed = True


class Wave3ActionAndFallbackTests(unittest.TestCase):
    def _valid_dict(self) -> dict:
        return parity.trace_to_dict(_make_trace(captures=(parity.CaptureHashes(_make_frame(), ()),)))

    def test_action_not_dict_raises_with_context(self):
        data = self._valid_dict()
        data["actions"][0]["action"] = ["open_gripper"]
        with self.assertRaisesRegex(ValueError, r"actions\[0\]\.action"):
            parity.trace_from_dict(data)

    def test_action_missing_kind_raises_with_context(self):
        data = self._valid_dict()
        data["actions"][0]["action"] = {"x_cm": 1.0}
        with self.assertRaisesRegex(ValueError, r"actions\[0\]\.action.*kind"):
            parity.trace_from_dict(data)

    def test_action_bad_coord_and_goal_xy_cm(self):
        for bad_val in (True, math.nan, math.inf, "1.0"):
            with self.subTest(field="x_cm", value=bad_val):
                data = self._valid_dict()
                data["actions"][0]["action"] = {"kind": "move_above", "x_cm": bad_val}
                with self.assertRaisesRegex(ValueError, r"actions\[0\]\.action\.x_cm"):
                    parity.trace_from_dict(data)
        for bad_goal in ([1.0], [1.0, 2.0, 3.0], [True, 2.0], [math.nan, 0.0], "bad"):
            with self.subTest(field="goal_xy_cm", value=bad_goal):
                data = self._valid_dict()
                data["actions"][0]["action"] = {"kind": "place", "goal_xy_cm": bad_goal}
                with self.assertRaisesRegex(ValueError, r"actions\[0\]\.action\.goal_xy_cm"):
                    parity.trace_from_dict(data)

    def test_trace_from_dict_catches_attribute_error(self):
        with patch.object(parity, "_trace_from_validated", side_effect=AttributeError("boom")):
            with self.assertRaisesRegex(ValueError, r"AttributeError: boom"):
                parity.trace_from_dict(self._valid_dict())


class Wave3StrictDeserializationTests(unittest.TestCase):
    def _valid_dict(self) -> dict:
        return parity.trace_to_dict(_make_trace(captures=(parity.CaptureHashes(_make_frame(), ()),)))

    def test_trace_level_numeric_strictness(self):
        for field_name in ("seed", "max_actions"):
            for bad in (True, 1.0, "1", None):
                with self.subTest(field=field_name, value=bad):
                    data = self._valid_dict()
                    data[field_name] = bad
                    with self.assertRaisesRegex(ValueError, f"trace.{field_name}"):
                        parity.trace_from_dict(data)
        for bad in (True, math.nan, math.inf, "0.0", None):
            with self.subTest(field="variation_cm", value=bad):
                data = self._valid_dict()
                data["variation_cm"] = bad
                with self.assertRaisesRegex(ValueError, "trace.variation_cm"):
                    parity.trace_from_dict(data)

    def test_action_record_numeric_strictness(self):
        for field_name in ("index", "steps"):
            for bad in (True, 0.0, "0"):
                with self.subTest(field=field_name, value=bad):
                    data = self._valid_dict()
                    data["actions"][0][field_name] = bad
                    with self.assertRaisesRegex(ValueError, rf"actions\[0\]\.{field_name}"):
                        parity.trace_from_dict(data)
        for bad in (True, math.nan, math.inf, "0.1"):
            with self.subTest(field="sim_time_s", value=bad):
                data = self._valid_dict()
                data["actions"][0]["sim_time_s"] = bad
                with self.assertRaisesRegex(ValueError, r"actions\[0\]\.sim_time_s"):
                    parity.trace_from_dict(data)

    def test_state_and_object_strictness(self):
        for bad in (True, 1.0, "1"):
            data = self._valid_dict()
            data["states"][0]["objects"][0]["body_id"] = bad
            with self.assertRaisesRegex(ValueError, r"states\[0\]\.objects\[0\]\.body_id"):
                parity.trace_from_dict(data)
        for bad in (True, 0.0, "0"):
            data = self._valid_dict()
            data["states"][0]["step_count"] = bad
            with self.assertRaisesRegex(ValueError, r"states\[0\]\.step_count"):
                parity.trace_from_dict(data)
        for bad in (True, 1.0, "1"):
            data = self._valid_dict()
            data["states"][0]["held_id"] = bad
            with self.assertRaisesRegex(ValueError, r"states\[0\]\.held_id"):
                parity.trace_from_dict(data)
        for bad in (True, math.nan, math.inf, "0.0"):
            data = self._valid_dict()
            data["states"][0]["sim_time_s"] = bad
            with self.assertRaisesRegex(ValueError, r"states\[0\]\.sim_time_s"):
                parity.trace_from_dict(data)
        for field_name, bad_seq in (
            ("position_m", [0.5, 0.0]),
            ("quaternion_xyzw", [0.0, 0.0, 1.0]),
            ("linear_velocity", [0.0, math.nan, 0.0]),
            ("angular_velocity", [True, 0.0, 0.0]),
        ):
            with self.subTest(object_field=field_name):
                data = self._valid_dict()
                data["states"][0]["objects"][0][field_name] = bad_seq
                with self.assertRaisesRegex(ValueError, rf"states\[0\]\.objects\[0\]\.{field_name}"):
                    parity.trace_from_dict(data)
        for field_name, bad_seq in (
            ("ee_position_m", [0.5, 0.0]),
            ("ee_quaternion_xyzw", [0.0, 0.0, 0.0]),
            ("joint_positions_rad", [math.inf]),
            ("finger_positions", "bad"),
        ):
            with self.subTest(state_field=field_name):
                data = self._valid_dict()
                data["states"][0][field_name] = bad_seq
                with self.assertRaisesRegex(ValueError, rf"states\[0\]\.{field_name}"):
                    parity.trace_from_dict(data)

    def test_frame_strictness(self):
        for bad_shape in ([4, 4, True], [4, 4.0, 3], [4, "4", 3], "443"):
            with self.subTest(shape=bad_shape):
                data = self._valid_dict()
                data["captures"][0]["primary"]["shape"] = bad_shape
                with self.assertRaisesRegex(ValueError, r"captures\[0\]\.primary\.shape"):
                    parity.trace_from_dict(data)
        for hash_field in ("rgb", "depth_m", "segmentation_ids"):
            with self.subTest(hash_field=hash_field):
                data = self._valid_dict()
                data["captures"][0]["primary"][hash_field] = 123
                with self.assertRaisesRegex(ValueError, rf"captures\[0\]\.primary\.{hash_field}"):
                    parity.trace_from_dict(data)
        data = self._valid_dict()
        data["captures"][0]["auxiliary"] = "bad"
        with self.assertRaisesRegex(ValueError, r"captures\[0\]\.auxiliary"):
            parity.trace_from_dict(data)

    def test_all_committed_fixtures_still_load(self):
        fixtures = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertEqual(len(fixtures), 21)
        for path in fixtures:
            with self.subTest(fixture=path.name):
                trace = parity.read_trace(path)
                self.assertEqual(trace.schema_version, parity.TRACE_SCHEMA_VERSION)


class Wave3ComparisonHardeningTests(unittest.TestCase):
    def test_max_or_nan_propagates_nan_regardless_of_order(self):
        self.assertEqual(parity._max_or_nan([]), 0.0)
        self.assertTrue(math.isnan(parity._max_or_nan([1.0, math.nan])))
        self.assertTrue(math.isnan(parity._max_or_nan([math.nan, 1.0])))
        self.assertEqual(parity._max_or_nan([1.0, 3.0, 2.0]), 3.0)

    def test_compare_state_rejects_non_finite_object_and_ee_positions(self):
        finite_obj = _make_obj("a", body_id=1, position_m=(0.5, 0.0, 0.025))
        nan_obj = _make_obj("b", body_id=2, position_m=(0.5, math.nan, 0.025))
        ref = _make_state(objects=(finite_obj, _make_obj("b", body_id=2, position_m=(0.5, 0.1, 0.025))))
        cand = _make_state(objects=(finite_obj, nan_obj), ee_position_m=(0.5, 0.0, math.inf))
        comp, violations = parity._compare_state("action 0", 0, ref, cand, parity.DEFAULT_TOLERANCES)
        kinds = {v.kind for v in violations}
        self.assertIn("object_xy", kinds)
        self.assertIn("object_z", kinds)
        self.assertIn("ee_position", kinds)
        self.assertTrue(math.isnan(comp.max_object_xy_cm))
        self.assertTrue(math.isnan(comp.max_object_z_cm))
        self.assertTrue(math.isnan(comp.ee_position_cm))
        report = parity.compare_traces(_make_trace(initial=ref), _make_trace(initial=cand))
        self.assertFalse(report.within_tolerance)

    def test_compare_state_emits_object_duplicate_violation(self):
        obj1 = _make_obj("dup", body_id=1, position_m=(0.5, 0.0, 0.025))
        obj2 = _make_obj("dup", body_id=2, position_m=(0.9, 0.9, 0.025))
        ref = _make_state(objects=(obj1, obj2))
        cand = _make_state(objects=(obj1, obj2))
        _comp, violations = parity._compare_state("action 0", 0, ref, cand, parity.DEFAULT_TOLERANCES)
        dup_violations = [v for v in violations if v.kind == "object_duplicate"]
        self.assertEqual(len(dup_violations), 2)
        self.assertTrue(any("reference" in v.message for v in dup_violations))
        self.assertTrue(any("candidate" in v.message for v in dup_violations))


class Wave3ReplayAndReportTests(unittest.TestCase):
    def test_replay_trace_missing_target_raises_runtime_error(self):
        scene = make_scenario("two_object_sort", 0, 0.0)
        trace = _make_trace(scenario=scene.name, seed=0, variation_cm=0.0)
        sim = _DummySim(_make_state(), objects=[SimpleNamespace(object_id="other-object")])
        with self.assertRaisesRegex(RuntimeError, scene.target_id):
            parity.replay_trace(trace, sim_factory=lambda s, gui=False: sim)
        self.assertTrue(sim.closed)

    def test_replay_trace_action_count_above_scripted_reports_accurate_detail(self):
        scene = make_scenario("two_object_sort", 0, 0.0)
        state = _make_state()
        extra_actions = tuple(_make_action_record(i, state) for i in range(parity.SCRIPTED_ACTION_COUNT + 1))
        trace = _make_trace(scenario=scene.name, seed=0, variation_cm=0.0, actions=extra_actions)
        sim = _DummySim(state, objects=[SimpleNamespace(object_id=scene.target_id)])
        replayed = parity.replay_trace(trace, sim_factory=lambda s, gui=False: sim)
        self.assertFalse(replayed.outcome.terminated)
        self.assertIn("unexpected action count", replayed.outcome.detail)
        self.assertNotIn("budget exhausted", replayed.outcome.detail)

    def test_format_report_notes_capture_count_mismatch(self):
        frame = parity.CaptureHashes(_make_frame(), ())
        ref = _make_trace(captures=(frame, frame))
        cand = _make_trace(captures=(frame,))
        report = parity.compare_traces(ref, cand)
        text = parity.format_report(report)
        self.assertIn("capture count mismatch (2 reference / 1 candidate)", text)


if __name__ == "__main__":
    unittest.main()
