"""Regression tests for Wave 2 parity, live evaluation, and converted benchmark hardening."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks.converted import calvin_agentic, libero_agentic, simpler_agentic
from benchmarks.live_evaluation import _termination_category, run_live_matrix
from roboarm import parity
from roboarm.scenarios import PlacementEvaluation
from roboarm.state import ObjectState, SimState


def _make_state(*, backend: str = "pybullet", physics_engine: str | None = "bullet", held: bool = False) -> SimState:
    obj = ObjectState(
        body_id=1,
        object_id="blue-cube",
        color="blue",
        position_m=(0.5, 0.0, 0.025),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        held=held,
    )
    return SimState(
        backend=backend,
        physics_engine=physics_engine,
        sim_time_s=0.0,
        step_count=0,
        joint_positions_rad=(0.0, 0.0),
        finger_positions=(0.0, 0.0),
        ee_position_m=(0.5, 0.0, 0.2),
        ee_quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        objects=(obj,),
        held_id=1 if held else None,
    )


def _make_trace(*, settled: SimState | None = None, placement: PlacementEvaluation | None = None) -> parity.Trace:
    state = _make_state()
    action = parity.Action(kind="open_gripper")
    record = parity.ActionRecord(
        index=0,
        action=action,
        accepted=True,
        detail="ok",
        held_object_id=None,
        steps=10,
        sim_time_s=0.1,
        wall_time_s=0.01,
        before=state,
        after=state,
    )
    outcome = parity.OutcomeRecord(
        scenario="two_object_sort",
        seed=0,
        target_id="blue-cube",
        success=True,
        grasped=True,
        released=True,
        placed=True,
        terminated=True,
        action_count=1,
        distance_cm=0.5,
        detail="ok",
    )
    return parity.Trace(
        schema_version=parity.TRACE_SCHEMA_VERSION,
        origin="record",
        recorded_at="2027-01-01T00:00:00+00:00",
        scenario="two_object_sort",
        seed=0,
        variation_cm=0.0,
        max_actions=6,
        environment={"sim_backend": "pybullet", "physics_engine": "bullet", "simulator_version": "3.2.5",
                     "remote_api_version": None, "numpy": "1.0", "pybullet": "3.2.5"},
        initial=state,
        actions=(record,),
        outcome=outcome,
        placement=placement,
        settled=settled,
        captures=(),
    )


def _make_placement() -> PlacementEvaluation:
    return PlacementEvaluation(
        object_id="blue-cube",
        target_xy_cm=(54.0, 8.0),
        actual_xy_cm=(54.1, 8.0),
        distance_cm=0.1,
        success=True,
        released=True,
        on_table=True,
        stationary=True,
        level="catalog",
        tolerance_cm=3.0,
    )


class ParityDeserializationHardeningTests(unittest.TestCase):
    def _valid_dict(self) -> dict:
        return parity.trace_to_dict(_make_trace(settled=_make_state(), placement=_make_placement()))

    def test_valid_trace_round_trips(self):
        data = self._valid_dict()
        restored = parity.trace_from_dict(data)
        self.assertEqual(restored.schema_version, parity.TRACE_SCHEMA_VERSION)
        self.assertIsNotNone(restored.settled)
        self.assertIsNotNone(restored.placement)

    def test_schema_version_rejects_bool_and_float(self):
        for bad_version in (True, 1.0, "1", 2):
            with self.subTest(version=bad_version):
                data = self._valid_dict()
                data["schema_version"] = bad_version
                with self.assertRaisesRegex(ValueError, "schema_version"):
                    parity.trace_from_dict(data)

    def test_read_trace_rejects_non_finite_json_constants(self):
        with tempfile.TemporaryDirectory() as tempdir:
            for token in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(token=token):
                    path = Path(tempdir) / f"{token}.json"
                    text = json.dumps(self._valid_dict()).replace("0.1", token, 1)
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        parity.read_trace(path)

    def test_environment_must_be_dict(self):
        data = self._valid_dict()
        data["environment"] = [["sim_backend", "pybullet"]]
        with self.assertRaisesRegex(ValueError, "environment"):
            parity.trace_from_dict(data)

    def test_state_indices_must_be_valid_non_bool_ints(self):
        for field_name in ("settled", "before", "after"):
            for bad_idx in (True, False, 0.0, -1, 99, "0"):
                with self.subTest(field=field_name, bad_idx=bad_idx):
                    data = self._valid_dict()
                    if field_name == "settled":
                        data["settled"] = bad_idx
                    else:
                        data["actions"][0][field_name] = bad_idx
                    with self.assertRaises(ValueError):
                        parity.trace_from_dict(data)

    def test_accepted_and_held_must_be_strict_bool(self):
        for bad_bool in ("false", "true", 0, 1, None):
            with self.subTest(target="accepted", value=bad_bool):
                data = self._valid_dict()
                data["actions"][0]["accepted"] = bad_bool
                with self.assertRaisesRegex(ValueError, "accepted"):
                    parity.trace_from_dict(data)
            with self.subTest(target="held", value=bad_bool):
                data = self._valid_dict()
                data["states"][0]["objects"][0]["held"] = bad_bool
                with self.assertRaisesRegex(ValueError, "held"):
                    parity.trace_from_dict(data)

    def test_outcome_validation(self):
        for field_name in ("success", "grasped", "released", "placed", "terminated"):
            data = self._valid_dict()
            data["outcome"][field_name] = "false"
            with self.assertRaisesRegex(ValueError, field_name):
                parity.trace_from_dict(data)
        for bad_dist in (True, False, math.nan, math.inf, "0.5"):
            data = self._valid_dict()
            data["outcome"]["distance_cm"] = bad_dist
            with self.assertRaisesRegex(ValueError, "distance_cm"):
                parity.trace_from_dict(data)

    def test_placement_validation(self):
        for xy_field in ("target_xy_cm", "actual_xy_cm"):
            for bad_xy in ([1.0], [1.0, 2.0, 3.0], [True, 2.0], [math.nan, 0.0], "bad"):
                with self.subTest(field=xy_field, value=bad_xy):
                    data = self._valid_dict()
                    data["placement"][xy_field] = bad_xy
                    with self.assertRaisesRegex(ValueError, xy_field):
                        parity.trace_from_dict(data)
        for bool_field in ("success", "released", "on_table", "stationary"):
            data = self._valid_dict()
            data["placement"][bool_field] = 1
            with self.assertRaisesRegex(ValueError, bool_field):
                parity.trace_from_dict(data)
        for num_field in ("distance_cm", "tolerance_cm"):
            for bad_num in (True, math.nan, math.inf, "3.0"):
                with self.subTest(field=num_field, value=bad_num):
                    data = self._valid_dict()
                    data["placement"][num_field] = bad_num
                    with self.assertRaisesRegex(ValueError, num_field):
                        parity.trace_from_dict(data)


    def test_states_actions_captures_must_be_sequences(self):
        for key in ("states", "actions", "captures"):
            for bad_value in ("abc", {"a": 1}, 123, None):
                with self.subTest(key=key, value=bad_value):
                    data = self._valid_dict()
                    data[key] = bad_value
                    with self.assertRaisesRegex(ValueError, key):
                        parity.trace_from_dict(data)


class ParityMathAndCompareTests(unittest.TestCase):
    def test_quaternion_angle_large_finite_does_not_overflow(self):
        angle_same = parity._quaternion_angle_deg((1e200, 0.0, 0.0, 0.0), (1e200, 0.0, 0.0, 0.0))
        angle_ortho = parity._quaternion_angle_deg((1e200, 0.0, 0.0, 0.0), (0.0, 1e200, 0.0, 0.0))
        angle_90 = parity._quaternion_angle_deg((1e200, 0.0, 0.0, 0.0), (1e200, 1e200, 0.0, 0.0))
        angle_max = parity._quaternion_angle_deg((1e308,) * 4, (-1e308,) * 4)
        self.assertEqual(angle_same, 0.0)
        self.assertAlmostEqual(angle_ortho, 180.0, places=6)
        self.assertAlmostEqual(angle_90, 90.0, places=6)
        self.assertEqual(angle_max, 0.0)
        self.assertTrue(math.isfinite(angle_ortho))

    def test_compare_traces_flags_asymmetric_settled(self):
        with_settled = _make_trace(settled=_make_state())
        without_settled = _make_trace(settled=None)
        report_a = parity.compare_traces(with_settled, without_settled)
        report_b = parity.compare_traces(without_settled, with_settled)
        for report in (report_a, report_b):
            self.assertFalse(report.within_tolerance)
            self.assertIn("settled_missing", [v.kind for v in report.violations])

    def test_environment_tolerates_unknown_coppelia_engine(self):
        fake_sim = SimpleNamespace(initial=_make_state(backend="coppeliasim", physics_engine="custom-engine"), version=None)
        env = parity._environment(fake_sim)
        self.assertEqual(env["sim_backend"], "coppeliasim")
        self.assertEqual(env["physics_engine"], "custom-engine")


class LiveEvaluationHardeningTests(unittest.TestCase):
    def test_termination_category_precedence(self):
        self.assertEqual(
            _termination_category("invalid action: grasp target failed", False),
            "invalid_model_action",
        )
        self.assertEqual(
            _termination_category("InvalidModelActionError: invalid JSON (http error 500)", False),
            "invalid_model_action",
        )
        self.assertEqual(
            _termination_category("completion claim rejected: object not grasped", False),
            "verification_failure",
        )
        self.assertEqual(
            _termination_category("completion claim rejected: placement timeout", False),
            "verification_failure",
        )
        self.assertEqual(
            _termination_category("HTTP 502 error after max_turns", False),
            "provider_transport_error",
        )
        self.assertEqual(
            _termination_category("connection reset while max_turns exceeded", False),
            "provider_transport_error",
        )
        self.assertEqual(
            _termination_category("timeout waiting for provider (max_turns=12)", False),
            "inference_timeout",
        )
        self.assertEqual(
            _termination_category("model did not complete within 12 turns (per-attempt timeout 30s)", False),
            "action_budget_exhausted",
        )

    def test_run_live_matrix_rejects_bool_max_turns_and_variation_cm(self):
        with tempfile.TemporaryDirectory() as tempdir:
            for bad_turns in (True, False):
                with self.subTest(max_turns=bad_turns):
                    with self.assertRaisesRegex(ValueError, "max_turns"):
                        run_live_matrix(
                            models=("m",), scenarios=("two_object_sort",), seeds=(0,),
                            artifact_root=tempdir,
                            task_factory=lambda _s, _seed: "task",
                            modality_by_model={"m": "rgb+sensor_summary"},
                            max_turns=bad_turns,
                            episode_runner=lambda **_: {"success": True},
                        )
            for bad_var in (True, False, math.nan, math.inf):
                with self.subTest(variation_cm=bad_var):
                    with self.assertRaisesRegex(ValueError, "variation_cm"):
                        run_live_matrix(
                            models=("m",), scenarios=("two_object_sort",), seeds=(0,),
                            artifact_root=tempdir,
                            task_factory=lambda _s, _seed: "task",
                            modality_by_model={"m": "rgb+sensor_summary"},
                            variation_cm=bad_var,
                            episode_runner=lambda **_: {"success": True},
                        )


class ConvertedBenchmarksSimBackendTests(unittest.TestCase):
    def test_calvin_forwards_sim_backend_api_and_cli(self):
        seen = []
        with tempfile.TemporaryDirectory() as tempdir:
            calvin_agentic.run_calvin_agentic_cases(
                model_id="test-model",
                artifact_root=tempdir,
                sim_backend="coppeliasim",
                episode_runner=lambda **kw: (seen.append(kw), {"success": True})[1],
            )
        self.assertEqual(seen[0]["sim_backend"], "coppeliasim")

        run_mock = Mock(return_value=SimpleNamespace(episodes=()))
        with patch("benchmarks.converted.calvin_agentic.run_calvin_agentic_cases", run_mock), \
                patch.object(sys, "argv", ["prog", "--sim-backend", "coppeliasim"]):
            calvin_agentic.main()
        self.assertEqual(run_mock.call_args.kwargs["sim_backend"], "coppeliasim")

    def test_libero_forwards_sim_backend_api_and_cli(self):
        seen = []
        with tempfile.TemporaryDirectory() as tempdir:
            report = libero_agentic.run_case(
                "object_alphabet_soup_basket",
                model_id="test-model",
                artifact_root=tempdir,
                sim_backend="coppeliasim",
                episode_runner=lambda **kw: (seen.append(kw), {"success": True})[1],
            )
            golden = json.loads((Path(report.episodes[0].artifact_dir) / "golden.json").read_text())
        self.assertEqual(seen[0]["sim_backend"], "coppeliasim")
        self.assertNotIn("Bullet", golden["scorer"])
        self.assertIn("coppeliasim", golden["scorer"])

        stdout = io.StringIO()
        run_mock = Mock(return_value=SimpleNamespace(success_rate_by_model={}, episodes=(), run_id="r"))
        with patch("benchmarks.converted.libero_agentic.run_case", run_mock), \
                patch.object(sys, "argv", ["prog", "--sim-backend", "coppeliasim"]), \
                contextlib.redirect_stdout(stdout):
            libero_agentic.main()
        self.assertEqual(run_mock.call_args.kwargs["sim_backend"], "coppeliasim")
        self.assertNotIn("Bullet", stdout.getvalue())

    def test_simpler_forwards_sim_backend_api_and_cli(self):
        seen = []
        with tempfile.TemporaryDirectory() as tempdir:
            simpler_agentic.run_case(
                "google_robot_pick_coke_can",
                model_id="test-model",
                artifact_root=tempdir,
                sim_backend="coppeliasim",
                episode_runner=lambda **kw: (seen.append(kw), {"success": True})[1],
            )
        self.assertEqual(seen[0]["sim_backend"], "coppeliasim")

        stdout = io.StringIO()
        run_mock = Mock(return_value=SimpleNamespace(episodes=(), success_rate_by_model={}))
        with patch("benchmarks.converted.simpler_agentic.run_case", run_mock), \
                patch.object(sys, "argv", ["prog", "--sim-backend", "coppeliasim"]), \
                contextlib.redirect_stdout(stdout):
            simpler_agentic.main()
        self.assertEqual(run_mock.call_args.kwargs["sim_backend"], "coppeliasim")
        self.assertNotIn("Bullet", stdout.getvalue())

    def test_env_sim_backend_respected_when_arg_is_none(self):
        with patch.dict("os.environ", {"ROBOARM_SIM_BACKEND": "coppeliasim"}):
            seen = []
            with tempfile.TemporaryDirectory() as tempdir:
                report = libero_agentic.run_case(
                    "object_alphabet_soup_basket",
                    model_id="test-model",
                    artifact_root=tempdir,
                    sim_backend=None,
                    episode_runner=lambda **kw: (seen.append(kw), {"success": True})[1],
                )
                golden = json.loads((Path(report.episodes[0].artifact_dir) / "golden.json").read_text())
            self.assertEqual(seen[0]["sim_backend"], "coppeliasim")
            self.assertNotIn("Bullet", golden["scorer"])
            self.assertIn("coppeliasim", golden["scorer"])

            libero_stdout = io.StringIO()
            libero_mock = Mock(return_value=SimpleNamespace(success_rate_by_model={}, episodes=(), run_id="r"))
            with patch("benchmarks.converted.libero_agentic.run_case", libero_mock), \
                    patch.object(sys, "argv", ["prog"]), \
                    contextlib.redirect_stdout(libero_stdout):
                libero_agentic.main()
            self.assertIsNone(libero_mock.call_args.kwargs["sim_backend"])
            self.assertNotIn("Bullet", libero_stdout.getvalue())
            self.assertIn("coppeliasim", libero_stdout.getvalue())

            simpler_stdout = io.StringIO()
            simpler_mock = Mock(return_value=SimpleNamespace(episodes=(), success_rate_by_model={}))
            with patch("benchmarks.converted.simpler_agentic.run_case", simpler_mock), \
                    patch.object(sys, "argv", ["prog"]), \
                    contextlib.redirect_stdout(simpler_stdout):
                simpler_agentic.main()
            self.assertIsNone(simpler_mock.call_args.kwargs["sim_backend"])
            self.assertNotIn("Bullet", simpler_stdout.getvalue())
            self.assertIn("coppeliasim", simpler_stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
