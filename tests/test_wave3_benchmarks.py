"""Regression tests for Wave 3 evaluation, benchmarks, adapters, and smoke hardening."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import adapters, coppelia_smoke, evaluation as bench_eval, live_evaluation, smoke
from benchmarks.converted import libero_agentic, simpler_agentic
from roboarm import evaluation as core_eval
from roboarm.settings import CoppeliaSettings


class Wave3EvaluationTests(unittest.TestCase):
    def test_evaluate_scenario_rejects_bool_and_float_max_actions(self):
        for bad in (True, False, 1.5, "2"):
            with self.subTest(max_actions=bad):
                with self.assertRaises(ValueError):
                    core_eval.evaluate_scenario("two_object_sort", max_actions=bad)

    def test_run_catalog_rejects_bool_and_float_max_tasks(self):
        for bad in (True, False, 1.5):
            with self.subTest(max_tasks=bad):
                with self.assertRaises(ValueError):
                    core_eval.run_catalog(max_tasks=bad)

    def test_evaluate_scenario_close_error_does_not_mask_primary_exception(self):
        class BrokenSim:
            objects = (SimpleNamespace(object_id="blue-cube", body_id=1),)
            held = None

            def capture(self):
                raise ValueError("primary episode failure")

            def close(self):
                raise RuntimeError("close failure")

        with self.assertRaisesRegex(ValueError, "primary episode failure"):
            core_eval.evaluate_scenario("two_object_sort", sim_factory=lambda _s, gui=False: BrokenSim())

    def test_evaluate_matrix_custom_factory_not_attributed_to_env_backend(self):
        class StubSim:
            backend = "fake-sim"
            physics_engine = "fake-engine"
            simulator_version = "9.9"

        fake_ep = SimpleNamespace(
            scenario="two_object_sort",
            seed=0,
            success=True,
            failure_reason=None,
            error_cm=0.2,
            actions_executed=1,
            duration_s=0.05,
        )

        def fake_evaluate_scenario(scenario_name, *, sim_factory=None, **kwargs):
            # Invoke the wrapped sim_factory so evaluate_matrix observes live metadata.
            sim_factory(SimpleNamespace(name=scenario_name), gui=False)
            return fake_ep

        with patch.dict(os.environ, {"ROBOARM_SIM_BACKEND": "coppeliasim"}, clear=False),              patch.object(bench_eval, "evaluate_scenario", side_effect=fake_evaluate_scenario):
            report = bench_eval.evaluate_matrix(
                ("two_object_sort",),
                (0,),
                sim_factory=lambda _s, gui=False: StubSim(),
            )
        self.assertEqual(report.environment["sim_backend"], "fake-sim")
        self.assertNotEqual(report.environment["sim_backend"], "coppeliasim")
        self.assertEqual(report.environment["physics_engine"], "fake-engine")
        self.assertEqual(report.environment["simulator_version"], "9.9")

    def test_live_evaluation_rejects_bool_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad_seeds in ((True,), (False,), (1.5,)):
                with self.subTest(seeds=bad_seeds):
                    with self.assertRaises(ValueError):
                        live_evaluation.run_live_matrix(
                            models=("m",),
                            scenarios=("two_object_sort",),
                            seeds=bad_seeds,
                            modality_by_model={"m": live_evaluation.IMAGE_INPUT_MODALITY},
                            artifact_root=tmp,
                            task_factory=lambda _s, _seed: "task",
                            episode_runner=lambda **_kw: {"success": True},
                        )

    def test_adapters_reject_bool_and_np_bool(self):
        transform = adapters.WorkspaceTransform(origin_m=(0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            adapters.gripper_action(True)
        with self.assertRaises(ValueError):
            adapters.gripper_action(np.bool_(False))
        with self.assertRaises(ValueError):
            transform.point((True, 0.0, 0.0))
        with self.assertRaises(ValueError):
            adapters.delta_xyz_action((False, 0.0, 0.0), (10.0, 10.0, 5.0))
        with self.assertRaises(ValueError):
            adapters.absolute_xyz_action((True, 0.0, 0.0), transform)

    def test_smoke_close_error_does_not_mask_primary_exception(self):
        class BrokenSmokeSim:
            def capture(self):
                raise ValueError("smoke boom")

            def close(self):
                raise RuntimeError("smoke close boom")

        with self.assertRaisesRegex(ValueError, "smoke boom"):
            smoke.main(sim_factory=lambda _s, gui=False: BrokenSmokeSim())

    def test_coppelia_smoke_uses_coppelia_settings_when_args_omitted(self):
        captured = {}

        class FakeCoppelia:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def capture(self):
                raise ValueError("stop")

            def close(self):
                raise RuntimeError("close should not mask")

        with patch.dict(
            os.environ,
            {
                "ROBOARM_COPPELIA_HOST": "127.0.0.2",
                "ROBOARM_COPPELIA_PORT": "23009",
                "ROBOARM_COPPELIA_ENGINE": "bullet",
            },
            clear=False,
        ):
            with patch("roboarm.backends.coppelia.CoppeliaTableSim", FakeCoppelia):
                with self.assertRaisesRegex(ValueError, "stop"):
                    coppelia_smoke.main()

        self.assertEqual(captured["host"], "127.0.0.2")
        self.assertEqual(captured["port"], 23009)
        self.assertEqual(captured["engine"], "bullet")

    def test_libero_uses_lowercase_bullet_oracle_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = libero_agentic.run_case(
                libero_agentic.LIBERO_CASES[0].case_id,
                artifact_root=tmp,
                sim_backend="pybullet",
                episode_runner=lambda **_kw: {"success": True},
            )
            golden_path = Path(report.episodes[0].artifact_dir) / "golden.json"
            data = json.loads(golden_path.read_text(encoding="utf-8"))
            self.assertEqual(data["scorer"], "RoboArm independent bullet placement oracle")

    def test_simpler_run_case_rejects_non_image_modality_upfront(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                simpler_agentic.run_case(
                    "google_robot_pick_coke_can",
                    artifact_root=tmp,
                    modality="text-only",
                    episode_runner=lambda **_kw: {"success": True},
                )


    def test_live_evaluation_uses_explicit_coppelia_settings_over_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"ROBOARM_COPPELIA_ENGINE": "bullet"}, clear=False):
                report = live_evaluation.run_live_matrix(
                    models=("m",),
                    scenarios=("two_object_sort",),
                    seeds=(0,),
                    modality_by_model={"m": live_evaluation.IMAGE_INPUT_MODALITY},
                    artifact_root=tmp,
                    task_factory=lambda _s, _seed: "task",
                    sim_backend="coppeliasim",
                    coppelia_settings=CoppeliaSettings(engine="mujoco"),
                    episode_runner=lambda **_kw: {"success": True},
                )
            manifest_path = Path(report.episodes[0].artifact_dir) / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["sim_backend"], "coppeliasim")
            self.assertEqual(manifest["physics_engine"], "mujoco")
            self.assertIsNone(manifest["simulator_version"])

    def test_live_evaluation_reconciles_manifest_from_outcome_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"ROBOARM_COPPELIA_ENGINE": "mujoco"}, clear=False):
                report = live_evaluation.run_live_matrix(
                    models=("m",),
                    scenarios=("two_object_sort",),
                    seeds=(0,),
                    modality_by_model={"m": live_evaluation.IMAGE_INPUT_MODALITY},
                    artifact_root=tmp,
                    task_factory=lambda _s, _seed: "task",
                    sim_backend="coppeliasim",
                    episode_runner=lambda **_kw: {
                        "success": True,
                        "physics_engine": "bullet",
                        "simulator_version": "4.10.0 rev0",
                    },
                )
            manifest_path = Path(report.episodes[0].artifact_dir) / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["physics_engine"], "bullet")
            self.assertEqual(manifest["simulator_version"], "4.10.0 rev0")


if __name__ == "__main__":
    unittest.main()
