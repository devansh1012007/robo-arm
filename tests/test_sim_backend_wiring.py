"""Simulator-backend wiring through the real entry points (no Coppelia app, no ZeroMQ).

``ROBOARM_SIM_BACKEND``, ``--sim-backend``, and ``sim_backend=`` select the
simulator for the harness, the scripted evaluators, and the benchmark runners
without changing the PyBullet default path: that path still builds the real
``TableSim`` through the late-bound ``backends.default_sim_factory``, so
``patch.object(harness.TableSim, "from_scenario")`` keeps intercepting it.
The optional CoppeliaSim backend is imported only when selected; this suite
has neither the backend's ZeroMQ client nor a running app, so the Coppelia
branch is exercised through a stub module injected into ``sys.modules``.
"""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks import evaluation as benchmark_evaluation
from benchmarks import live_evaluation as benchmark_live
from benchmarks.evaluation import EvaluationReport, evaluate_matrix
from roboarm import backends, cli, harness, settings
from roboarm.backends import default_sim_factory, resolve_sim_backend, sim_factory_for, simulator_metadata
from roboarm.evaluation import evaluate_scenario, run_catalog
from roboarm.run_logging import NULL_LOGGER, NullRunLogger, RunLogger, create_run_logger
from roboarm.run_logging import session
from roboarm.scenarios import make_scenario
from roboarm.settings import (
    COPPELIA_HOST_ENV,
    COPPELIA_PORT_ENV,
    SIM_BACKENDS,
    SIM_BACKEND_ENV,
    CoppeliaSettings,
)
from roboarm.types import Action, ActionResult
from roboarm.verification import PlacementVerification

_SCENE = make_scenario("two_object_sort")
_DONE = (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),)
_VERIFIED = PlacementVerification(True, True, True, True, True, 0.0, "placement verified")
try:
    _CLIENT_VERSION = metadata.version(settings.COPPELIA_CLIENT_PACKAGE)
except metadata.PackageNotFoundError:
    _CLIENT_VERSION = None
_PYBULLET_VERSION = metadata.version("pybullet")
_REPOSITORY = Path(__file__).resolve().parents[1]
_SIMULATOR_VARIABLES = (SIM_BACKEND_ENV, COPPELIA_HOST_ENV, COPPELIA_PORT_ENV, "ROBOARM_COPPELIA_ENGINE")


@contextmanager
def simulator_env(**env):
    """Simulator variables cleared, no ``.env`` consulted, then ``env`` applied."""
    with patch.dict(os.environ), patch.object(settings, "load_local_env"):
        for name in _SIMULATOR_VARIABLES:
            os.environ.pop(name, None)
        os.environ.update(env)
        yield


def coppelia_stub_module(record, *, sim_for):
    """``roboarm.coppelia_sim`` stand-in whose ``from_scenario`` records its keyword arguments.

    The simulator it returns (from ``sim_for(scene, engine)``) declares the
    metadata the real backend will: ``backend``, ``physics_engine``, and a
    ``simulator_version`` only a connected app can know.
    """
    stub = ModuleType("roboarm.coppelia_sim")

    class CoppeliaTableSim:
        backend = "coppeliasim"

        @classmethod
        def from_scenario(cls, scene, *, gui=False, host, port, engine):
            record.append({"scene": scene, "gui": gui, "host": host, "port": port, "engine": engine})
            sim = sim_for(scene, engine)
            sim.backend, sim.physics_engine, sim.simulator_version = "coppeliasim", engine, "4.10.0-rev0"
            return sim

    stub.CoppeliaTableSim = CoppeliaTableSim
    return stub


def harness_fake_sim():
    """The minimum ``run_episode`` touches before a patched done-claim verifies."""
    target = SimpleNamespace(object_id=_SCENE.target_id, body_id=5)
    return SimpleNamespace(
        objects=(target,), held=None, _grasp_constraint=None,
        capture=Mock(return_value=object()), execute=Mock(), close=Mock(),
        verify_placement=Mock(return_value=_VERIFIED),
    )


@contextmanager
def done_episode(sim):
    """Patch the model/perception layers so the first turn issues a verified done-claim."""
    observation = SimpleNamespace(
        frame=SimpleNamespace(frame_id=1),
        objects=(SimpleNamespace(color="blue", segmentation_id=5, x_cm=20.0, y_cm=20.0, height_cm=5.0),),
    )
    # The default PyBullet path is intercepted through the class-level patch
    # the whole suite relies on (the stub/custom-factory paths never reach it).
    with patch.object(harness.TableSim, "from_scenario", return_value=sim), \
            patch.object(harness, "perceive", return_value=observation), \
            patch.object(harness, "choose_actions", return_value=_DONE), \
            patch.object(harness, "verify_placement", return_value=_VERIFIED) as verify, \
            redirect_stdout(io.StringIO()) as out:
        yield SimpleNamespace(verify=verify, stdout=out)


def scripted_fake_sim(scene, engine=None):
    """A simulator the scripted baseline drives to a verified placement through a ``p`` shim."""
    from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M

    target = SimpleNamespace(object_id=scene.target_id, body_id=5)
    at_goal = (WORKSPACE_ORIGIN_M[0] + scene.goal_xy_cm[0] / 100,
               WORKSPACE_ORIGIN_M[1] + scene.goal_xy_cm[1] / 100, 0.0)
    sim = SimpleNamespace(
        objects=(target,), held=None, _grasp_constraint=None, client="stub-client", table_z=TABLE_Z_M,
        capture=Mock(return_value=object()), close=Mock(),
        p=SimpleNamespace(
            stepSimulation=Mock(),
            getBasePositionAndOrientation=Mock(return_value=(at_goal, (0.0, 0.0, 0.0, 1.0))),
            getBaseVelocity=Mock(return_value=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
            getAABB=Mock(return_value=((0.0, 0.0, TABLE_Z_M), (0.0, 0.0, TABLE_Z_M))),
        ),
    )

    def execute(action):
        if action.kind == "gripper":
            sim.held = target if action.state == "closed" else None
        return ActionResult(True, "accepted")

    sim.execute = Mock(side_effect=execute)
    return sim


@contextmanager
def scripted_perception():
    from roboarm.types import ObjectEstimate

    estimate = ObjectEstimate("body-5", "blue", 28.0, 18.0, 5.0, 5.0, 1.0, True, 5)
    with patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(estimate,))):
        yield


@contextmanager
def manifest_writes(directory):
    """Count how often ``manifest.json`` was written under ``directory``."""
    original = session._write_json

    def counting(path, value):
        original(path, value)
        if path.name == "manifest.json":
            counting.manifests.append(path)

    counting.manifests = []
    with patch.object(session, "_write_json", side_effect=counting):
        yield counting.manifests


class SimFactoryTests(unittest.TestCase):
    def test_pybullet_factory_is_the_late_bound_default(self):
        self.assertIs(sim_factory_for("pybullet"), default_sim_factory)
        sim = object()
        with patch("roboarm.backends.TableSim.from_scenario", return_value=sim) as factory:
            self.assertIs(sim_factory_for("pybullet")(_SCENE, gui=True), sim)
        factory.assert_called_once_with(_SCENE, gui=True)
        self.assertEqual(resolve_sim_backend("coppeliasim"), "coppeliasim")

    def test_coppeliasim_branch_imports_lazily_and_passes_explicit_settings(self):
        record = []
        stub = coppelia_stub_module(record, sim_for=lambda scene, engine: harness_fake_sim())
        with patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}):
            factory = sim_factory_for("coppeliasim", CoppeliaSettings(host="10.0.0.5", port=23001, engine="Bullet"))
            built = factory(_SCENE, gui=True)
        self.assertEqual(record, [{"scene": _SCENE, "gui": True, "host": "10.0.0.5", "port": 23001, "engine": "Bullet"}])
        self.assertEqual((built.backend, built.physics_engine), ("coppeliasim", "Bullet"))

    def test_coppeliasim_branch_resolves_the_environment_when_no_settings_are_given(self):
        record = []
        stub = coppelia_stub_module(record, sim_for=lambda scene, engine: harness_fake_sim())
        env = {COPPELIA_HOST_ENV: "127.0.0.2", COPPELIA_PORT_ENV: "24000", "ROBOARM_COPPELIA_ENGINE": "ODE"}
        with simulator_env(**env), patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}):
            sim_factory_for("coppeliasim")(_SCENE)
        self.assertEqual(record, [{"scene": _SCENE, "gui": False, "host": "127.0.0.2", "port": 24000, "engine": "ODE"}])

    def test_optional_backend_is_imported_only_when_selected(self):
        # ``None`` in sys.modules makes ``import roboarm.coppelia_sim`` raise
        # ImportError, whichever tree this runs on (with or without the module).
        with patch.dict(sys.modules, {"roboarm.coppelia_sim": None}):
            sim_factory_for("pybullet")
            simulator_metadata("pybullet")
            self.assertNotIn("zmq", sys.modules)
            with self.assertRaisesRegex(ImportError, "roboarm.coppelia_sim"):
                sim_factory_for("coppeliasim")

    def test_unknown_backend_is_rejected_before_anything_is_built(self):
        rejected = f"unknown simulator backend {{name!r}}; expected one of {SIM_BACKENDS}"
        for name in ("vortex", "", "PyBullet"):
            with self.subTest(backend=name), self.assertRaisesRegex(
                    ValueError, re.escape(rejected.format(name=name))):
                sim_factory_for(name)
                simulator_metadata(name)
        with simulator_env(**{SIM_BACKEND_ENV: "vortex"}), self.assertRaisesRegex(
                ValueError, re.escape(f"{SIM_BACKEND_ENV} must be one of {SIM_BACKENDS}, got 'vortex'")):
            resolve_sim_backend(None)

    def test_simulator_metadata_records_the_version_dimension(self):
        self.assertEqual(simulator_metadata("pybullet"), {
            "sim_backend": "pybullet", "simulator_version": _PYBULLET_VERSION,
            "physics_engine": "Bullet", "remote_api_version": _CLIENT_VERSION,
        })
        with simulator_env():
            self.assertEqual(simulator_metadata("coppeliasim"), {
                "sim_backend": "coppeliasim", "simulator_version": None,
                "physics_engine": "MuJoCo", "remote_api_version": _CLIENT_VERSION,
            })
        self.assertEqual(tuple(simulator_metadata("pybullet")), backends.SIMULATOR_METADATA_KEYS)

    def test_label_comes_from_the_simulator_with_pybullet_defaults(self):
        self.assertEqual(harness._simulator_label(SimpleNamespace()), "pybullet/Bullet")
        self.assertEqual(harness._simulator_label(Mock()), "pybullet/Bullet")
        self.assertEqual(harness._simulator_label(
            SimpleNamespace(backend="coppeliasim", physics_engine="MuJoCo")), "coppeliasim/MuJoCo")


class HarnessWiringTests(unittest.TestCase):
    def test_explicit_pybullet_backend_keeps_the_patched_from_scenario_path(self):
        sim = harness_fake_sim()
        with tempfile.TemporaryDirectory() as tempdir, done_episode(sim) as episode:
            directory = Path(tempdir) / "run"
            result = harness.run_episode("pick blue", max_turns=1, artifact_dir=directory, sim_backend="pybullet")
            self.assertIs(result, _VERIFIED)
            # The class-level patch still intercepts the default factory.
            with patch.object(harness.TableSim, "from_scenario", return_value=sim) as factory:
                self.assertIs(default_sim_factory(_SCENE), sim)
                factory.assert_called_once_with(_SCENE, gui=False)
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            markdown = (directory / "summary.md").read_text(encoding="utf-8")
        self.assertEqual((manifest["sim_backend"], manifest["physics_engine"], manifest["simulator_version"]),
                         ("pybullet", "Bullet", _PYBULLET_VERSION))
        self.assertEqual(manifest["pybullet_version"], _PYBULLET_VERSION)
        self.assertIn("remote_api_version", manifest)
        for key in backends.SIMULATOR_METADATA_KEYS:
            self.assertEqual(summary[key], manifest[key])
        self.assertIn("Simulation: pybullet/Bullet DIRECT", episode.stdout.getvalue())
        self.assertIn("- Simulator: `pybullet` version=", markdown)
        episode.verify.assert_called_once()

    def test_environment_selects_the_optional_backend_end_to_end(self):
        record = []
        stub = coppelia_stub_module(record, sim_for=lambda scene, engine: harness_fake_sim())
        built = []
        original = stub.CoppeliaTableSim.from_scenario

        def spying(scene, **kwargs):
            sim = original(scene, **kwargs)
            built.append(sim)
            return sim

        stub.CoppeliaTableSim.from_scenario = spying
        with simulator_env(**{SIM_BACKEND_ENV: "coppeliasim", "ROBOARM_COPPELIA_ENGINE": "Bullet"}), \
                patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}), \
                tempfile.TemporaryDirectory() as tempdir, done_episode(None) as episode:
            directory = Path(tempdir) / "run"
            result = harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertIs(result, _VERIFIED)
        self.assertEqual(record, [{"scene": _SCENE, "gui": False, "host": "127.0.0.1", "port": 23000, "engine": "Bullet"}])
        built[0].close.assert_called_once()
        # Completed from the constructed simulator: engine from the backend,
        # app version only it can know, backend name as resolved.
        self.assertEqual((manifest["sim_backend"], manifest["physics_engine"], manifest["simulator_version"]),
                         ("coppeliasim", "Bullet", "4.10.0-rev0"))
        self.assertIn("Simulation: coppeliasim/Bullet DIRECT", episode.stdout.getvalue())

    def test_custom_factory_wins_and_its_reported_backend_corrects_the_manifest(self):
        sim = harness_fake_sim()
        sim.backend, sim.physics_engine, sim.simulator_version = "coppeliasim", "MuJoCo", "4.10.0-rev0"
        with tempfile.TemporaryDirectory() as tempdir, done_episode(sim) as episode, \
                manifest_writes(Path(tempdir)) as manifests:
            directory = Path(tempdir) / "run"
            harness.run_episode("pick blue", max_turns=1, artifact_dir=directory,
                                sim_factory=lambda scene, *, gui=False: sim)
            on_disk = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        # Pre-construction guess (PyBullet) is rewritten once from the simulator.
        self.assertEqual((on_disk["sim_backend"], on_disk["physics_engine"], on_disk["simulator_version"]),
                         ("coppeliasim", "MuJoCo", "4.10.0-rev0"))
        self.assertEqual([path.name for path in manifests], ["manifest.json"] * 2)
        self.assertIn("Simulation: coppeliasim/MuJoCo DIRECT", episode.stdout.getvalue())

    def test_pybullet_default_path_writes_the_manifest_once(self):
        sim = harness_fake_sim()
        with tempfile.TemporaryDirectory() as tempdir, done_episode(sim), \
                manifest_writes(Path(tempdir)) as manifests:
            harness.run_episode("pick blue", max_turns=1, artifact_dir=Path(tempdir) / "run")
        self.assertEqual([path.name for path in manifests], ["manifest.json"])

    def test_unknown_environment_backend_fails_before_any_simulator_or_artifact(self):
        with simulator_env(**{SIM_BACKEND_ENV: "vortex"}):
            with patch.object(harness.TableSim, "from_scenario") as factory, \
                    tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                with self.assertRaisesRegex(
                        ValueError, re.escape(f"{SIM_BACKEND_ENV} must be one of {SIM_BACKENDS}, got 'vortex'")):
                    harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
                factory.assert_not_called()
                self.assertFalse(directory.exists())

    def test_text_only_model_is_rejected_before_the_backend_is_resolved(self):
        with patch.object(harness, "resolve_sim_backend") as resolve, \
                patch.object(harness.TableSim, "from_scenario") as factory:
            with self.assertRaisesRegex(ValueError, "text-only"):
                harness.run_episode("pick blue", model_supports_image=False, sim_backend="coppeliasim")
            resolve.assert_not_called()
            factory.assert_not_called()

    def test_logger_without_record_simulator_keeps_working(self):
        legacy = SimpleNamespace(
            is_enabled=True, directory=None,
            log_observation=Mock(return_value={}), log_model_call=Mock(return_value={}),
            log_action_result=Mock(), log_verification=Mock(), finish=Mock(), close=Mock(),
        )
        sim = harness_fake_sim()
        with done_episode(sim) as episode:
            result = harness.run_episode("pick blue", max_turns=1, run_logger=legacy)
        self.assertIs(result, _VERIFIED)
        self.assertTrue(legacy.finish.called, episode.stdout.getvalue())
        self.assertEqual(legacy.finish.call_args.kwargs["success"], True)

    def test_harness_main_threads_the_flag(self):
        with patch.object(harness, "run_episode", return_value=_VERIFIED) as run, \
                patch("sys.argv", ["prog", "--no-run-logging", "--sim-backend", "coppeliasim"]), \
                redirect_stdout(io.StringIO()) as out:
            harness.main()
        self.assertEqual(run.call_args.kwargs["sim_backend"], "coppeliasim")
        self.assertIn("success=True", out.getvalue())


class ScriptedEvaluatorWiringTests(unittest.TestCase):
    def test_explicit_pybullet_backend_equals_the_default_path(self):
        built, original = [], harness.TableSim.from_scenario

        def spy(scene, *, gui=False):
            sim = original(scene, gui=gui)
            built.append(sim)
            return sim

        with simulator_env(), patch.object(harness.TableSim, "from_scenario", side_effect=spy):
            default = evaluate_scenario("two_object_sort")
            explicit = evaluate_scenario("two_object_sort", sim_backend="pybullet")
        self.assertEqual(len(built), 2)
        self.assertTrue(all(isinstance(sim, harness.TableSim) for sim in built))
        self.assertEqual(explicit, default)
        self.assertTrue(default.success, default.detail)

    def test_sim_backend_selects_the_optional_backend_for_scripted_runs(self):
        record = []
        stub = coppelia_stub_module(record, sim_for=scripted_fake_sim)
        with simulator_env(**{COPPELIA_PORT_ENV: "24500"}), patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}), \
                scripted_perception():
            outcome = evaluate_scenario("two_object_sort", sim_backend="coppeliasim")
            outcomes = run_catalog(max_tasks=1, sim_backend="coppeliasim")
            report = evaluate_matrix(("two_object_sort",), (0,), sim_backend="coppeliasim")
        self.assertEqual([entry["port"] for entry in record], [24500] * 3)
        self.assertEqual([entry["engine"] for entry in record], ["MuJoCo"] * 3)
        self.assertTrue(outcome.success, outcome.detail)
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(report.environment["sim_backend"], "coppeliasim")
        self.assertEqual(report.environment["physics_engine"], "MuJoCo")

    def test_explicit_sim_factory_wins_over_sim_backend(self):
        record = []
        factory = lambda scene, *, gui=False: record.append(scene) or scripted_fake_sim(scene)
        with scripted_perception():
            evaluate_scenario("two_object_sort", sim_factory=factory, sim_backend="coppeliasim")
        self.assertEqual(record, [_SCENE])

    def test_environment_selects_the_backend_for_scripted_runs(self):
        record = []
        stub = coppelia_stub_module(record, sim_for=scripted_fake_sim)
        with simulator_env(**{SIM_BACKEND_ENV: "coppeliasim"}), \
                patch.dict(sys.modules, {"roboarm.coppelia_sim": stub}), scripted_perception():
            report = evaluate_matrix(("two_object_sort",), (0,))
        self.assertEqual(len(record), 1)
        self.assertEqual(report.environment["sim_backend"], "coppeliasim")

    def test_evaluate_matrix_environment_carries_the_version_dimension(self):
        with simulator_env():
            report = evaluate_matrix(("two_object_sort",), (0,))
        self.assertEqual(set(report.environment),
                         {"sim_backend", "simulator_version", "physics_engine", "remote_api_version",
                          "python", "numpy", "pybullet"})
        self.assertEqual((report.environment["sim_backend"], report.environment["pybullet"],
                          report.environment["numpy"]), ("pybullet", _PYBULLET_VERSION, __import__("numpy").__version__))
        serialized = json.loads(json.dumps(asdict(report)))
        self.assertEqual(serialized["environment"], report.environment)

    def test_hand_built_reports_default_to_independent_empty_environments(self):
        fields = dict(scenarios=("two_object_sort",), seeds=(0,), episodes=(), tasks=(),
                      episode_count=0, success_count=0, failure_count=0, success_rate=0.0)
        first, second = EvaluationReport(**fields), EvaluationReport(**fields)
        self.assertEqual(first.environment, {})
        first.environment["sim_backend"] = "pybullet"
        self.assertEqual(second.environment, {})

    def test_unknown_backend_is_rejected_before_any_episode_runs(self):
        with patch("benchmarks.evaluation.evaluate_scenario") as episode:
            with self.assertRaisesRegex(ValueError, "unknown simulator backend 'vortex'"):
                evaluate_matrix(("two_object_sort",), (0,), sim_backend="vortex")
        episode.assert_not_called()


class LiveMatrixWiringTests(unittest.TestCase):
    def _matrix(self, tempdir, **kwargs):
        return benchmark_live.run_live_matrix(
            models=("vision",), scenarios=("two_object_sort",), seeds=(4,),
            artifact_root=tempdir, task_factory=lambda scenario, seed: "pick blue",
            modality_by_model={"vision": "rgb+sensor_summary"}, **kwargs)

    def test_default_runner_forwards_the_resolved_backend(self):
        with patch("roboarm.harness.run_episode", return_value=_VERIFIED) as run, \
                tempfile.TemporaryDirectory() as tempdir:
            report = self._matrix(tempdir)
            manifest = json.loads((Path(report.episodes[0].artifact_dir) / "manifest.json").read_text())
        self.assertEqual(run.call_args.kwargs["sim_backend"], "pybullet")
        self.assertEqual((manifest["sim_backend"], manifest["physics_engine"]), ("pybullet", "Bullet"))
        self.assertIn("remote_api_version", manifest)
        self.assertEqual(manifest["versions"]["python"], __import__("platform").python_version())

    def test_sim_backend_is_recorded_and_forwarded_to_custom_runners(self):
        calls = []

        def runner(**kwargs):
            calls.append(kwargs)
            return {"success": True}

        with simulator_env(**{"ROBOARM_COPPELIA_ENGINE": "Bullet"}), tempfile.TemporaryDirectory() as tempdir:
            report = self._matrix(tempdir, episode_runner=runner, sim_backend="coppeliasim")
            manifest = json.loads((Path(report.episodes[0].artifact_dir) / "manifest.json").read_text())
        self.assertEqual([call["sim_backend"] for call in calls], ["coppeliasim"])
        self.assertEqual((manifest["sim_backend"], manifest["physics_engine"]), ("coppeliasim", "Bullet"))

    def test_unknown_backend_is_rejected_before_any_artifact_is_written(self):
        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaisesRegex(ValueError, "unknown simulator backend 'vortex'"):
                self._matrix(tempdir, episode_runner=lambda **kw: {"success": True}, sim_backend="vortex")
            self.assertEqual(list(Path(tempdir).iterdir()), [])


class CliWiringTests(unittest.TestCase):
    def test_run_threads_sim_backend_into_both_paths(self):
        outcome = SimpleNamespace(scenario="two_object_sort", seed=0, success=True, grasped=True,
                                  distance_cm=1.0, detail="ok")
        with patch.object(cli, "run_episode", return_value=_VERIFIED) as run, redirect_stdout(io.StringIO()):
            cli.run("pick blue", model=True, disable_run_artifacts=True, sim_backend="coppeliasim")
        self.assertEqual(run.call_args.kwargs["sim_backend"], "coppeliasim")
        with patch.object(cli, "evaluate_scenario", return_value=outcome) as scripted, redirect_stdout(io.StringIO()):
            cli.run("pick blue", sim_backend="pybullet")
        self.assertEqual(scripted.call_args.kwargs["sim_backend"], "pybullet")

    def test_cli_main_passes_the_flag_to_the_catalog(self):
        with patch.object(cli, "run_catalog", return_value=[]) as catalog, \
                patch("sys.argv", ["prog", "--evaluate-catalog", "--max-tasks", "1", "--sim-backend", "pybullet"]), \
                redirect_stdout(io.StringIO()):
            cli.main()
        self.assertEqual(catalog.call_args.kwargs["sim_backend"], "pybullet")

    def test_benchmark_mains_pass_the_flag(self):
        with patch.object(benchmark_evaluation, "evaluate_matrix", return_value=EvaluationReport(
                scenarios=(), seeds=(), episodes=(), tasks=(), episode_count=0, success_count=0,
                failure_count=0, success_rate=0.0)) as matrix, \
                patch("sys.argv", ["prog", "--sim-backend", "coppeliasim"]), redirect_stdout(io.StringIO()):
            benchmark_evaluation.main()
        self.assertEqual(matrix.call_args.kwargs["sim_backend"], "coppeliasim")
        with patch.object(benchmark_live, "run_live_matrix", return_value=Mock(
                run_id="run", episodes=(), success_rate_by_model={}, metrics_by_model_scenario={})) as live, \
                patch("benchmarks.model_catalog.discover_free_models", return_value=()), \
                patch.object(sys, "argv", ["prog", "--model", "muse-ember-1.1", "--sim-backend", "coppeliasim"]), \
                redirect_stdout(io.StringIO()):
            benchmark_live.main()
        self.assertEqual(live.call_args.kwargs["sim_backend"], "coppeliasim")


class RunLoggerSimulatorMetadataTests(unittest.TestCase):
    def _logger(self, tempdir, name="run", **kwargs):
        return create_run_logger(Path(tempdir) / name, task="pick blue", model_id="patched-model", **kwargs)

    def test_manifest_defaults_for_pybullet(self):
        with tempfile.TemporaryDirectory() as tempdir:
            logger = self._logger(tempdir)
            manifest = logger.manifest
        self.assertEqual((manifest["sim_backend"], manifest["physics_engine"]), ("pybullet", "Bullet"))
        self.assertEqual(manifest["simulator_version"], manifest["pybullet_version"])
        self.assertIn("remote_api_version", manifest)

    def test_manifest_defaults_for_another_backend_and_caller_keys_win(self):
        with tempfile.TemporaryDirectory() as tempdir:
            unknown = self._logger(tempdir, "unknown", sim_backend="coppeliasim").manifest
            supplied = RunLogger(Path(tempdir) / "supplied", {
                "task": "pick blue", "sim_backend": "coppeliasim", "simulator_version": "4.10.0-rev0",
                "physics_engine": "Bullet", "remote_api_version": "2.0.4",
            }).manifest
            bare = RunLogger(Path(tempdir) / "bare", {"task": "pick blue"}).manifest
        self.assertEqual((unknown["sim_backend"], unknown["simulator_version"], unknown["physics_engine"]),
                         ("coppeliasim", None, None))
        self.assertEqual((supplied["simulator_version"], supplied["physics_engine"], supplied["remote_api_version"]),
                         ("4.10.0-rev0", "Bullet", "2.0.4"))
        self.assertEqual(bare["sim_backend"], "pybullet")

    def test_record_simulator_completes_the_manifest_and_summary(self):
        with tempfile.TemporaryDirectory() as tempdir, manifest_writes(Path(tempdir)) as manifests:
            logger = self._logger(tempdir, sim_backend="coppeliasim")
            updates = logger.record_simulator(SimpleNamespace(
                backend="coppeliasim", physics_engine="MuJoCo", simulator_version="4.10.0-rev0", close=Mock()))
            summary = logger.finish(success=True, outcome_kind="verified_success")
            on_disk = json.loads((Path(tempdir) / "run" / "manifest.json").read_text())
            markdown = (Path(tempdir) / "run" / "summary.md").read_text()
        # ``sim_backend`` was already right at creation; only the two keys the
        # backend alone knows are completed.
        self.assertEqual(updates, {"physics_engine": "MuJoCo", "simulator_version": "4.10.0-rev0"})
        self.assertEqual(on_disk, logger.manifest)
        self.assertEqual([path.name for path in manifests], ["manifest.json"] * 2)
        for key in backends.SIMULATOR_METADATA_KEYS:
            self.assertEqual(summary[key], logger.manifest[key])
        self.assertIn("- Simulator: `coppeliasim` version=4.10.0-rev0 engine=MuJoCo", markdown)

    def test_record_simulator_ignores_mock_and_pybullet_sims_and_writes_once(self):
        with tempfile.TemporaryDirectory() as tempdir, manifest_writes(Path(tempdir)) as manifests:
            logger = self._logger(tempdir)
            self.assertEqual(logger.record_simulator(Mock()), {})
            self.assertEqual(logger.record_simulator(SimpleNamespace()), {})
            self.assertEqual(logger.record_simulator(SimpleNamespace(physics_engine="", simulator_version=None)), {})
        self.assertEqual([path.name for path in manifests], ["manifest.json"])
        self.assertEqual(NULL_LOGGER.record_simulator(Mock()), {})
        self.assertEqual(NullRunLogger().record_simulator(Mock()), {})


class LazyImportTests(unittest.TestCase):
    def test_entry_points_import_without_the_optional_backend_or_its_client(self):
        script = (
            "import sys\n"
            "import roboarm.cli, roboarm.harness, benchmarks.evaluation, benchmarks.live_evaluation\n"
            "assert 'roboarm.coppelia_sim' not in sys.modules, 'optional backend imported eagerly'\n"
            "assert not [m for m in sys.modules if m == 'zmq' or m.startswith('zmq.')], 'zmq imported eagerly'\n"
            "assert 'coppeliasim_zmqremoteapi_client' not in sys.modules\n"
            "print('lazy-import-ok')\n"
        )
        completed = subprocess.run([sys.executable, "-c", script], cwd=_REPOSITORY, env={
            "PYTHONPATH": str(_REPOSITORY), "PYTHONUTF8": "1"}, capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("lazy-import-ok", completed.stdout)


if __name__ == "__main__":
    unittest.main()
