"""Default-preserving ``sim_factory`` seam for the scripted evaluators.

The default path must keep building the PyBullet ``TableSim`` through a
call-time lookup, so class-level patches applied after import (the suite's
``patch.object(harness.TableSim, "from_scenario")`` and
``patch("roboarm.evaluation.TableSim.execute")``) still intercept it.  A
caller-supplied ``sim_factory`` must drive ``evaluate_scenario``,
``run_catalog`` and ``evaluate_matrix`` unchanged.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.evaluation import evaluate_matrix
from roboarm import backends, evaluation, harness
from roboarm.backends import default_sim_factory
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.evaluation import evaluate_scenario, run_catalog
from roboarm.scenarios import make_scenario, scenario_names
from roboarm.sim import TableSim
from roboarm.types import ActionResult, ObjectEstimate
from roboarm.verification import PLACEMENT_SETTLE_STEPS

_BODY_ID = 5
_SCENE = make_scenario("two_object_sort")
_ACTION_KINDS = ["move", "move", "gripper", "move", "move", "gripper"]


def _fake_sim(scene):
    """Minimal TableSim stand-in: records calls, accepts every action, and
    reports the target released, at rest, on the table, and at the scenario
    goal through a ``p`` shim.

    The shim serves every physics read the shared placement oracle
    (``roboarm.verification.verify_placement``, reached through
    ``evaluate_placement``) makes of a simulator: settle steps, pose,
    velocity, and AABB, each addressed with the sim's ``client``.
    """
    target = SimpleNamespace(object_id=scene.target_id, body_id=_BODY_ID)
    at_goal = (WORKSPACE_ORIGIN_M[0] + scene.goal_xy_cm[0] / 100,
               WORKSPACE_ORIGIN_M[1] + scene.goal_xy_cm[1] / 100, 0.0)
    sim = SimpleNamespace(
        objects=(target,), held=None, _grasp_constraint=None, client="fake-client",
        table_z=TABLE_Z_M,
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
            sim._grasp_constraint = 1 if action.state == "closed" else None
        return ActionResult(True, "accepted")

    sim.execute = Mock(side_effect=execute)
    return sim


def _recording_factory(record, *, sim_for=_fake_sim):
    """A sim_factory that remembers ``(scene, gui, sim)`` for every build."""
    def factory(scene, *, gui=False):
        sim = sim_for(scene)
        record.append((scene, gui, sim))
        return sim
    return factory


def _perceive_target():
    """Patch ``evaluate_scenario``'s perception to see the fake target."""
    estimate = ObjectEstimate("body-5", "blue", 28.0, 18.0, 5.0, 5.0, 1.0, True, _BODY_ID)
    return patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=(estimate,)))


class SimFactorySeamTests(unittest.TestCase):
    def _assert_placement_reads_went_to(self, sim):
        """The placement oracle's every physics read is addressed to the
        injected sim (its ``p`` and ``client``), never to a PyBullet default."""
        sim.p.getBasePositionAndOrientation.assert_called_once_with(_BODY_ID, physicsClientId="fake-client")
        sim.p.getBaseVelocity.assert_called_once_with(_BODY_ID, physicsClientId="fake-client")
        sim.p.getAABB.assert_called_once_with(_BODY_ID, -1, physicsClientId="fake-client")
        sim.p.stepSimulation.assert_called_with(physicsClientId="fake-client")
        self.assertEqual(sim.p.stepSimulation.call_count, PLACEMENT_SETTLE_STEPS)

    def test_patch_targets_still_name_the_real_tablesim_class(self):
        self.assertIs(backends.TableSim, TableSim)
        self.assertIs(evaluation.TableSim, TableSim)
        self.assertIs(harness.TableSim, TableSim)

    def test_default_sim_factory_is_late_bound(self):
        # Patched after import: only a call-time lookup sees the replacement.
        sim = object()
        with patch("roboarm.backends.TableSim.from_scenario", return_value=sim) as factory:
            self.assertIs(default_sim_factory(_SCENE, gui=True), sim)
        factory.assert_called_once_with(_SCENE, gui=True)

    def test_default_path_builds_the_real_pybullet_tablesim(self):
        # Spy on construction without replacing it.
        built, original = [], TableSim.from_scenario

        def spy(scene, *, gui=False):
            sim = original(scene, gui=gui)
            built.append((scene, gui, sim))
            return sim

        with patch.object(TableSim, "from_scenario", side_effect=spy):
            outcome = evaluate_scenario("two_object_sort")
        self.assertEqual(len(built), 1)
        self.assertEqual((built[0][0], built[0][1]), (_SCENE, False))
        self.assertIsInstance(built[0][2], TableSim)
        self.assertTrue(outcome.success)

    def test_patched_from_scenario_receives_scene_and_gui_and_drives_the_episode(self):
        sim = _fake_sim(_SCENE)
        with patch("roboarm.backends.TableSim.from_scenario", return_value=sim) as factory, \
                _perceive_target() as perceive:
            outcome = evaluate_scenario("two_object_sort", gui=True)
        factory.assert_called_once_with(_SCENE, gui=True)
        perceive.assert_called_once_with(sim.capture.return_value)
        self.assertEqual([call.args[0].kind for call in sim.execute.call_args_list], _ACTION_KINDS)
        self._assert_placement_reads_went_to(sim)
        sim.close.assert_called_once()
        self.assertIsNone(sim.held)
        self.assertTrue(outcome.success)
        self.assertEqual((outcome.grasped, outcome.released, outcome.placed, outcome.terminated),
                         (True, True, True, True))
        self.assertEqual(outcome.action_count, 6)
        self.assertAlmostEqual(outcome.distance_cm, 0.0)

    def test_custom_sim_factory_drives_evaluate_scenario(self):
        record = []
        with _perceive_target() as perceive:
            outcome = evaluate_scenario("two_object_sort", sim_factory=_recording_factory(record))
        (scene, gui, sim), = record
        self.assertEqual((scene, gui), (_SCENE, False))
        perceive.assert_called_once_with(sim.capture.return_value)
        self.assertEqual([call.args[0].kind for call in sim.execute.call_args_list], _ACTION_KINDS)
        self._assert_placement_reads_went_to(sim)
        sim.close.assert_called_once()
        self.assertEqual((outcome.scenario, outcome.seed, outcome.target_id), ("two_object_sort", 0, "blue-cube"))
        self.assertTrue(outcome.success)

    def test_custom_sim_is_closed_when_an_action_is_rejected(self):
        sim = _fake_sim(_SCENE)
        sim.execute.side_effect = None
        sim.execute.return_value = ActionResult(False, "move failed: unreachable")
        with _perceive_target():
            outcome = evaluate_scenario("two_object_sort", sim_factory=lambda scene, *, gui=False: sim)
        sim.execute.assert_called_once()
        sim.close.assert_called_once()
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.detail, "move failed: unreachable")
        self.assertEqual(len(outcome.trace), 1)

    def test_run_catalog_threads_sim_factory(self):
        record = []
        with _perceive_target():
            outcomes = run_catalog(max_tasks=2, sim_factory=_recording_factory(record))
        self.assertEqual([(scene, gui) for scene, gui, _ in record],
                         [(make_scenario(name), False) for name in scenario_names()[:2]])
        self.assertTrue(all(sim.close.call_count == 1 for _, _, sim in record))
        self.assertEqual(len(outcomes), 2)
        self.assertTrue(all(outcome.success for outcome in outcomes))

    def test_evaluate_matrix_threads_sim_factory(self):
        record = []
        with _perceive_target():
            report = evaluate_matrix(("two_object_sort",), (0, 1), sim_factory=_recording_factory(record))
        self.assertEqual([(scene, gui) for scene, gui, _ in record], [(_SCENE, False), (_SCENE, False)])
        self.assertTrue(all(sim.close.call_count == 1 for _, _, sim in record))
        self.assertEqual((report.episode_count, report.success_count, report.failure_count), (2, 2, 0))
        self.assertEqual([episode.seed for episode in report.episodes], [0, 1])


if __name__ == "__main__":
    unittest.main()
