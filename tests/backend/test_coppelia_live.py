"""Opt-in tests against a real CoppeliaSim Edu 4.10.0 rev0 application (NOT run in CI).

Enable with ``ROBOARM_COPPELIA_TEST=1`` and a running app whose ZMQ remote API (default
``localhost:23000``) passes a real RGB + depth + coded-handle capture health check; otherwise
every test is skipped with the reason.  Set ``ROBOARM_COPPELIA_PANDA_MODEL`` when the model is
not found through the application path.  Simulation only.
"""
from __future__ import annotations

import os
import unittest

import numpy as np

from roboarm import coppelia_sim as cs
from roboarm.constants import TABLE_Z_M
from roboarm.evaluation import evaluate_scenario
from roboarm.perception import BACKGROUND_SEGMENTATION_ID, perceive
from roboarm.types import Action
from roboarm.verification import verify_placement

HOST = os.environ.get("ROBOARM_COPPELIA_HOST", cs.DEFAULT_HOST)
PORT = int(os.environ.get("ROBOARM_COPPELIA_PORT", str(cs.DEFAULT_PORT)))
SCENARIOS = ("two_object_sort", "four_object_clutter")


def _sim(**kwargs):
    return cs.CoppeliaTableSim(host=HOST, port=PORT, **kwargs)


def _factory(scene, *, gui=False):
    return cs.CoppeliaTableSim(scene.objects, gui=gui, host=HOST, port=PORT)


def _scene_count(probe):
    return len(probe.tree_objects(probe.sim.handle_scene))


def _health_check():
    """Return None when the app passes a real RGB + depth + coded capture, else the reason string."""
    if os.environ.get("ROBOARM_COPPELIA_TEST") != "1":
        return "ROBOARM_COPPELIA_TEST=1 not set (opt-in live CoppeliaSim tests)"
    if not cs.port_open(HOST, PORT):
        return f"no ZMQ remote API listener at {HOST}:{PORT}"
    try:
        sim = _sim()
    except RuntimeError as exc:
        return f"backend construction failed: {exc}"
    try:
        frame = sim.capture()
        depth, seg = frame.depth_m, frame.segmentation_ids
        if frame.rgb.shape != (240, 320, 3) or depth.shape != (240, 320) or seg.shape != (240, 320):
            return "unexpected frame shapes from the app"
        if not np.isfinite(depth).all() or depth.min() <= 0:
            return "depth buffer is not finite metric depth"
        handles = {o.body_id for o in sim.objects}
        decoded = set(int(v) for v in np.unique(seg))
        # The shared application keeps its default scene (floor, lights, cameras), so the floor's
        # handle may fill every non-table pixel and no background pixel needs to be present.
        if not handles <= decoded:
            return f"coded-handle capture did not decode the scene objects: {sorted(decoded)}"
        return None
    except RuntimeError as exc:
        return f"capture health check failed: {exc}"
    finally:
        sim.close()


class CoppeliaLiveTests(unittest.TestCase):
    """Live checks against the shared application; each test builds and closes its own scene."""

    @classmethod
    def setUpClass(cls):
        reason = _health_check()
        if reason is not None:
            raise unittest.SkipTest(reason)

    def test_version_engine_and_frame_contract(self):
        with _sim() as sim:
            version, revision = sim._session.program_version()
            self.assertEqual((version, revision), (41000, 0))   # 4.10.0 rev0
            self.assertEqual(sim.simulator_version, "4.10.0 rev0")
            self.assertEqual((sim.backend, sim.physics_engine), ("coppeliasim", "mujoco"))
            self.assertEqual(sim._session.engine_code(), cs.ENGINES[sim.physics_engine])
            frame = sim.capture()
            self.assertEqual((frame.rgb.dtype, frame.depth_m.dtype, frame.segmentation_ids.dtype),
                             (np.uint8, np.float32, np.int32))
            self.assertTrue(np.isfinite(frame.depth_m).all())
            self.assertAlmostEqual(float(frame.depth_m[120, 160]), 1.45 - TABLE_Z_M, delta=0.01)
            background = frame.depth_m[frame.segmentation_ids == BACKGROUND_SEGMENTATION_ID]
            if background.size:   # only when the application's scene has no floor under the view
                self.assertTrue((background >= frame.camera.far_m - 1e-6).all())
            self.assertEqual(frame.camera.segmentation_scheme, "coded_handle")
            wrist = frame.auxiliary_frames[0].camera
            np.testing.assert_allclose(wrist.projection_matrix,
                                       cs.perspective(75.0, 320 / 240, 0.015, 0.8), atol=1e-6)

    def test_camera_calibration_unprojects_table_and_objects(self):
        with _sim() as sim:
            observation = perceive(sim.capture())
            by_id = {o.segmentation_id: o for o in observation.objects}
            for obj in sim.objects:
                estimate = by_id[obj.body_id]
                self.assertLess(abs(estimate.x_cm - obj.spawn_x_cm), 1.5, estimate)
                self.assertLess(abs(estimate.y_cm - obj.spawn_y_cm), 1.5, estimate)
                self.assertLess(abs(estimate.height_cm - obj.height_cm), 1.0, estimate)

    def test_fingertip_guard_bracket(self):
        with _sim() as sim:
            for z_cm in (3.0, 3.2):
                result = sim.execute(Action("move", 35, 16, z_cm))
                self.assertFalse(result.accepted, z_cm)
                self.assertTrue(result.detail.startswith("move rejected before execution: predicted fingertip height"), result.detail)
                self.assertEqual(sim.step_count, 0)   # rejected before any stepping
            self.assertTrue(sim.execute(Action("move", 35, 16, 3.4)).accepted)
            self.assertTrue(sim.execute(Action("move", 35, 16, 30)).accepted)

    def test_contact_enumeration_and_one_grasp_cycle(self):
        with _sim() as sim:
            target = sim.objects[0]
            self.assertTrue(sim.execute(Action("move", target.spawn_x_cm, target.spawn_y_cm, 15.6)).accepted)
            self.assertTrue(sim.execute(Action("move", target.spawn_x_cm, target.spawn_y_cm, 5.6)).accepted)
            self.assertEqual([sim._session.contact_pairs(pad) for pad in sim.pads], [[], []])   # open fingers touch nothing
            self.assertTrue(sim.execute(Action("gripper", state="closed")).accepted)
            self.assertIs(sim.held, target)
            self.assertTrue(sim.grasp_constraint_active)
            pairs = [set(a if b == pad else b for a, b in sim._session.contact_pairs(pad)) for pad in sim.pads]
            self.assertTrue(all(target.body_id in p for p in pairs), pairs)
            self.assertTrue(sim.execute(Action("move", target.spawn_x_cm, target.spawn_y_cm, 15)).accepted)
            self.assertGreater(sim.get_body_pose(target.body_id)[0][2], TABLE_Z_M + 0.05)
            self.assertTrue(sim.execute(Action("move", 54, 8, 15)).accepted)
            self.assertTrue(sim.execute(Action("move", 54, 8, max(5.0, target.height_cm))).accepted)
            self.assertTrue(sim.execute(Action("gripper", state="open")).accepted)
            self.assertFalse(sim.grasp_constraint_active)
            verification = verify_placement(sim, target.object_id, (54, 8))
            self.assertTrue(verification.released and verification.on_table and verification.stationary, verification.detail)
            self.assertTrue(verification.success, verification.detail)

    def test_real_scripted_episodes_succeed(self):
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                outcome = evaluate_scenario(scenario, seed=0, sim_factory=_factory)
                self.assertTrue(outcome.terminated, outcome.detail)
                self.assertTrue(outcome.grasped, outcome.detail)
                self.assertTrue(outcome.success, outcome.detail)   # placed within the 5 cm catalog tolerance
                self.assertEqual([event.accepted for event in outcome.trace], [True] * 6,
                                 [event.detail for event in outcome.trace])

    def test_two_sequential_episodes_leave_no_handles(self):
        probe = cs._CoppeliaSession(host=HOST, port=PORT)
        probe.connect()
        try:
            before = _scene_count(probe)
            for scenario in SCENARIOS:
                outcome = evaluate_scenario(scenario, seed=0, sim_factory=_factory)
                self.assertTrue(outcome.success, outcome.detail)
                self.assertEqual(_scene_count(probe), before, f"handles leaked after {scenario}")
            # A build/close cycle while still holding an object must clean up as well.
            with _sim() as sim:
                self.assertTrue(sim.execute(Action("move", 35, 16, 5.6)).accepted)
                self.assertTrue(sim.execute(Action("gripper", state="closed")).accepted)
                self.assertGreater(_scene_count(probe), before)
            self.assertEqual(_scene_count(probe), before)
        finally:
            probe.close()


if __name__ == "__main__":
    unittest.main()
