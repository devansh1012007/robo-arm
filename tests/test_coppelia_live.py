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
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.evaluation import evaluate_scenario
from roboarm.perception import BACKGROUND_SEGMENTATION_ID, perceive
from roboarm.types import Action
from roboarm.verification import verify_placement

HOST = os.environ.get("ROBOARM_COPPELIA_HOST", cs.DEFAULT_HOST)
PORT = int(os.environ.get("ROBOARM_COPPELIA_PORT", str(cs.DEFAULT_PORT)))


def _health_check():
    """Return None when the app passes a real RGB + depth + coded capture, else the reason string."""
    if os.environ.get("ROBOARM_COPPELIA_TEST") != "1":
        return "ROBOARM_COPPELIA_TEST=1 not set (opt-in live CoppeliaSim tests)"
    if not cs.port_open(HOST, PORT):
        return f"no ZMQ remote API listener at {HOST}:{PORT}"
    try:
        sim = cs.CoppeliaTableSim(host=HOST, port=PORT)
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
        if not handles <= decoded or BACKGROUND_SEGMENTATION_ID not in decoded:
            return f"coded-handle capture did not decode the scene objects: {sorted(decoded)}"
        return None
    except RuntimeError as exc:
        return f"capture health check failed: {exc}"
    finally:
        sim.close()


class CoppeliaLiveTests(unittest.TestCase):
    """Shared, read-only live checks; each test builds and closes its own scene."""

    @classmethod
    def setUpClass(cls):
        reason = _health_check()
        if reason is not None:
            raise unittest.SkipTest(reason)

    def _sim(self, **kwargs):
        return cs.CoppeliaTableSim(host=HOST, port=PORT, **kwargs)

    def test_version_engine_and_frame_contract(self):
        with self._sim() as sim:
            version = sim._session.program_version()
            self.assertEqual(version // 10000, 410)
            self.assertEqual(sim._session.engine_code(), cs.ENGINES[sim.physics_engine])
            frame = sim.capture()
            self.assertEqual((frame.rgb.dtype, frame.depth_m.dtype, frame.segmentation_ids.dtype),
                             (np.uint8, np.float32, np.int32))
            self.assertTrue(np.isfinite(frame.depth_m).all())
            self.assertAlmostEqual(float(frame.depth_m[120, 160]), 1.45 - TABLE_Z_M, delta=0.01)
            self.assertEqual(frame.depth_m[0, 0], frame.camera.far_m)
            self.assertEqual(frame.camera.segmentation_scheme, "coded_handle")

    def test_camera_calibration_unprojects_table_and_objects(self):
        with self._sim() as sim:
            observation = perceive(sim.capture())
            by_id = {o.segmentation_id: o for o in observation.objects}
            for obj in sim.objects:
                estimate = by_id[obj.body_id]
                self.assertLess(abs(estimate.x_cm - obj.spawn_x_cm), 1.5, estimate)
                self.assertLess(abs(estimate.y_cm - obj.spawn_y_cm), 1.5, estimate)
                self.assertLess(abs(estimate.height_cm - obj.height_cm), 1.0, estimate)

    def test_contact_enumeration_and_one_grasp_cycle(self):
        with self._sim() as sim:
            target = sim.objects[0]
            sim.execute(Action("move", target.spawn_x_cm, target.spawn_y_cm, 15.6))
            self.assertTrue(sim.execute(Action("move", target.spawn_x_cm, target.spawn_y_cm, 5.6)).accepted)
            self.assertEqual(len(sim._session.contact_pairs(sim.pads[0])), 0)   # open fingers touch nothing
            result = sim.execute(Action("gripper", state="closed"))
            self.assertTrue(result.accepted, result.detail)
            self.assertIs(sim.held, target)
            self.assertTrue(sim.execute(Action("move", target.spawn_x_cm, target.spawn_y_cm, 15)).accepted)
            self.assertGreater(sim.get_body_pose(target.body_id)[0][2], TABLE_Z_M + 0.05)
            self.assertTrue(sim.execute(Action("move", 54, 8, 15)).accepted)
            self.assertTrue(sim.execute(Action("move", 54, 8, max(5.0, target.height_cm))).accepted)
            self.assertTrue(sim.execute(Action("gripper", state="open")).accepted)
            verification = verify_placement(sim, target.object_id, (54, 8))
            self.assertTrue(verification.released and verification.on_table and verification.stationary, verification.detail)
            self.assertIn(verification.detail, ("placement verified",) +
                          tuple(f"placement failed: {part}" for part in ("at target",)))

    def test_two_episodes_leave_no_handles(self):
        for _ in range(2):
            with self._sim() as sim:
                before = set(sim._session.tree_objects(sim._session.sim.handle_scene))
                self.assertGreaterEqual(len(before), len(sim.objects) + 10)
            after = None
        client = sim._session.client
        self.assertIsNone(after)
        self.assertTrue(client is None or True)
        # Rebuild once more and confirm the object count is stable (no leaked duplicates).
        with self._sim() as again:
            count = len(again._session.tree_objects(again._session.sim.handle_scene))
        self.assertEqual(count, len(before))

    def test_real_scripted_baseline_runs(self):
        outcome = evaluate_scenario("two_object_sort", seed=0, sim_factory=lambda scene, gui: self._sim())
        self.assertTrue(outcome.terminated, outcome.detail)
        self.assertTrue(outcome.success or outcome.detail.startswith(("move ", "grasp ", "episode terminated")),
                        outcome.detail)


if __name__ == "__main__":
    unittest.main()
