"""Regression tests for Wave 2 PyBullet backend hardening."""
from __future__ import annotations

import math
import typing
import unittest
from unittest.mock import patch

import numpy as np

from roboarm.backends.pybullet.camera import BulletCamera
from roboarm.backends.pybullet.sim import TableSim
from roboarm.types import Action, CameraFrame


class Wave2PyBulletTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim()

    def tearDown(self):
        self.sim.close()

    def test_ik_guard_rejects_error_none_short_and_non_finite_joints(self):
        cases = [
            ("error", self.sim.p.error("ik failed")),
            ("none", None),
            ("short", (0.0, 0.0, 0.0)),
            ("nan", (0.0, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ("pos_inf", (0.0, 0.0, math.inf, 0.0, 0.0, 0.0, 0.0)),
            ("neg_inf", (0.0, 0.0, 0.0, -math.inf, 0.0, 0.0, 0.0)),
            ("type_error", TypeError("bad ik return")),
            ("bool_joint", (0.0, True, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ("str_joint", (0.0, "0.0", 0.0, 0.0, 0.0, 0.0, 0.0)),
            ("none_joint", (0.0, None, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ]
        for label, outcome in cases:
            with self.subTest(case=label):
                with patch.object(
                    self.sim.p,
                    "calculateInverseKinematics",
                    side_effect=outcome if isinstance(outcome, Exception) else None,
                    return_value=None if isinstance(outcome, Exception) else outcome,
                ), patch.object(
                    self.sim.p,
                    "setJointMotorControl2",
                ) as mock_motor:
                    result = self.sim.execute(Action("move", 35, 16, 15))
                self.assertFalse(result.accepted, f"{label}: expected rejection")
                mock_motor.assert_not_called()

    def test_ik_guard_rejects_non_finite_predicted_tip_height(self):
        for bad_tip in (math.nan, math.inf, -math.inf):
            with self.subTest(min_tip_cm=bad_tip):
                with patch.object(
                    self.sim,
                    "_predicted_min_tip_z_above_table_cm",
                    return_value=bad_tip,
                ), patch.object(
                    self.sim.p,
                    "setJointMotorControl2",
                ) as mock_motor:
                    result = self.sim.execute(Action("move", 35, 16, 15))
                self.assertFalse(result.accepted)
                self.assertIn("non-finite", result.detail)
                mock_motor.assert_not_called()

    def test_capture_type_hints_resolve(self):
        hints = typing.get_type_hints(TableSim.capture)
        self.assertIs(hints["return"], CameraFrame)

    def test_context_manager_closes_on_exit_and_propagates_exception(self):
        with TableSim() as scoped_sim:
            self.assertIsInstance(scoped_sim, TableSim)
            self.assertTrue(scoped_sim.p.isConnected(scoped_sim.client))
        self.assertFalse(scoped_sim.p.isConnected(scoped_sim.client))

        with self.assertRaisesRegex(RuntimeError, "boom"):
            with TableSim() as failing_sim:
                self.assertTrue(failing_sim.p.isConnected(failing_sim.client))
                raise RuntimeError("boom")
        self.assertFalse(failing_sim.p.isConnected(failing_sim.client))

    def test_nan_position_error_reports_position_error_not_orientation(self):
        nan_pos_state = ((math.nan, math.nan, math.nan), (0, 0, 0, 1), None, None, (math.nan, math.nan, math.nan), (1, 0, 0, 0))
        with patch.object(self.sim.p, "getLinkState", return_value=nan_pos_state), patch.object(
            self.sim,
            "_predicted_min_tip_z_above_table_cm",
            return_value=5.0,
        ), patch.object(
            self.sim,
            "_step",
        ):
            result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertFalse(result.accepted)
        self.assertIn("position error", result.detail)
        self.assertNotIn("orientation error", result.detail)

    def test_body_queries_accept_np_int64_and_reject_bool(self):
        body_id = self.sim.objects[0].body_id
        np_body_id = np.int64(body_id)

        self.assertEqual(self.sim.get_body_pose(np_body_id), self.sim.get_body_pose(body_id))
        self.assertEqual(self.sim.get_body_velocity(np_body_id), self.sim.get_body_velocity(body_id))
        self.assertEqual(self.sim.get_body_aabb(np_body_id), self.sim.get_body_aabb(body_id))

        for bad_id in (True, False, np.bool_(True), 5.5, "5", None):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    self.sim.get_body_pose(bad_id)
                with self.assertRaises(ValueError):
                    self.sim.get_body_velocity(bad_id)
                with self.assertRaises(ValueError):
                    self.sim.get_body_aabb(bad_id)

    def test_bullet_camera_validates_near_and_far_planes(self):
        invalid_pairs = [
            (0.0, 2.0),
            (-0.05, 2.0),
            (2.0, 2.0),
            (2.5, 2.0),
            (math.nan, 2.0),
            (0.05, math.nan),
            (math.inf, 2.0),
            (0.05, math.inf),
            (-math.inf, 2.0),
            (True, 2.0),
        ]
        for near_m, far_m in invalid_pairs:
            with self.subTest(near_m=near_m, far_m=far_m):
                with self.assertRaises(ValueError):
                    BulletCamera(self.sim.client, near_m=near_m, far_m=far_m)


if __name__ == "__main__":
    unittest.main()
