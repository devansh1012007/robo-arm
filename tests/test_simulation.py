import json
import math
import os
import re
import unittest
from unittest.mock import patch

import numpy as np

from roboarm import intent
from roboarm.constants import WORKSPACE_ORIGIN_M
from roboarm.perception import perceive
from roboarm.sim import TableSim, _move_accepted, _orientation_error_deg
from roboarm.scenarios import Scenario, evaluate_placement, make_scenario, scenario_names
from roboarm.evaluation import evaluate_scenario, run_catalog
from roboarm.verification import verify_placement
from roboarm.types import Action


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim()

    def tearDown(self):
        self.sim.close()

    def test_virtual_camera_returns_rgb_metric_depth_and_segmentation(self):
        frame = self.sim.capture()
        self.assertEqual(frame.rgb.shape, (240, 320, 3))
        self.assertEqual(frame.depth_m.shape, (240, 320))
        self.assertEqual(frame.segmentation_ids.shape, (240, 320))
        self.assertTrue(np.isfinite(frame.depth_m).all())
        self.assertGreater(float(frame.depth_m.max()), float(frame.depth_m.min()))
        ids = set(np.unique(frame.segmentation_ids).tolist())
        self.assertTrue({obj.body_id for obj in self.sim.objects}.issubset(ids))
        self.assertEqual(frame.camera.near_m, .05)

    def test_wrist_camera_returns_auxiliary_rgbd_and_tracks_end_effector(self):
        initial = self.sim.capture()
        self.assertEqual(len(initial.auxiliary_frames), 1)
        wrist = initial.auxiliary_frames[0]
        self.assertEqual(wrist.rgb.shape, (240, 320, 3))
        self.assertEqual(wrist.depth_m.shape, (240, 320))
        self.assertEqual(wrist.segmentation_ids.shape, (240, 320))
        self.assertTrue(np.isfinite(wrist.depth_m).all())
        self.assertNotEqual(wrist.camera.eye_m, initial.camera.eye_m)
        initial_eye = wrist.camera.eye_m

        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        moved = self.sim.capture().auxiliary_frames[0]
        self.assertNotEqual(moved.camera.eye_m, initial_eye)
        self.assertNotEqual(moved.camera.view_matrix, wrist.camera.view_matrix)
        result = self.sim.execute(Action("move", 35, 16, 5))
        self.assertTrue(result.accepted, result.detail)
        approach = self.sim.capture().auxiliary_frames[0]
        target_id = self.sim.objects[0].body_id
        visible_target_pixels = int(np.sum((approach.segmentation_ids & ((1 << 24) - 1)) == target_id))
        self.assertGreater(visible_target_pixels, 0)

    def test_wrist_camera_sees_target_when_fixed_view_is_occluded(self):
        def target_pixels(frame, body_id):
            ids = frame.segmentation_ids & ((1 << 24) - 1)
            return int(np.sum(ids == body_id))

        target_id = self.sim.objects[1].body_id  # tall red cube
        initial = self.sim.capture()
        self.assertGreater(target_pixels(initial, target_id), 0)

        # Stage, then hover directly over the tall target: the arm itself
        # blocks the fixed top-down camera, but the gripper-mounted view
        # beside the hand, looking along the approach axis, keeps the
        # target (and fingertips) in frame.
        # Staging is load-bearing: a direct home -> (42, 42, 15) move misses
        # the IK tolerance, so both moves assert acceptance below.
        for pose in ((30, 30, 25), (42, 42, 15)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        occluded = self.sim.capture()
        self.assertEqual(target_pixels(occluded, target_id), 0)
        wrist_pixels = target_pixels(occluded.auxiliary_frames[0], target_id)
        self.assertGreater(wrist_pixels, 100)

    def test_perception_uses_depth_and_segmentation_to_localize_scene_objects(self):
        observation = perceive(self.sim.capture())
        blue = next(obj for obj in observation.objects if obj.color == "blue")
        red = next(obj for obj in observation.objects if obj.color == "red")
        self.assertAlmostEqual(blue.x_cm, 35, delta=1.5)
        self.assertAlmostEqual(blue.y_cm, 16, delta=1.5)
        self.assertAlmostEqual(blue.height_cm, 5, delta=1.0)
        self.assertEqual(blue.segmentation_id, self.sim.objects[0].body_id)
        self.assertAlmostEqual(red.height_cm, 8, delta=1.0)

    def test_action_bounds_and_real_joint_motion(self):
        before = self.sim.p.getJointState(self.sim.robot, 0, physicsClientId=self.sim.client)[0]
        self.assertFalse(self.sim.execute(Action("move", 61, 20, 5)).accepted)
        self.assertFalse(self.sim.execute(Action("move", 20, 20, 31)).accepted)
        self.assertEqual(before, self.sim.p.getJointState(self.sim.robot, 0, physicsClientId=self.sim.client)[0])
        result = self.sim.execute(Action("move", 35, 16, 15))
        after = self.sim.p.getJointState(self.sim.robot, 0, physicsClientId=self.sim.client)[0]
        self.assertTrue(result.accepted)
        self.assertNotAlmostEqual(before, after, delta=.01)

    def test_physics_grasp_transfer_release_is_visible_in_camera(self):
        observation = perceive(self.sim.capture())
        blue = next(obj for obj in observation.objects if obj.color == "blue")
        for action in (
            Action("move", blue.x_cm, blue.y_cm, blue.height_cm + 10),
            Action("move", blue.x_cm, blue.y_cm, blue.height_cm),
            Action("gripper", state="closed"),
            Action("move", 42, 42, 15),
            Action("move", 42, 42, 5),
            Action("gripper", state="open"),
            Action("move", 5, 55, 25),
        ):
            self.assertTrue(self.sim.execute(action).accepted)
        self.assertIsNone(self.sim.held)
        moved = next(obj for obj in perceive(self.sim.capture()).objects if obj.color == "blue")
        self.assertAlmostEqual(moved.x_cm, 42, delta=3)
        self.assertAlmostEqual(moved.y_cm, 42, delta=3)

    def _contact_links_by_object(self, sim):
        contacts = sim.p.getContactPoints(bodyA=sim.robot, physicsClientId=sim.client)
        id_by_body = {obj.body_id: obj.object_id for obj in sim.objects}
        links: dict[str, set[int]] = {}
        for contact in contacts:
            if contact[2] in id_by_body:
                links.setdefault(id_by_body[contact[2]], set()).add(contact[3])
        return links

    def _workspace_xy(self, sim, obj):
        pos, _ = sim.p.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
        return ((pos[0] - 0.15) * 100, (pos[1] + 0.3) * 100)

    def _reset_cube(self, sim, obj, x_cm, y_cm, centre_z_cm, velocity=(0, 0, 0), euler=(0, 0, 0)):
        pos = (WORKSPACE_ORIGIN_M[0] + x_cm / 100, WORKSPACE_ORIGIN_M[1] + y_cm / 100,
               sim.table_z + centre_z_cm / 100)
        sim.p.resetBasePositionAndOrientation(obj.body_id, pos, sim.p.getQuaternionFromEuler(euler),
                                              physicsClientId=sim.client)
        sim.p.resetBaseVelocity(obj.body_id, velocity, (0, 0, 0), physicsClientId=sim.client)

    def test_double_close_is_rejected_and_grasp_survives(self):
        for pose in ((35, 16, 15), (35, 16, 5)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertTrue(result.accepted, result.detail)
        constraint = self.sim._grasp_constraint
        self.assertIsNotNone(constraint)
        self.assertEqual(self.sim.held.object_id, "blue-cube")
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        for _ in range(2):
            rejected = self.sim.execute(Action("gripper", state="closed"))
            self.assertFalse(rejected.accepted)
            self.assertIn("already holding", rejected.detail)
            self.assertEqual(self.sim.held.object_id, "blue-cube")
            self.assertEqual(self.sim._grasp_constraint, constraint)

    def test_open_after_rejected_double_close_releases_object(self):
        for pose in ((35, 16, 15), (35, 16, 5)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertTrue(result.accepted, result.detail)
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        rejected = self.sim.execute(Action("gripper", state="closed"))
        self.assertFalse(rejected.accepted)
        opened = self.sim.execute(Action("gripper", state="open"))
        self.assertTrue(opened.accepted, opened.detail)
        self.assertIsNone(self.sim.held)
        self.assertIsNone(self.sim._grasp_constraint)
        blue = self.sim.objects[0]
        at_open = self._workspace_xy(self.sim, blue)
        # Retreat straight up first so the open fingers clear the falling cube.
        for pose in ((35, 16, 25), (5, 55, 25)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        after = self._workspace_xy(self.sim, blue)
        self.assertLess(math.hypot(after[0] - at_open[0], after[1] - at_open[1]), 2)

    def test_open_without_holding_and_regrasp_after_open(self):
        opened = self.sim.execute(Action("gripper", state="open"))
        self.assertTrue(opened.accepted, opened.detail)
        self.assertIsNone(self.sim.held)
        self.assertIsNone(self.sim._grasp_constraint)
        for _ in range(2):
            for pose in ((35, 16, 15), (35, 16, 5)):
                result = self.sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            result = self.sim.execute(Action("gripper", state="closed"))
            self.assertTrue(result.accepted, result.detail)
            self.assertEqual(self.sim.held.object_id, "blue-cube")
            self.assertIsNotNone(self.sim._grasp_constraint)
            opened = self.sim.execute(Action("gripper", state="open"))
            self.assertTrue(opened.accepted, opened.detail)
            self.assertIsNone(self.sim.held)
            self.assertIsNone(self.sim._grasp_constraint)

    def test_grasp_rejects_hand_link_only_contact(self):
        sim = TableSim([("blue-cube", "blue", 30, 30, 10)])
        try:
            for pose in ((26, 30, 20), (26, 30, 6)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            self.assertEqual(self._contact_links_by_object(sim), {"blue-cube": {8}})
            result = sim.execute(Action("gripper", state="closed"))
            self.assertFalse(result.accepted)
            self.assertIn("grasp failed", result.detail)
            self.assertIsNone(sim.held)
            self.assertIsNone(sim._grasp_constraint)
        finally:
            sim.close()

    def test_grasp_selects_both_finger_object_over_hand_contact(self):
        sim = TableSim([("red-cube", "red", 30, 38, 10), ("blue-cube", "blue", 30, 30, 6)])
        try:
            for pose in ((30, 30, 20), (30, 30, 6)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            # Raw-contact precondition (#118): the trap is actually staged --
            # red touches only via the hand link (8), blue not yet at all.
            self.assertEqual(self._contact_links_by_object(sim), {"red-cube": {8}})
            result = sim.execute(Action("gripper", state="closed"))
            self.assertTrue(result.accepted, result.detail)
            self.assertEqual(sim.held.object_id, "blue-cube")
            self.assertIsNotNone(sim._grasp_constraint)
            self.assertEqual(self._contact_links_by_object(sim),
                             {"red-cube": {8}, "blue-cube": {9, 10}})
        finally:
            sim.close()

    def test_grasp_rejects_ambiguous_both_finger_objects(self):
        sim = TableSim([("red-cube", "red", 33, 30, 6), ("blue-cube", "blue", 27, 30, 6)])
        try:
            for pose in ((30, 30, 20), (30, 30, 6)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            result = sim.execute(Action("gripper", state="closed"))
            self.assertFalse(result.accepted)
            self.assertIn("ambiguous", result.detail)
            self.assertIsNone(sim.held)
            self.assertIsNone(sim._grasp_constraint)
            self.assertEqual(self._contact_links_by_object(sim),
                             {"red-cube": {9, 10}, "blue-cube": {9, 10}})
        finally:
            sim.close()

    def test_grasp_ignores_single_finger_neighbour(self):
        scene = make_scenario("dense_cluster", seed=17, variation_cm=3)
        sim = TableSim.from_scenario(scene)
        try:
            target = next(obj for obj in sim.objects if obj.object_id == scene.target_id)
            estimate = next(item for item in perceive(sim.capture()).objects
                            if item.segmentation_id == target.body_id)
            for pose in ((estimate.x_cm, estimate.y_cm, estimate.height_cm + 10),
                         (estimate.x_cm, estimate.y_cm, estimate.height_cm)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            result = sim.execute(Action("gripper", state="closed"))
            self.assertTrue(result.accepted, result.detail)
            self.assertEqual(sim.held.object_id, scene.target_id)
            links = self._contact_links_by_object(sim)
            self.assertEqual(links.get("red-cube"), {9, 10})
            self.assertEqual(links.get("blue-cube"), {10})
        finally:
            sim.close()

    def test_grasp_rejects_split_single_finger_contacts(self):
        sim = TableSim([("blue-cube", "blue", 30, 27, 6), ("red-cube", "red", 30, 33, 6)])
        try:
            result = sim.execute(Action("move", 30, 30, 20))
            self.assertTrue(result.accepted, result.detail)
            # Not asserted: this descent is IK-rejected in this build.
            sim.execute(Action("move", 30, 30, 6))
            result = sim.execute(Action("gripper", state="closed"))
            self.assertFalse(result.accepted)
            self.assertIn("grasp failed", result.detail)
            self.assertIsNone(sim.held)
            self.assertIsNone(sim._grasp_constraint)
            self.assertEqual(self._contact_links_by_object(sim),
                             {"blue-cube": {9}, "red-cube": {10}})
        finally:
            sim.close()

    def test_normal_grasp_both_fingers_across_heights(self):
        for height in range(3, 11):
            with self.subTest(height_cm=height):
                sim = TableSim([("blue-cube", "blue", 30, 30, height)])
                try:
                    # Descend to the intent grasp_z, not z=height: for h=3 the
                    # latter puts the tips below the table (guard rejects it).
                    grasp_z_cm = max(height, height / 2 + 3.1)
                    for pose in ((30, 30, 20), (30, 30, grasp_z_cm)):
                        result = sim.execute(Action("move", *pose))
                        self.assertTrue(result.accepted, result.detail)
                    result = sim.execute(Action("gripper", state="closed"))
                    self.assertTrue(result.accepted, result.detail)
                    self.assertEqual(sim.held.object_id, "blue-cube")
                    self.assertIsNotNone(sim._grasp_constraint)
                    result = sim.execute(Action("gripper", state="open"))
                    self.assertTrue(result.accepted, result.detail)
                    self.assertIsNone(sim.held)
                    self.assertIsNone(sim._grasp_constraint)
                finally:
                    sim.close()

    def _count_steps(self, sim):
        counts = []
        original_step = sim._step

        def counting(count, original_step=original_step, counts=counts):
            counts.append(count)
            return original_step(count)

        sim._step = counting
        return counts

    def _ee_position(self, sim):
        return sim.p.getLinkState(sim.robot, sim.ee_link, computeForwardKinematics=True,
                                  physicsClientId=sim.client)[4]

    def test_move_from_home_accepts_after_extra_settle_blocks(self):
        # #24 Type S: essentially exact IK caught mid-swing at the old 180 steps.
        for pose in ((54, 8, 15), (54, 8, 5)):
            with self.subTest(pose=pose):
                sim = TableSim()
                try:
                    result = sim.execute(Action("move", *pose))
                    self.assertTrue(result.accepted, result.detail)
                    self.assertIn("Panda arm reached target", result.detail)
                finally:
                    sim.close()

    def test_move_reik_rounds_accept_edge_descent(self):
        # #24 Type I: poor IK branch that only re-seeding from settled joints fixes.
        for pose in ((30, 30, 25), (9.4, 10.5, 14), (9.4, 10.5, 4)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)

    def test_happy_path_move_uses_one_180_step_block(self):
        counts = self._count_steps(self.sim)
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(counts, [180])
        self.assertIn("position error", result.detail)

    def test_catalog_seed0_succeeds_seven_of_seven(self):
        outcomes = run_catalog(seed=0, variation_cm=0)
        self.assertEqual(len(outcomes), 7)
        self.assertEqual([item.scenario for item in outcomes if not item.success], [],
                         [(item.scenario, item.detail) for item in outcomes if not item.success])

    def test_unreachable_moves_reject_loudly_and_sim_recovers(self):
        pattern = re.compile(r"^move failed: end-effector position error (\d+\.\d) cm exceeds 2\.0 cm$")
        # Stall-break pins (#131): both poses reject well below the
        # 4 rounds x 3 blocks x 180 = 2160-step cap; an always-maximum
        # (2160-step) mutant must not survive.
        expected_blocks = {(49, 48, 9): [180] * 7, (52, 52, 12): [180] * 5}
        for pose in ((49, 48, 9), (52, 52, 12)):
            with self.subTest(pose=pose):
                sim = TableSim()
                try:
                    counts = self._count_steps(sim)
                    result = sim.execute(Action("move", *pose))
                    self.assertFalse(result.accepted)
                    self.assertEqual(counts, expected_blocks[pose])
                    self.assertLess(sum(counts), TableSim.move_max_rounds
                                    * TableSim.move_settle_blocks * 180)
                    match = pattern.match(result.detail)
                    self.assertIsNotNone(match, result.detail)
                    self.assertGreater(float(match.group(1)), 2.0)
                    recovered = sim.execute(Action("move", 35, 16, 15))
                    self.assertTrue(recovered.accepted, recovered.detail)
                finally:
                    sim.close()

    def test_contact_blocked_place_descent_rejects_and_keeps_grasp(self):
        # #24 Type C (probe table): holding the h=10 cube, the fixed z=5 place
        # descent is physically blocked by the table and must reject loudly at
        # the plateau without disturbing the grasp. (The h=8/(42,42,5) staging
        # in #24 test 5 accepts at 1.1 cm in this build; the h=10 goal descent
        # is the probe-verified rejecting case.)
        scene = make_scenario("tall_and_short", seed=0, variation_cm=0)
        sim = TableSim.from_scenario(scene)
        try:
            target = next(obj for obj in sim.objects if obj.object_id == scene.target_id)
            for pose in ((19, 40, 20), (19, 40, 10)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            result = sim.execute(Action("gripper", state="closed"))
            self.assertTrue(result.accepted, result.detail)
            self.assertIs(sim.held, target)
            for pose in ((19, 40, 15), (54, 8, 15)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            result = sim.execute(Action("move", 54, 8, 5))
            self.assertFalse(result.accepted)
            self.assertRegex(result.detail,
                             r"^move failed: end-effector position error \d+\.\d cm exceeds 2\.0 cm$")
            self.assertIs(sim.held, target)
            self.assertIsNotNone(sim._grasp_constraint)
        finally:
            sim.close()

    def test_move_rounds_are_deterministic(self):
        first = evaluate_scenario("edge_to_edge", seed=0, variation_cm=0)
        second = evaluate_scenario("edge_to_edge", seed=0, variation_cm=0)
        self.assertEqual(first, second)
        details = []
        for _ in range(2):
            sim = TableSim()
            try:
                details.append(sim.execute(Action("move", 54, 8, 15)).detail)
            finally:
                sim.close()
        self.assertEqual(details[0], details[1])

    def test_fingertip_guard_rejects_low_moves_before_stepping(self):
        sim = TableSim([("blue-cube", "blue", 30, 30, 5)])
        try:
            staged = sim.execute(Action("move", 30, 30, 15))
            self.assertTrue(staged.accepted, staged.detail)
            joints_before = [sim.p.getJointState(sim.robot, j, physicsClientId=sim.client)[:2]
                             for j in sim.arm_joints]
            ee_before = self._ee_position(sim)
            counts = self._count_steps(sim)
            for z_cm in (3, 0, 3.2):
                with self.subTest(z_cm=z_cm):
                    counts.clear()
                    result = sim.execute(Action("move", 30, 30, z_cm))
                    self.assertFalse(result.accepted)
                    self.assertIn("fingertip", result.detail)
                    self.assertEqual(counts, [])
                    self.assertEqual(self._ee_position(sim), ee_before)
                    self.assertEqual(
                        [sim.p.getJointState(sim.robot, j, physicsClientId=sim.client)[:2]
                         for j in sim.arm_joints],
                        joints_before)
                    self.assertEqual(
                        sim.p.getContactPoints(bodyA=sim.robot, bodyB=sim.table,
                                               physicsClientId=sim.client),
                        ())
            # Threshold brackets at centre (tips about z-3.12) and the baseline.
            for z_cm in (3.4, 5):
                result = sim.execute(Action("move", 30, 30, z_cm))
                self.assertTrue(result.accepted, result.detail)
        finally:
            sim.close()

    def test_fingertip_guard_fails_closed_when_probe_raises(self):
        # #131: a guard-probe exception rejects fail-closed — no swallow-and-
        # proceed, no stepping, and joint positions+velocities restored exact.
        joints_before = [self.sim.p.getJointState(self.sim.robot, j, physicsClientId=self.sim.client)[:2]
                         for j in self.sim.arm_joints]
        counts = self._count_steps(self.sim)
        steps_before = self.sim.step_count
        with patch.object(self.sim.p, "getAABB", side_effect=RuntimeError("probe-boom")):
            result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertFalse(result.accepted)
        self.assertEqual(result.detail,
                         "move rejected: fingertip clearance check failed (RuntimeError: probe-boom)")
        self.assertEqual(counts, [])
        self.assertEqual(self.sim.step_count, steps_before)
        self.assertEqual(
            [self.sim.p.getJointState(self.sim.robot, j, physicsClientId=self.sim.client)[:2]
             for j in self.sim.arm_joints],
            joints_before)

    def test_fingertip_guard_restore_continues_after_joint_failure(self):
        # #132: a restore resetJointState raising for one joint must not
        # strand the later joints at the IK candidate; the remaining joints
        # are still restored exact and the move still fails closed.
        staged = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(staged.accepted, staged.detail)
        joints_before = [self.sim.p.getJointState(self.sim.robot, j, physicsClientId=self.sim.client)[:2]
                         for j in self.sim.arm_joints]
        failing_joint = self.sim.arm_joints[2]
        original_reset = self.sim.p.resetJointState

        def flaky_reset(robot, joint, *args, **kwargs):
            # Restore calls carry targetVelocity; candidate-setting calls do not.
            if joint == failing_joint and "targetVelocity" in kwargs:
                raise RuntimeError("restore-boom")
            return original_reset(robot, joint, *args, **kwargs)

        counts = self._count_steps(self.sim)
        with patch.object(self.sim.p, "resetJointState", side_effect=flaky_reset):
            result = self.sim.execute(Action("move", 30, 30, 15))
        self.assertFalse(result.accepted)
        self.assertEqual(result.detail,
                         "move rejected: fingertip clearance check failed (RuntimeError: restore-boom)")
        self.assertEqual(counts, [])
        joints_after = [self.sim.p.getJointState(self.sim.robot, j, physicsClientId=self.sim.client)[:2]
                        for j in self.sim.arm_joints]
        for index, joint in enumerate(self.sim.arm_joints):
            if joint == failing_joint:
                # The joint whose restore raised stays at the IK candidate.
                self.assertNotEqual(joints_after[index][0], joints_before[index][0])
            else:
                self.assertEqual(joints_after[index], joints_before[index])
        # The next move reseeds IK from current joints and recovers.
        recovered = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(recovered.accepted, recovered.detail)

    def test_fingertip_guard_preserves_held_grasp(self):
        for pose in ((35, 16, 15), (35, 16, 5)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertTrue(result.accepted, result.detail)
        constraint = self.sim._grasp_constraint
        self.assertIsNotNone(constraint)
        rejected = self.sim.execute(Action("move", 35, 16, 3))
        self.assertFalse(rejected.accepted)
        self.assertIn("fingertip", rejected.detail)
        self.assertEqual(self.sim.held.object_id, "blue-cube")
        self.assertEqual(self.sim._grasp_constraint, constraint)
        lifted = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(lifted.accepted, lifted.detail)

    def test_short_cube_grasps_at_grasp_z_above_table(self):
        # #20 test 5: lowest legitimate catalog grasp (h=3 at z=4.6, tips ~1.48 cm).
        sim = TableSim([("blue-cube", "blue", 30, 30, 3)])
        try:
            for pose in ((30, 30, 20), (30, 30, 4.6)):
                result = sim.execute(Action("move", *pose))
                self.assertTrue(result.accepted, result.detail)
            result = sim.execute(Action("gripper", state="closed"))
            self.assertTrue(result.accepted, result.detail)
            self.assertEqual(sim.held.object_id, "blue-cube")
        finally:
            sim.close()

    def test_normal_moves_report_orientation_error_within_tolerance(self):
        for pose in ((30, 30, 25), (35, 16, 15), (35, 16, 5)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
            self.assertIn("orientation error", result.detail)
            match = re.search(r"orientation error (\d+\.\d) deg", result.detail)
            self.assertIsNotNone(match, result.detail)
            self.assertLessEqual(float(match.group(1)), 10.0)

    def test_rolled_orientation_move_rejected_despite_position_passing(self):
        staged = self.sim.execute(Action("move", 30, 30, 25))
        self.assertTrue(staged.accepted, staged.detail)
        original_ik = self.sim.p.calculateInverseKinematics
        ik_calls = []

        def rolled_ik(robot, link, target_pose, commanded, **kwargs):
            ik_calls.append(1)
            roll = self.sim.p.getQuaternionFromEuler((0, 0, math.radians(30)))
            rolled = self.sim.p.multiplyTransforms((0, 0, 0), commanded, (0, 0, 0), roll)[1]
            return original_ik(robot, link, target_pose, rolled, **kwargs)

        counts = self._count_steps(self.sim)
        with patch.object(self.sim.p, "calculateInverseKinematics", side_effect=rolled_ik):
            result = self.sim.execute(Action("move", 30, 30, 15))
        # 4-round exhaustion pin (#131): the terminal orientation reject
        # comes only after move_max_rounds (4) IK rounds, one 180-step
        # block each; an early-reject-on-round-1 mutant must not survive.
        self.assertEqual(len(ik_calls), 4)
        self.assertEqual(counts, [180] * 4)
        self.assertFalse(result.accepted)
        self.assertTrue(result.detail.startswith("move failed:"), result.detail)
        match = re.search(r"orientation error (\d+\.\d) deg", result.detail)
        self.assertIsNotNone(match, result.detail)
        self.assertGreater(float(match.group(1)), 10.0)
        # Independent pose measurement: rejection is orientation-only.
        target = (0.15 + 30 / 100, -0.3 + 30 / 100, self.sim.table_z + 15 / 100 - 0.02)
        self.assertLessEqual(math.dist(self._ee_position(self.sim), target) * 100, 2.0)

    def test_position_failure_keeps_legacy_detail_without_orientation(self):
        staged = self.sim.execute(Action("move", 30, 30, 25))
        self.assertTrue(staged.accepted, staged.detail)
        result = self.sim.execute(Action("move", 52, 52, 15))
        self.assertFalse(result.accepted)
        self.assertRegex(result.detail,
                         r"^move failed: end-effector position error \d+\.\d cm exceeds 2\.0 cm$")
        self.assertNotIn("orientation", result.detail)

    def test_catalog_scenarios_are_deterministic_and_camera_localizable(self):
        self.assertTrue({
            "two_object_sort", "four_object_clutter", "tall_and_short", "occluded_pair",
            "edge_to_edge", "dense_cluster", "height_variety",
        }.issubset(set(scenario_names())))
        for name in scenario_names():
            with self.subTest(scenario=name):
                scene = make_scenario(name, seed=17, variation_cm=3)
                self.assertEqual(scene, make_scenario(name, seed=17, variation_cm=3))
                sim = TableSim.from_scenario(scene)
                try:
                    estimates = perceive(sim.capture()).objects
                    self.assertEqual(len(estimates), len(scene.objects))
                    self.assertEqual({item.color for item in estimates}, {obj[1] for obj in scene.objects})
                    for expected in scene.objects:
                        found = next(item for item in estimates if item.object_id == f"body-{next(o.body_id for o in sim.objects if o.object_id == expected[0])}")
                        self.assertAlmostEqual(found.x_cm, expected[2], delta=2)
                        self.assertAlmostEqual(found.y_cm, expected[3], delta=2)
                finally:
                    sim.close()

    def test_placement_evaluator_scores_physics_state(self):
        obj = self.sim.objects[0]
        initial = evaluate_placement(self.sim, obj.object_id, (obj.spawn_x_cm, obj.spawn_y_cm))
        self.assertTrue(initial.success)
        self.assertLess(initial.distance_cm, 1)
        failed = evaluate_placement(self.sim, obj.object_id, (54, 8), tolerance_cm=5)
        self.assertFalse(failed.success)
        with self.assertRaises(ValueError):
            make_scenario("missing")

    def test_catalog_strict_tolerance_difference_only(self):
        # Probe A/B at catalog level (pairs with the strict-level test in
        # test_safety_verification): same measurements, only tolerance differs.
        obj = self.sim.objects[0]
        self._reset_cube(self.sim, obj, 34, 30, 2.5)
        outcome = evaluate_placement(self.sim, obj.object_id, (30, 30))
        self.assertTrue(outcome.success)
        self.assertTrue(outcome.released)
        self.assertTrue(outcome.on_table)
        self.assertTrue(outcome.stationary)
        self.assertEqual(outcome.level, "catalog")
        self.assertEqual(outcome.tolerance_cm, 5.0)
        # #143: an explicit catalog override is recorded as applied, not
        # implied by the level label.
        narrowed = evaluate_placement(self.sim, obj.object_id, (30, 30), tolerance_cm=3.0, settle_steps=0)
        self.assertEqual((narrowed.level, narrowed.tolerance_cm), ("catalog", 3.0))
        self.assertFalse(narrowed.success)
        self.assertAlmostEqual(outcome.distance_cm, 4.0, delta=0.1)
        self._reset_cube(self.sim, obj, 32, 30, 2.5)
        self.assertTrue(evaluate_placement(self.sim, obj.object_id, (30, 30)).success)

    def test_catalog_rejects_moving_and_airborne_instantly(self):
        # Changed from the pre-#23 XY-only catalog (both passed): the shared
        # oracle's stationary/on-table components now gate catalog success.
        obj = self.sim.objects[0]
        self._reset_cube(self.sim, obj, 30, 30, 2.5, velocity=(0.5, 0, 0))
        moving = evaluate_placement(self.sim, obj.object_id, (30, 30), settle_steps=0)
        self.assertFalse(moving.success)
        self.assertFalse(moving.stationary)
        self._reset_cube(self.sim, obj, 30, 30, 12.5)
        airborne = evaluate_placement(self.sim, obj.object_id, (30, 30), settle_steps=0)
        self.assertFalse(airborne.success)
        self.assertFalse(airborne.on_table)
        # Catalog-settled moving (probe C: stops ~4.96 cm vs the 5 cm limit)
        # is borderline by design and deliberately not pinned here.
        self._reset_cube(self.sim, obj, 30, 30, 12.5)
        settled = evaluate_placement(self.sim, obj.object_id, (30, 30))
        self.assertTrue(settled.success)

    def test_strict_implies_catalog_at_same_state(self):
        def assert_monotone(sim, obj):
            strict = verify_placement(sim, obj.object_id, (30, 30), settle_steps=0)
            catalog = verify_placement(sim, obj.object_id, (30, 30), level="catalog", settle_steps=0)
            self.assertEqual(
                (catalog.released, catalog.on_table, catalog.stationary),
                (strict.released, strict.on_table, strict.stationary))
            self.assertEqual(catalog.distance_cm, strict.distance_cm)
            self.assertEqual(catalog.actual_xy_cm, strict.actual_xy_cm)
            if strict.success:
                self.assertTrue(catalog.success)

        obj = self.sim.objects[0]
        for kwargs in (
            dict(x_cm=34, y_cm=30, centre_z_cm=2.5),                    # A stationary 4 cm
            dict(x_cm=32, y_cm=30, centre_z_cm=2.5),                    # B stationary 2 cm
            dict(x_cm=30, y_cm=30, centre_z_cm=2.5, velocity=(0.5, 0, 0)),  # C0 moving
            dict(x_cm=30, y_cm=30, centre_z_cm=12.5),                   # D0 airborne
        ):
            self._reset_cube(self.sim, obj, **kwargs)
            assert_monotone(self.sim, obj)
        sim = TableSim([("tall-cube", "red", 30, 30, 10)])
        try:
            tall = sim.objects[0]
            self._reset_cube(sim, tall, 30, 30, 2.5, euler=(math.pi / 2, 0, 0))  # E tipped
            assert_monotone(sim, tall)
        finally:
            sim.close()

    def test_empty_objects_list_and_tuple_construct_empty_scene(self):
        for empty in ([], ()):
            with self.subTest(objects=empty):
                sim = TableSim(objects=empty)
                try:
                    self.assertEqual(sim.objects, [])
                    self.assertEqual(sim.body_colors, {})
                    self.assertEqual(perceive(sim.capture()).objects, ())
                    result = sim.execute(Action("gripper", state="closed"))
                    self.assertFalse(result.accepted)
                    self.assertIn("grasp failed", result.detail)
                    self.assertIsNone(sim.held)
                finally:
                    sim.close()

    def test_none_objects_uses_default_scene(self):
        sim = TableSim(objects=None)
        try:
            self.assertEqual(
                [(obj.object_id, obj.color, obj.spawn_x_cm, obj.spawn_y_cm, obj.height_cm)
                 for obj in sim.objects],
                [("blue-cube", "blue", 35.0, 16.0, 5.0),
                 ("red-cube", "red", 42.0, 42.0, 8.0)],
            )
        finally:
            sim.close()

    def test_from_scenario_empty_scene_constructs_captures_and_moves(self):
        sim = TableSim.from_scenario(Scenario("empty", (), "unused", (54.0, 8.0)))
        try:
            self.assertEqual(sim.objects, [])
            self.assertEqual(sim.body_colors, {})
            frame = sim.capture()
            self.assertEqual(frame.rgb.shape, (240, 320, 3))
            self.assertEqual(perceive(frame).objects, ())
            result = sim.execute(Action("move", 30, 30, 15))
            self.assertTrue(result.accepted, result.detail)
        finally:
            sim.close()

    def test_offline_evaluation_is_bounded_and_cycles_catalog(self):
        outcomes = run_catalog(seed=9, variation_cm=1, max_tasks=2)
        self.assertEqual(len(outcomes), 2)
        self.assertEqual([item.scenario for item in outcomes], list(scenario_names()[:2]))
        self.assertTrue(all(item.distance_cm is not None for item in outcomes))
        self.assertEqual(evaluate_scenario("occluded_pair", seed=1).scenario, "occluded_pair")


class OrientationCheckTests(unittest.TestCase):
    def test_orientation_error_deg_pure_cases(self):
        identity = (0.0, 0.0, 0.0, 1.0)
        self.assertAlmostEqual(_orientation_error_deg(identity, identity), 0.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(identity, (0.0, 0.0, 0.0, -1.0)), 0.0, places=9)
        sixty_about_z = (0.0, 0.0, math.sin(math.radians(30)), math.cos(math.radians(30)))
        self.assertAlmostEqual(_orientation_error_deg(identity, sixty_about_z), 60.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(identity, (0.0, 0.0, 1.0, 0.0)), 180.0, places=9)

    def test_orientation_error_deg_nonunit_sign_and_degenerate_cases(self):
        # #132: inputs are normalized, so pure scaling must not change the
        # angle (0.5x previously read 128.7 deg for 60 deg; 2x read a silent
        # 0.0 deg). Sign flips stay equivalent at any scale.
        identity = (0.0, 0.0, 0.0, 1.0)
        sixty_about_z = (0.0, 0.0, math.sin(math.radians(30)), math.cos(math.radians(30)))
        scaled_half = tuple(0.5 * v for v in sixty_about_z)
        scaled_two = tuple(2.0 * v for v in sixty_about_z)
        self.assertAlmostEqual(_orientation_error_deg(identity, scaled_half), 60.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(scaled_half, identity), 60.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(scaled_two, identity), 60.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(tuple(0.5 * v for v in identity), identity), 0.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(tuple(-v for v in scaled_half), identity), 60.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(tuple(-v for v in scaled_half), sixty_about_z), 0.0, places=9)
        # Issue #190: extreme scales normalize without overflow/underflow
        # (sum-of-squares norms read 180.0 at 1e200/1e-200), on either
        # side and with different scales per side.
        for scale in (1e200, 1e-200, 1e308, 1e-308):
            with self.subTest(scale=scale):
                extreme = tuple(scale * v for v in sixty_about_z)
                self.assertAlmostEqual(
                    _orientation_error_deg(identity, extreme), 60.0, places=9)
                self.assertAlmostEqual(
                    _orientation_error_deg(extreme, identity), 60.0, places=9)
        self.assertAlmostEqual(
            _orientation_error_deg(
                tuple(1e-200 * v for v in identity),
                tuple(1e200 * v for v in sixty_about_z)),
            60.0, places=9)
        # Non-finite components have no direction: fail closed at 180.0,
        # on either side.
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                self.assertAlmostEqual(
                    _orientation_error_deg((bad, 0.0, 0.0, 1.0), identity),
                    180.0, places=9)
                self.assertAlmostEqual(
                    _orientation_error_deg(identity, (0.0, 0.0, 0.0, bad)),
                    180.0, places=9)
        # Degenerate input has no direction: fail closed at the maximum,
        # on either side (zero quaternion, wrong length both ways).
        zero = (0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(_orientation_error_deg(zero, identity), 180.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(identity, zero), 180.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg((0.0, 0.0, 1.0), identity), 180.0, places=9)
        self.assertAlmostEqual(_orientation_error_deg(identity, (0.0, 0.0, 0.0, 1.0, 0.0)), 180.0, places=9)

    def test_move_accepted_truth_table_and_boundaries(self):
        tolerances = (0.02, 10.0)
        self.assertTrue(_move_accepted(0.0, 0.0, *tolerances))
        self.assertTrue(_move_accepted(0.02, 10.0, *tolerances))  # <= semantics at both bounds
        self.assertFalse(_move_accepted(0.0, 10.1, *tolerances))
        self.assertFalse(_move_accepted(0.021, 0.0, *tolerances))
        self.assertFalse(_move_accepted(0.021, 10.1, *tolerances))


class ModelTurnTests(unittest.TestCase):
    def test_next_action_request_includes_camera_image_sensor_metadata_and_defaults(self):
        sim = TableSim()
        try:
            observation = perceive(sim.capture())
            class Response:
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def read(self): return json.dumps({"choices": [{"message": {"content": '{"kind":"move","x_cm":40,"y_cm":40,"z_cm":15}'}}]}).encode()
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                 patch.object(intent, "_SESSION_ID", "ses_test_sim_turn"), \
                 patch("roboarm.intent.urllib.request.urlopen", return_value=Response()) as call:
                action = intent.choose_action(
                    "move blue to 40,40", observation,
                    model_id="muse-ember-1.1", include_image=True,
                )
            self.assertEqual((action.x_cm, action.y_cm, action.z_cm), (40, 40, 15))
            request = call.call_args.args[0]
            self.assertEqual(request.get_header("X-opencode-session"), "ses_test_sim_turn")
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "muse-ember-1.1")
            self.assertNotIn("temperature", payload)
            self.assertNotIn("reasoning_effort", payload)
            user = payload["messages"][1]["content"]
            summary = json.loads(user[0]["text"])
            self.assertEqual(summary["camera"]["depth_units"], "metres camera-space Z")
            self.assertTrue(summary["objects_from_rgbd_segmentation"])
            self.assertTrue(user[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
