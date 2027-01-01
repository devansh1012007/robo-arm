import json
import unittest
from dataclasses import asdict

from roboarm.sim import TableSim
from roboarm.state import SimState
from roboarm.types import Action
from roboarm.verification import PLACEMENT_SETTLE_STEPS, verify_placement


class SimStateTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim()

    def tearDown(self):
        self.sim.close()

    def _assert_json_plain(self, value):
        """Every leaf is an exact builtin JSON type (no numpy scalars)."""
        if isinstance(value, dict):
            for item in value.values():
                self._assert_json_plain(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._assert_json_plain(item)
        elif value is not None:
            self.assertIn(type(value), (bool, int, float, str), msg=f"non-plain leaf {value!r}")

    def test_fresh_sim_reports_zero_steps_and_initial_state(self):
        state = self.sim.read_state()
        self.assertIsInstance(state, SimState)
        self.assertEqual(state.step_count, 0)
        self.assertEqual(state.sim_time_s, 0.0)
        self.assertEqual(state.backend, "pybullet")
        self.assertEqual(state.physics_engine, "Bullet")
        self.assertIsNone(state.held_id)
        self.assertEqual(len(state.joint_positions_rad), 7)
        self.assertEqual(len(state.finger_positions), 2)
        self.assertEqual(len(state.ee_position_m), 3)
        self.assertEqual(len(state.ee_quaternion_xyzw), 4)
        self.assertEqual(len(state.objects), 2)
        self.assertTrue(all(obj.held is False for obj in state.objects))

    def test_accepted_move_advances_step_count_by_whole_blocks(self):
        before = self.sim.read_state()
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        after = self.sim.read_state()
        delta = after.step_count - before.step_count
        self.assertGreater(delta, 0)
        self.assertEqual(delta % 180, 0)
        self.assertAlmostEqual(after.sim_time_s, after.step_count / 240)

    def test_get_body_pose_and_velocity_match_pybullet_values(self):
        for obj in self.sim.objects:
            position, quaternion = self.sim.get_body_pose(obj.body_id)
            linear, angular = self.sim.get_body_velocity(obj.body_id)
            expected_position, expected_quaternion = self.sim.p.getBasePositionAndOrientation(
                obj.body_id, physicsClientId=self.sim.client)
            expected_linear, expected_angular = self.sim.p.getBaseVelocity(
                obj.body_id, physicsClientId=self.sim.client)
            self.assertEqual(position, tuple(expected_position))
            self.assertEqual(quaternion, tuple(expected_quaternion))
            self.assertEqual(linear, tuple(expected_linear))
            self.assertEqual(angular, tuple(expected_angular))
            for values, length in ((position, 3), (quaternion, 4), (linear, 3), (angular, 3)):
                self.assertEqual(tuple(type(v) for v in values), (float,) * length)

    def test_grasp_and_release_are_reported_in_state(self):
        target = self.sim.objects[0]
        for pose in ((35, 16, 15), (35, 16, 5.6)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        self.assertFalse(self.sim.grasp_constraint_active)
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertTrue(result.accepted, result.detail)
        state = self.sim.read_state()
        self.assertEqual(state.held_id, target.body_id)
        self.assertEqual([obj.held for obj in state.objects], [True, False])
        self.assertTrue(self.sim.grasp_constraint_active)
        result = self.sim.execute(Action("gripper", state="open"))
        self.assertTrue(result.accepted, result.detail)
        state = self.sim.read_state()
        self.assertIsNone(state.held_id)
        self.assertFalse(any(obj.held for obj in state.objects))
        self.assertFalse(self.sim.grasp_constraint_active)

    def test_state_serialises_to_json_without_numpy(self):
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        state = self.sim.read_state()
        payload = asdict(state)
        self._assert_json_plain(payload)
        decoded = json.loads(json.dumps(payload))
        self.assertEqual(decoded["step_count"], state.step_count)
        self.assertEqual(decoded["backend"], "pybullet")
        self.assertEqual([obj["object_id"] for obj in decoded["objects"]], ["blue-cube", "red-cube"])

    def test_object_order_matches_sim_objects(self):
        state = self.sim.read_state()
        self.assertEqual([obj.object_id for obj in state.objects],
                         [obj.object_id for obj in self.sim.objects])
        self.assertEqual([obj.body_id for obj in state.objects],
                         [obj.body_id for obj in self.sim.objects])

    def test_engine_time_step_is_the_class_attribute(self):
        """time_step_s is the single source: a backend that retunes it must not
        leave sim_time_s derived from a value the engine never received."""
        class HalfRateSim(TableSim):
            time_step_s = 1 / 120

        sim = HalfRateSim()
        try:
            engine_step = sim.p.getPhysicsEngineParameters(physicsClientId=sim.client)["fixedTimeStep"]
            self.assertEqual(engine_step, HalfRateSim.time_step_s)
        finally:
            sim.close()

    def test_rejected_action_does_not_advance_step_count(self):
        before = self.sim.read_state().step_count
        rejected = [
            Action("move", 200, 16, 15),      # outside the workspace
            Action("move", 35, 16, 1),        # fingertip clearance guard
            Action("gripper", state="half"),  # malformed action
        ]
        for action in rejected:
            result = self.sim.execute(action)
            self.assertFalse(result.accepted, result.detail)
        self.assertEqual(self.sim.read_state().step_count, before)

    def test_failed_grasp_advances_clock_without_holding(self):
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        before = self.sim.read_state().step_count
        result = self.sim.execute(Action("gripper", state="closed"))  # closes in mid-air
        self.assertFalse(result.accepted, result.detail)
        state = self.sim.read_state()
        self.assertEqual(state.step_count - before, 120)
        self.assertEqual(state.sim_time_s, state.step_count / 240)
        self.assertIsNone(state.held_id)
        self.assertFalse(any(obj.held for obj in state.objects))
        self.assertFalse(self.sim.grasp_constraint_active)

    def test_placement_settle_advances_step_clock(self):
        """verify_placement's settle steps go through _step, so the only steps
        excluded from step_count are the initial arm reset's."""
        obj = self.sim.objects[0]
        target = (obj.spawn_x_cm, obj.spawn_y_cm)
        before = self.sim.read_state().step_count
        verify_placement(self.sim, obj.object_id, target, settle_steps=0)
        self.assertEqual(self.sim.read_state().step_count, before)
        verify_placement(self.sim, obj.object_id, target)  # default settle_steps
        state = self.sim.read_state()
        self.assertEqual(state.step_count - before, PLACEMENT_SETTLE_STEPS)
        self.assertAlmostEqual(state.sim_time_s, state.step_count / 240)

    def test_unknown_body_id_raises_value_error_naming_the_id(self):
        for method in (self.sim.get_body_pose, self.sim.get_body_velocity):
            with self.assertRaises(ValueError) as ctx:
                method(999)
            self.assertIn("999", str(ctx.exception))
            self.assertIsInstance(ctx.exception.__cause__, self.sim.p.error)

    def test_closed_simulator_keeps_the_backend_error(self):
        self.sim.close()
        for method in (self.sim.get_body_pose, self.sim.get_body_velocity):
            with self.assertRaises(self.sim.p.error):
                method(0)


if __name__ == "__main__":
    unittest.main()
