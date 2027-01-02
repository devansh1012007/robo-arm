import inspect
import math
import unittest
from types import SimpleNamespace

from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.sim import TableSim
from roboarm.types import Action
from roboarm.verification import (
    CATALOG_PLACEMENT_TOLERANCE_CM,
    PLACEMENT_SETTLE_STEPS,
    STRICT_PLACEMENT_TOLERANCE_CM,
    verify_placement,
)


class SafetyVerificationTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim()

    def tearDown(self):
        self.sim.close()

    def test_verify_placement_strict_level_default_is_strict_constant(self):
        # G10b (#23): tolerance_cm is a None sentinel resolved per level; the
        # strict level adopts STRICT_PLACEMENT_TOLERANCE_CM (created by G3/#70),
        # pinned behaviourally in test_strict_rejects_stationary_4cm_but_accepts_2cm.
        default = inspect.signature(verify_placement).parameters["tolerance_cm"].default
        self.assertIsNone(default)
        self.assertEqual(STRICT_PLACEMENT_TOLERANCE_CM, 3.0)
        self.assertEqual(CATALOG_PLACEMENT_TOLERANCE_CM, 5.0)

    def _place(self, sim, obj, x_cm, y_cm, centre_z_cm, velocity=(0, 0, 0), euler=(0, 0, 0)):
        pos = (WORKSPACE_ORIGIN_M[0] + x_cm / 100, WORKSPACE_ORIGIN_M[1] + y_cm / 100,
               sim.table_z + centre_z_cm / 100)
        sim.p.resetBasePositionAndOrientation(obj.body_id, pos, sim.p.getQuaternionFromEuler(euler),
                                              physicsClientId=sim.client)
        sim.p.resetBaseVelocity(obj.body_id, velocity, (0, 0, 0), physicsClientId=sim.client)

    def test_strict_rejects_stationary_4cm_but_accepts_2cm(self):
        obj = self.sim.objects[0]
        self._place(self.sim, obj, 34, 30, 2.5)
        outcome = verify_placement(self.sim, obj.object_id, (30, 30))
        self.assertFalse(outcome.success)
        self.assertFalse(outcome.at_target)
        self.assertTrue(outcome.released)
        self.assertTrue(outcome.on_table)
        self.assertTrue(outcome.stationary)
        self.assertEqual(outcome.level, "strict")
        self.assertAlmostEqual(outcome.distance_cm, 4.0, delta=0.1)
        self.assertAlmostEqual(outcome.actual_xy_cm[0], 34.0, delta=0.1)
        self._place(self.sim, obj, 32, 30, 2.5)
        accepted = verify_placement(self.sim, obj.object_id, (30, 30))
        self.assertTrue(accepted.success, accepted.detail)

    def test_exact_tolerance_boundaries_pass_and_just_over_fails(self):
        # #142: at/below the level tolerance passes (<=), just over fails.
        # Pins both level values behaviourally -- mutating the strict level
        # 3.0 -> 2.5 or the catalog level 5.0 -> 4.5 fails here, which the
        # 2 cm / 4 cm brackets alone did not catch.
        obj = self.sim.objects[0]
        cases = (
            ("strict", 3.0, True),
            ("strict", 3.1, False),
            ("catalog", 5.0, True),
            ("catalog", 5.1, False),
        )
        for level, offset_cm, expected_at_target in cases:
            with self.subTest(level=level, offset_cm=offset_cm):
                self._place(self.sim, obj, 30 + offset_cm, 30, 2.5)
                outcome = verify_placement(
                    self.sim, obj.object_id, (30, 30), level=level, settle_steps=0)
                self.assertAlmostEqual(outcome.distance_cm, offset_cm, delta=0.1)
                self.assertEqual(outcome.at_target, expected_at_target)
                self.assertEqual(outcome.success, expected_at_target, outcome.detail)

    def test_moving_object_judged_after_settle_not_instantly(self):
        obj = self.sim.objects[0]
        self._place(self.sim, obj, 30, 30, 2.5, velocity=(0.5, 0, 0))
        instant = verify_placement(self.sim, obj.object_id, (30, 30), settle_steps=0)
        self.assertFalse(instant.stationary)
        self.assertFalse(instant.success)
        self._place(self.sim, obj, 30, 30, 2.5, velocity=(0.5, 0, 0))
        settled = verify_placement(self.sim, obj.object_id, (30, 30))
        self.assertFalse(settled.success)
        self.assertFalse(settled.at_target)
        self.assertTrue(settled.stationary)
        self.assertGreater(settled.distance_cm, STRICT_PLACEMENT_TOLERANCE_CM)
        follow_up = verify_placement(self.sim, obj.object_id, (30, 30), settle_steps=0)
        self.assertEqual(
            (follow_up.success, follow_up.released, follow_up.at_target,
             follow_up.on_table, follow_up.stationary),
            (settled.success, settled.released, settled.at_target,
             settled.on_table, settled.stationary))
        self.assertAlmostEqual(follow_up.distance_cm, settled.distance_cm, places=9)

    def test_airborne_at_goal_fails_instantly_passes_after_settle(self):
        obj = self.sim.objects[0]
        self._place(self.sim, obj, 30, 30, 12.5)
        instant = verify_placement(self.sim, obj.object_id, (30, 30), settle_steps=0)
        self.assertFalse(instant.on_table)
        self.assertFalse(instant.success)
        self._place(self.sim, obj, 30, 30, 12.5)
        settled = verify_placement(self.sim, obj.object_id, (30, 30))
        self.assertTrue(settled.success, settled.detail)
        self.assertTrue(settled.on_table)

    def test_tipped_tall_cube_resting_on_table_passes_on_table(self):
        sim = TableSim([("tall-cube", "red", 30, 30, 10)])
        try:
            obj = sim.objects[0]
            self._place(sim, obj, 30, 30, 2.5, euler=(math.pi / 2, 0, 0))
            tipped = verify_placement(sim, obj.object_id, (30, 30))
            self.assertTrue(tipped.on_table)
            self.assertTrue(tipped.success, tipped.detail)
            self._place(sim, obj, 30, 30, 5.0)
            upright = verify_placement(sim, obj.object_id, (30, 30))
            self.assertTrue(upright.on_table)
            self.assertTrue(upright.success, upright.detail)
        finally:
            sim.close()

    def test_released_requires_no_constraint_at_both_levels(self):
        obj = self.sim.objects[0]
        target = (obj.spawn_x_cm, obj.spawn_y_cm)
        self.sim.held = obj
        for level in ("strict", "catalog"):
            held = verify_placement(self.sim, obj.object_id, target, level=level)
            self.assertFalse(held.released)
            self.assertFalse(held.success)
        self.sim.held = None
        self.sim._grasp_constraint = 999
        for level in ("strict", "catalog"):
            constrained = verify_placement(self.sim, obj.object_id, target, level=level,
                                           settle_steps=0)
            self.assertFalse(constrained.released)
            self.assertFalse(constrained.success)
        self.sim._grasp_constraint = None

    def test_invalid_level_and_negative_settle_raise(self):
        obj = self.sim.objects[0]
        with self.assertRaises(ValueError):
            verify_placement(self.sim, obj.object_id, (30, 30), level="bogus")
        with self.assertRaises(ValueError):
            verify_placement(self.sim, obj.object_id, (30, 30), settle_steps=-1)
        with self.assertRaises(ValueError):
            verify_placement(self.sim, obj.object_id, (30, 30), tolerance_cm=-1)
        with self.assertRaises(ValueError):
            verify_placement(self.sim, obj.object_id, (30, 30), height_tolerance_cm=-1)
        with self.assertRaises(ValueError) as caught:
            verify_placement(self.sim, "no-such-cube", (30, 30), settle_steps=0)
        # #143: the quoted form restored from the pre-oracle catalog message.
        self.assertEqual(str(caught.exception), "unknown object_id: 'no-such-cube'")

    def test_explicit_tolerance_override_is_recorded_separately_from_level(self):
        # #143: level records the requested level; tolerance_cm records the
        # window actually applied, so an explicit override cannot be misread
        # from the level alone.
        obj = self.sim.objects[0]
        self._place(self.sim, obj, 34, 30, 2.5)  # 4 cm from target
        overridden = verify_placement(
            self.sim, obj.object_id, (30, 30), level="catalog", tolerance_cm=3.0, settle_steps=0)
        self.assertEqual(overridden.level, "catalog")
        self.assertEqual(overridden.tolerance_cm, 3.0)
        self.assertFalse(overridden.at_target)
        widened = verify_placement(
            self.sim, obj.object_id, (30, 30), level="strict", tolerance_cm=5.0, settle_steps=0)
        self.assertEqual(widened.level, "strict")
        self.assertEqual(widened.tolerance_cm, 5.0)
        self.assertTrue(widened.at_target)
        defaulted = verify_placement(self.sim, obj.object_id, (30, 30), settle_steps=0)
        self.assertEqual((defaulted.level, defaulted.tolerance_cm), ("strict", 3.0))

    def test_getaabb_backend_error_propagates_instead_of_falling_back(self):
        # #143: only the missing-capability AttributeError degrades to the
        # centre-z fallback; a real backend failure must not be silently
        # judged by the upright formula.
        class StubPhysics:
            def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
                return (WORKSPACE_ORIGIN_M[0] + 0.30, WORKSPACE_ORIGIN_M[1] + 0.30,
                        TABLE_Z_M + 0.025), (0, 0, 0, 1)

            def getBaseVelocity(self, body_id, physicsClientId=None):
                return (0, 0, 0), (0, 0, 0)

            def getAABB(self, body_id, link_index, physicsClientId=None):
                raise RuntimeError("backend AABB exploded")

        stub = SimpleNamespace(
            objects=[SimpleNamespace(object_id="stub-cube", body_id=1, height_cm=5.0)],
            p=StubPhysics(), client=0, table_z=TABLE_Z_M, held=None, _grasp_constraint=None,
        )
        with self.assertRaises(RuntimeError):
            verify_placement(stub, "stub-cube", (30, 30), settle_steps=0)

    def test_on_table_falls_back_to_centre_z_without_getaabb(self):
        # Stub sims without getAABB use the old upright centre-z formula.
        class StubPhysics:
            def __init__(self, pos):
                self.pos = pos

            def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
                return self.pos, (0, 0, 0, 1)

            def getBaseVelocity(self, body_id, physicsClientId=None):
                return (0, 0, 0), (0, 0, 0)

            def getAABB(self, body_id, link_index, physicsClientId=None):
                raise AttributeError("stub physics has no AABB")

        def stub_sim(centre_z_cm):
            obj = SimpleNamespace(object_id="stub-cube", body_id=1, height_cm=5.0)
            pos = (WORKSPACE_ORIGIN_M[0] + 0.30, WORKSPACE_ORIGIN_M[1] + 0.30,
                   TABLE_Z_M + centre_z_cm / 100)
            return SimpleNamespace(objects=[obj], p=StubPhysics(pos), client=0,
                                   table_z=TABLE_Z_M, held=None, _grasp_constraint=None)

        resting = verify_placement(stub_sim(2.5), "stub-cube", (30, 30), settle_steps=0)
        self.assertTrue(resting.on_table)
        self.assertTrue(resting.success, resting.detail)
        airborne = verify_placement(stub_sim(12.5), "stub-cube", (30, 30), settle_steps=0)
        self.assertFalse(airborne.on_table)
        self.assertFalse(airborne.success)

    def test_stub_sim_without_step_or_getaabb_settles_through_its_own_physics(self):
        # A stub exposing neither ``_step`` nor ``getAABB``: the settle loop
        # still advances the stub's physics directly (every step addressed to
        # the stub's client, PLACEMENT_SETTLE_STEPS times by default), and
        # the on-table check then takes the centre-z fallback. Deleting the
        # loop body, or stepping the wrong client, fails here.
        steps = []

        class StubPhysics:
            def stepSimulation(self, physicsClientId=None):
                steps.append(physicsClientId)

            def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
                return (WORKSPACE_ORIGIN_M[0] + 0.30, WORKSPACE_ORIGIN_M[1] + 0.30,
                        TABLE_Z_M + 0.025), (0, 0, 0, 1)

            def getBaseVelocity(self, body_id, physicsClientId=None):
                return (0, 0, 0), (0, 0, 0)

        stub = SimpleNamespace(
            objects=[SimpleNamespace(object_id="stub-cube", body_id=1, height_cm=5.0)],
            p=StubPhysics(), client="stub-client", table_z=TABLE_Z_M, held=None, _grasp_constraint=None,
        )
        self.assertNotIn("_step", vars(stub))

        settled = verify_placement(stub, "stub-cube", (30, 30))

        self.assertEqual(steps, ["stub-client"] * PLACEMENT_SETTLE_STEPS)
        self.assertTrue(settled.on_table)
        self.assertTrue(settled.stationary)
        self.assertTrue(settled.success, settled.detail)
        steps.clear()
        verify_placement(stub, "stub-cube", (30, 30), settle_steps=0)
        self.assertEqual(steps, [])

    def test_stub_sim_without_any_step_surface_skips_settle(self):
        # #141: a stub exposing neither _step nor stepSimulation (and no
        # getAABB) must not crash at the default settle -- the settle is
        # skipped (snapshot) and on_table takes the centre-z fallback, the
        # same degradation the getAABB fallback already gave.
        class StubPhysics:
            def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
                return (WORKSPACE_ORIGIN_M[0] + 0.30, WORKSPACE_ORIGIN_M[1] + 0.30,
                        TABLE_Z_M + 0.025), (0, 0, 0, 1)

            def getBaseVelocity(self, body_id, physicsClientId=None):
                return (0, 0, 0), (0, 0, 0)

        stub = SimpleNamespace(
            objects=[SimpleNamespace(object_id="stub-cube", body_id=1, height_cm=5.0)],
            p=StubPhysics(), client=0, table_z=TABLE_Z_M, held=None, _grasp_constraint=None,
        )
        self.assertFalse(hasattr(stub.p, "stepSimulation"))
        self.assertFalse(hasattr(stub.p, "getAABB"))

        settled = verify_placement(stub, "stub-cube", (30, 30))  # default settle_steps

        self.assertTrue(settled.on_table)
        self.assertTrue(settled.success, settled.detail)

    def test_move_result_reports_measured_end_effector_error(self):
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        self.assertIn("position error", result.detail)
        state = self.sim.p.getLinkState(self.sim.robot, self.sim.ee_link,
                                        computeForwardKinematics=True,
                                        physicsClientId=self.sim.client)
        target = (0.15 + .35, -.3 + .16, self.sim.table_z + .15 - .02)
        self.assertLessEqual(sum((a - b) ** 2 for a, b in zip(state[4], target)) ** .5,
                             self.sim.move_tolerance_m)

    def test_empty_grasp_is_reported_as_failure(self):
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertFalse(result.accepted)
        self.assertIn("grasp failed", result.detail)
        self.assertIsNone(self.sim.held)

    def test_verifier_uses_physics_state_for_release_and_placement(self):
        obj = self.sim.objects[0]
        initial = verify_placement(self.sim, obj.object_id, (obj.spawn_x_cm, obj.spawn_y_cm))
        self.assertTrue(initial.success, initial.detail)
        self.assertTrue(initial.released)
        misplaced = verify_placement(self.sim, obj.object_id, (5, 55))
        self.assertFalse(misplaced.success)
        self.assertFalse(misplaced.at_target)

    def test_verifier_rejects_object_that_is_still_held(self):
        obj = self.sim.objects[0]
        self.sim.held = obj
        outcome = verify_placement(self.sim, obj.object_id, (obj.spawn_x_cm, obj.spawn_y_cm))
        self.assertFalse(outcome.success)
        self.assertFalse(outcome.released)

    def test_verifier_state_across_double_close(self):
        obj = self.sim.objects[0]
        for pose in ((35, 16, 15), (35, 16, 5)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertTrue(result.accepted, result.detail)
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertTrue(result.accepted, result.detail)
        rejected = self.sim.execute(Action("gripper", state="closed"))
        self.assertFalse(rejected.accepted)
        self.assertIn("already holding", rejected.detail)
        held_outcome = verify_placement(self.sim, obj.object_id, (35, 16))
        self.assertFalse(held_outcome.released)
        self.assertFalse(held_outcome.success)
        opened = self.sim.execute(Action("gripper", state="open"))
        self.assertTrue(opened.accepted, opened.detail)
        # Retreat straight up first so the open fingers clear the falling cube.
        for pose in ((35, 16, 25), (5, 55, 25)):
            result = self.sim.execute(Action("move", *pose))
            self.assertTrue(result.accepted, result.detail)
        pos, _ = self.sim.p.getBasePositionAndOrientation(obj.body_id, physicsClientId=self.sim.client)
        actual_xy = ((pos[0] - 0.15) * 100, (pos[1] + 0.3) * 100)
        released_outcome = verify_placement(self.sim, obj.object_id, actual_xy)
        self.assertTrue(released_outcome.released)
        dragged = verify_placement(self.sim, obj.object_id, (5, 55))
        self.assertFalse(dragged.success)


class NeutralVerificationTests(unittest.TestCase):
    def test_verify_placement_uses_neutral_methods_without_pybullet_p_attribute(self):
        steps = []

        class NeutralSim:
            table_z = TABLE_Z_M
            held = None
            grasp_constraint_active = False

            def __init__(self):
                self.objects = [SimpleNamespace(object_id="blue-cube", body_id=42, height_cm=5.0)]

            def _step(self, count):
                steps.append(count)

            def get_body_pose(self, body_id):
                assert body_id == 42
                return (WORKSPACE_ORIGIN_M[0] + 0.30, WORKSPACE_ORIGIN_M[1] + 0.30, TABLE_Z_M + 0.025), (0, 0, 0, 1)

            def get_body_velocity(self, body_id):
                assert body_id == 42
                return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

            def get_body_aabb(self, body_id):
                assert body_id == 42
                return (0.0, 0.0, TABLE_Z_M), (0.05, 0.05, TABLE_Z_M + 0.05)

        sim = NeutralSim()
        outcome = verify_placement(sim, "blue-cube", (30.0, 30.0), settle_steps=10)
        self.assertTrue(outcome.success, outcome.detail)
        self.assertEqual(steps, [10])
        sim.grasp_constraint_active = True
        held = verify_placement(sim, "blue-cube", (30.0, 30.0), settle_steps=0)
        self.assertFalse(held.released)
        self.assertFalse(held.success)

    def test_tablesim_get_body_aabb_returns_world_bounds_and_rejects_unknown_id(self):
        sim = TableSim()
        try:
            aabb_min, aabb_max = sim.get_body_aabb(sim.objects[0].body_id)
            self.assertEqual(len(aabb_min), 3)
            self.assertEqual(len(aabb_max), 3)
            self.assertLess(aabb_min[2], aabb_max[2])
            self.assertAlmostEqual(aabb_min[2], sim.table_z, delta=0.01)
            with self.assertRaisesRegex(ValueError, "unknown body_id"):
                sim.get_body_aabb(999999)
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
