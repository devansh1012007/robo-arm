"""Wave 3 regression tests for simulator backends and shared stdlib helpers."""
from __future__ import annotations

import ast
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from roboarm import coppelia_sim
from roboarm.backends import common
from roboarm.backends.coppelia import sim as coppelia_impl
from roboarm.backends.coppelia.sim import CoppeliaTableSim, _CoppeliaSession, engine_code
from roboarm.backends.pybullet.camera import BulletCamera
from roboarm.backends.pybullet.sim import TableSim
from roboarm.types import Action
from tests.test_coppelia_sim import APP_DIR, FakeRemoteClient


REPO_ROOT = Path(__file__).resolve().parents[2]


class _IndexLike:
    def __init__(self, value: int):
        self._value = value

    def __index__(self) -> int:
        return self._value


class CommonHelpersTests(unittest.TestCase):
    def test_common_module_uses_only_stdlib_imports(self):
        tree = ast.parse((REPO_ROOT / "src" / "backend" / "roboarm" / "backends" / "common.py").read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("numpy", "pybullet", "pybullet_data", "coppeliasim_zmqremoteapi_client"):
            self.assertNotIn(forbidden, imported)

    def test_coerce_body_id(self):
        self.assertEqual(common._coerce_body_id(0), 0)
        self.assertEqual(common._coerce_body_id(42), 42)
        self.assertEqual(common._coerce_body_id(np.int64(7)), 7)
        self.assertEqual(common._coerce_body_id(_IndexLike(9)), 9)
        for bad in (True, False, np.bool_(True), np.bool_(False), 1.0, 1.5, "1", None, []):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                common._coerce_body_id(bad)

    def test_is_real_not_bool(self):
        for good in (0, 1, -3.5, np.int32(4), np.float64(2.25)):
            self.assertTrue(common._is_real_not_bool(good), f"should accept {good!r}")
        for bad in (True, False, np.bool_(True), np.bool_(False), "1.0", None, 1 + 2j):
            self.assertFalse(common._is_real_not_bool(bad), f"should reject {bad!r}")

    def test_validate_step_count(self):
        self.assertEqual(common._validate_step_count(0), 0)
        self.assertEqual(common._validate_step_count(120), 120)
        self.assertEqual(common._validate_step_count(np.int64(5)), 5)
        self.assertEqual(common._validate_step_count(_IndexLike(3)), 3)
        for bad in (True, False, np.bool_(True), -1, 1.5, "3", None):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                common._validate_step_count(bad)


class CoppeliaWave3Tests(unittest.TestCase):
    def _make_sim(self) -> CoppeliaTableSim:
        return CoppeliaTableSim(client=FakeRemoteClient(app_dir=APP_DIR), engine="mujoco")

    def test_body_methods_reject_invalid_body_id(self):
        sim = self._make_sim()
        try:
            for bad in (True, False, np.bool_(True), 1.5, "1", None):
                with self.assertRaises(ValueError):
                    sim.get_body_pose(bad)
                with self.assertRaises(ValueError):
                    sim.get_body_velocity(bad)
                with self.assertRaises(ValueError):
                    sim.get_body_aabb(bad)
        finally:
            sim.close()

    def test_closed_sim_rejects_operations(self):
        sim = self._make_sim()
        body_id = sim.objects[0].body_id
        sim.close()
        checks = (
            ("read_state", lambda: sim.read_state()),
            ("capture", lambda: sim.capture()),
            ("execute", lambda: sim.execute(Action("gripper", state="open"))),
            ("get_body_pose", lambda: sim.get_body_pose(body_id)),
            ("get_body_velocity", lambda: sim.get_body_velocity(body_id)),
            ("get_body_aabb", lambda: sim.get_body_aabb(body_id)),
        )
        for op_name, fn in checks:
            with self.assertRaisesRegex(RuntimeError, f"cannot {op_name} a closed CoppeliaTableSim"):
                fn()

    def test_teardown_clears_shim_robot_state(self):
        sim = self._make_sim()
        self.assertIsNotNone(sim.p._robot_root)
        self.assertTrue(sim.p._robot_shapes)
        sim.close()
        self.assertIsNone(sim.p._robot_root)
        self.assertEqual(sim.p._robot_shapes, set())

    def test_set_gravity_validates_before_calling_setter(self):
        setter = mock.Mock()
        fake_sim = mock.Mock(arrayparam_gravity=9, setArrayParam=setter, getArrayParam=lambda _p: [0.0, 0.0, -9.81])
        session = _CoppeliaSession()
        session.sim = fake_sim
        for bad in (
            (0.0, -9.81),
            (0.0, 0.0, -9.81, 0.0),
            (True, 0.0, -9.81),
            (0.0, np.bool_(False), -9.81),
            (0.0, 0.0, float("nan")),
            (0.0, float("inf"), -9.81),
            (0.0, 0.0, float("-inf")),
        ):
            with self.assertRaises(ValueError, msg=f"should reject gravity={bad!r}"):
                session.set_gravity(bad)
        setter.assert_not_called()

    def test_execute_move_rejects_bool_and_non_finite_coords(self):
        sim = self._make_sim()
        try:
            for bad_coords in (
                (True, 20.0, 10.0),
                (20.0, np.bool_(True), 10.0),
                (20.0, 20.0, float("nan")),
                (float("inf"), 20.0, 10.0),
                (20.0, float("-inf"), 10.0),
            ):
                res = sim.execute(Action("move", x_cm=bad_coords[0], y_cm=bad_coords[1], z_cm=bad_coords[2]))
                self.assertFalse(res.accepted, f"should reject {bad_coords!r}")
                self.assertIn("finite numeric", res.detail)
        finally:
            sim.close()

    def test_init_catches_base_exception_and_cleans_up(self):
        client = FakeRemoteClient(app_dir=APP_DIR)
        with mock.patch.object(CoppeliaTableSim, "_build", side_effect=KeyboardInterrupt("interrupted")), \
             mock.patch.object(CoppeliaTableSim, "_teardown") as teardown:
            with self.assertRaises(KeyboardInterrupt):
                CoppeliaTableSim(client=client, engine="mujoco")
            teardown.assert_called_once()

    def test_step_rejects_invalid_counts(self):
        sim = self._make_sim()
        try:
            for bad in (True, False, np.bool_(True), -1, 1.5, "2", None):
                with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                    sim._step(bad)
        finally:
            sim.close()

    def test_explicit_all_does_not_leak_stdlib_or_numpy(self):
        self.assertTrue(hasattr(coppelia_impl, "__all__"))
        self.assertTrue(hasattr(coppelia_sim, "__all__"))
        self.assertEqual(coppelia_sim.__all__, coppelia_impl.__all__)
        ns: dict[str, object] = {}
        exec("from roboarm.coppelia_sim import *", ns)
        for leaked in ("os", "socket", "subprocess", "shutil", "signal", "np"):
            self.assertNotIn(leaked, ns)
        self.assertIn("CoppeliaTableSim", ns)
        self.assertIn("engine_code", ns)

    def test_engine_code_docstring_uses_lowercase_names(self):
        doc = engine_code.__doc__ or ""
        self.assertIn('"mujoco"', doc)
        self.assertIn('"bullet"', doc)
        self.assertNotIn('"MuJoCo"', doc)
        self.assertNotIn('"Bullet"', doc)


class PyBulletWave3Tests(unittest.TestCase):
    def test_table_sim_reuses_common_coerce_body_id(self):
        self.assertFalse(hasattr(TableSim, "_coerce_body_id"))

    def test_execute_move_rejects_bool_and_non_finite_coords(self):
        sim = TableSim(gui=False)
        try:
            for bad_coords in (
                (True, 20.0, 10.0),
                (20.0, np.bool_(False), 10.0),
                (20.0, 20.0, float("nan")),
                (float("inf"), 20.0, 10.0),
                (20.0, float("-inf"), 10.0),
            ):
                res = sim.execute(Action("move", x_cm=bad_coords[0], y_cm=bad_coords[1], z_cm=bad_coords[2]))
                self.assertFalse(res.accepted, f"should reject {bad_coords!r}")
                self.assertIn("finite numeric", res.detail)
        finally:
            sim.close()

    def test_step_rejects_invalid_counts(self):
        sim = TableSim(gui=False)
        try:
            for bad in (True, False, np.bool_(True), -1, 1.5, "2", None):
                with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                    sim._step(bad)
        finally:
            sim.close()

    def test_close_clears_grasp_state(self):
        sim = TableSim(gui=False)
        sim._grasp_constraint = 123
        sim.held = sim.objects[0]
        sim.close()
        self.assertIsNone(sim._grasp_constraint)
        self.assertIsNone(sim.held)

    def test_init_catches_base_exception_and_closes(self):
        with mock.patch.object(TableSim, "_reset_arm", side_effect=KeyboardInterrupt("interrupted")), \
             mock.patch.object(TableSim, "close") as close_mock:
            with self.assertRaises(KeyboardInterrupt):
                TableSim(gui=False)
            close_mock.assert_called_once()


class BulletCameraWave3Tests(unittest.TestCase):
    def test_camera_rejects_bool_and_invalid_fov(self):
        for kwargs in (
            {"near_m": True, "far_m": 2.0},
            {"near_m": np.bool_(True), "far_m": 2.0},
            {"near_m": 0.05, "far_m": True},
            {"near_m": 0.05, "far_m": np.bool_(True)},
            {"fov_deg": True},
            {"fov_deg": np.bool_(True)},
            {"fov_deg": 0.0},
            {"fov_deg": -30.0},
            {"fov_deg": 180.0},
            {"fov_deg": 200.0},
            {"fov_deg": float("nan")},
            {"fov_deg": float("inf")},
        ):
            with self.assertRaises(ValueError, msg=f"should reject {kwargs!r}"):
                BulletCamera(0, **kwargs)


if __name__ == "__main__":
    unittest.main()
