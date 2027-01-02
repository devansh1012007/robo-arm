"""Regression tests for Wave 2 factory, settings, constants, and state hardening."""
from __future__ import annotations

import unittest

from roboarm.backends import SIMULATOR_METADATA_KEYS, simulator_metadata
from roboarm.constants import COLORS
from roboarm.settings import CoppeliaSettings
from roboarm.state import ObjectState, SimState
from roboarm.types import CameraInfo


def _make_camera_info(**overrides) -> CameraInfo:
    defaults = dict(
        width=64,
        height=48,
        near_m=0.05,
        far_m=3.0,
        view_matrix=(1.0,) * 16,
        projection_matrix=(1.0,) * 16,
        eye_m=(0.0, 0.0, 1.0),
        target_m=(0.0, 0.0, 0.0),
        fov_deg=60.0,
        table_z_m=0.625,
        workspace_origin_m=(0.15, -0.3),
    )
    defaults.update(overrides)
    return CameraInfo(**defaults)


def _make_object_state(**overrides) -> ObjectState:
    defaults = dict(
        body_id=1,
        object_id="blue-cube",
        color="blue",
        position_m=(0.2, 0.0, 0.65),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        held=False,
    )
    defaults.update(overrides)
    return ObjectState(**defaults)


def _make_sim_state(**overrides) -> SimState:
    defaults = dict(
        backend="pybullet",
        physics_engine="bullet",
        sim_time_s=0.0,
        step_count=0,
        joint_positions_rad=(0.0,) * 7,
        finger_positions=(0.04, 0.04),
        ee_position_m=(0.3, 0.0, 0.8),
        ee_quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        objects=(),
        held_id=None,
    )
    defaults.update(overrides)
    return SimState(**defaults)


class Wave2FactorySettingsTests(unittest.TestCase):
    def test_coppelia_settings_strips_whitespace(self):
        cfg = CoppeliaSettings(
            host="  127.0.0.1  ",
            port=23000,
            engine="  Bullet  ",
            coppelia_bin="  /opt/CoppeliaSim/coppeliaSim.sh  ",
        )
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.engine, "bullet")
        self.assertEqual(cfg.coppelia_bin, "/opt/CoppeliaSim/coppeliaSim.sh")

    def test_coppelia_settings_rejects_whitespace_only_host_and_engine(self):
        with self.assertRaises(ValueError):
            CoppeliaSettings(host="   ")
        with self.assertRaises(ValueError):
            CoppeliaSettings(engine="   ")

    def test_colors_mapping_is_immutable(self):
        with self.assertRaises(TypeError):
            COLORS["purple"] = ((0.5, 0.0, 0.5, 1.0), (128, 0, 128))  # type: ignore[index]
        with self.assertRaises(TypeError):
            COLORS["blue"] = ((0.0, 0.0, 0.0, 1.0), (0, 0, 0))  # type: ignore[index]

    def test_object_state_rejects_bool_body_id(self):
        for bad in (True, False):
            with self.subTest(body_id=bad):
                with self.assertRaises(ValueError):
                    _make_object_state(body_id=bad)

    def test_sim_state_rejects_bool_step_count_and_held_id(self):
        for bad in (True, False):
            with self.subTest(field="step_count", value=bad):
                with self.assertRaises(ValueError):
                    _make_sim_state(step_count=bad)
            with self.subTest(field="held_id", value=bad):
                with self.assertRaises(ValueError):
                    _make_sim_state(held_id=bad)
        state = _make_sim_state(held_id=2, step_count=10)
        self.assertEqual(state.held_id, 2)
        self.assertEqual(state.step_count, 10)

    def test_camera_info_rejects_bool_and_non_positive_dimensions(self):
        for field in ("width", "height"):
            for bad in (True, False, 0, -10):
                with self.subTest(field=field, value=bad):
                    with self.assertRaises(ValueError):
                        _make_camera_info(**{field: bad})
        info = _make_camera_info(width=320, height=240)
        self.assertEqual((info.width, info.height), (320, 240))

    def test_simulator_metadata_pybullet_and_coppeliasim(self):
        pb = simulator_metadata("pybullet")
        self.assertEqual(tuple(pb.keys()), SIMULATOR_METADATA_KEYS)
        self.assertEqual(pb["sim_backend"], "pybullet")
        self.assertEqual(pb["physics_engine"], "bullet")

        cs = simulator_metadata("coppeliasim", settings=CoppeliaSettings(engine="  Bullet  "))
        self.assertEqual(tuple(cs.keys()), SIMULATOR_METADATA_KEYS)
        self.assertEqual(cs["sim_backend"], "coppeliasim")
        self.assertIsNone(cs["simulator_version"])
        self.assertEqual(cs["physics_engine"], "bullet")

        with self.assertRaises(ValueError):
            simulator_metadata("unknown_backend")


if __name__ == "__main__":
    unittest.main()
