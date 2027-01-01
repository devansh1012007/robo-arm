"""Pure observation/action bridge tests for benchmarks.adapters (no simulation)."""
import math
import unittest

import numpy as np

from benchmarks.adapters import (
    WorkspaceTransform,
    absolute_xyz_action,
    calvin_observation,
    delta_xyz_action,
    gripper_action,
    libero_observation,
    maniskill_observation,
    observation_summary,
)
from roboarm.types import CameraFrame, CameraInfo, ObjectEstimate, Observation


def make_observation() -> Observation:
    info = CameraInfo(
        width=3, height=2, near_m=0.05, far_m=2.0,
        view_matrix=tuple(range(16)), projection_matrix=tuple(range(16)),
        eye_m=(0.45, 0, 1.35), target_m=(0.45, 0, 0.55), fov_deg=60,
        table_z_m=0.625, workspace_origin_m=(0.15, -0.3),
    )
    frame = CameraFrame(
        frame_id=7, captured_at=123.0,
        rgb=np.full((2, 3, 3), 128, dtype=np.uint8),
        depth_m=np.full((2, 3), 0.75, dtype=np.float64),
        segmentation_ids=np.full((2, 3), 5, dtype=np.int64),
        camera=info,
    )
    estimate = ObjectEstimate(
        object_id="blue", color="blue", x_cm=20.0, y_cm=20.0, height_cm=5.0,
        width_cm=4.0, confidence=0.9, depth_valid=True, segmentation_id=5,
    )
    return Observation(frame=frame, objects=(estimate,))


class BenchmarkAdapterTests(unittest.TestCase):
    def test_workspace_transform_maps_metres_to_workspace_centimetres(self):
        transform = WorkspaceTransform(origin_m=(0.15, -0.30, 0.625))
        self.assertEqual(transform.point((0.15, -0.30, 0.625)), (0.0, 0.0, 0.0))
        self.assertTrue(np.allclose(transform.point((0.45, 0.0, 0.675)), (30.0, 30.0, 5.0)))

    def test_workspace_transform_rejects_short_non_finite_and_out_of_bounds_points(self):
        transform = WorkspaceTransform(origin_m=(0.0, 0.0, 0.0))
        for bad in ((0.1, 0.1), (0.1, math.nan, 0.1), (0.1, 0.1, math.inf),
                    (-0.01, 0.1, 0.1), (0.61, 0.1, 0.1), (0.1, 0.1, 0.31)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    transform.point(bad)

    def test_workspace_transform_rejects_invalid_origin_and_scale_at_construction(self):
        for bad_origin in ((math.nan, 0, 0), (math.inf, 0, 0), (0, 0), (0, 0, 0, 9)):
            with self.subTest(origin=bad_origin):
                with self.assertRaisesRegex(ValueError, "origin"):
                    WorkspaceTransform(origin_m=bad_origin)
        for bad_scale in ((math.nan, 100, 100), (math.inf, 100, 100), (100, 100), (100, 100, 100, 9)):
            with self.subTest(scale=bad_scale):
                with self.assertRaisesRegex(ValueError, "scale"):
                    WorkspaceTransform(origin_m=(0, 0, 0), scale=bad_scale)
        for zero_scale in ((0, 100, 100), (100, 0, 100), (100, 100, 0)):
            with self.subTest(scale=zero_scale):
                with self.assertRaisesRegex(ValueError, "nonzero"):
                    WorkspaceTransform(origin_m=(0, 0, 0), scale=zero_scale)
        # A negative scale is a legitimate frame flip, not rejected.
        flipped = WorkspaceTransform(origin_m=(0.6, 0, 0), scale=(-100.0, 100.0, 100.0))
        self.assertTrue(np.allclose(flipped.point((0.45, 0.1, 0.1)), (15.0, 10.0, 10.0)))

    def test_delta_xyz_action_rejects_invalid_current_point(self):
        for bad_current in ((math.nan, 10, 10), (10, math.inf, 10), (10, 10, -math.inf),
                            (10, 10), (10, 10, 10, 10)):
            with self.subTest(current=bad_current):
                with self.assertRaisesRegex(ValueError, "current point"):
                    delta_xyz_action((0, 0, 0), bad_current)

    def test_absolute_xyz_action_ignores_orientation_tail(self):
        transform = WorkspaceTransform(origin_m=(0.15, -0.30, 0.625))
        action = absolute_xyz_action((0.45, 0.0, 0.675, 1.0, 2.0, 3.0), transform)
        self.assertEqual(action.kind, "move")
        self.assertTrue(np.allclose((action.x_cm, action.y_cm, action.z_cm), (30.0, 30.0, 5.0)))
        with self.assertRaises(ValueError):
            absolute_xyz_action((0.45, 0.0), transform)

    def test_delta_xyz_action_scales_metres_and_enforces_workspace_bounds(self):
        action = delta_xyz_action((0.01, -0.02, 0.0), (30, 30, 5))
        self.assertEqual((action.x_cm, action.y_cm, action.z_cm), (31.0, 28.0, 5.0))
        for bad in ((0.01, 0.02), (math.nan, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    delta_xyz_action(bad, (30, 30, 5))

    def test_gripper_action_threshold_and_finiteness(self):
        self.assertEqual(gripper_action(1).state, "open")
        self.assertEqual(gripper_action(0.01).state, "open")
        self.assertEqual(gripper_action(0).state, "closed")
        self.assertEqual(gripper_action(-1).state, "closed")
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    gripper_action(bad)

    def test_observation_adapters_expose_copied_arrays_under_suite_keys(self):
        obs = make_observation()
        libero = libero_observation(obs)
        self.assertEqual(libero["agentview_image"].shape, (2, 3, 3))
        self.assertEqual(libero["agentview_image"].dtype, np.uint8)
        self.assertEqual(libero["roboarm_depth_m"].dtype, np.float32)
        self.assertEqual(libero["roboarm_segmentation"].dtype, np.int32)
        self.assertEqual(libero["roboarm_objects"][0]["object_id"], "blue")

        calvin = calvin_observation(obs)
        self.assertEqual(calvin["rgb_obs"]["rgb_static"].shape, (2, 3, 3))
        self.assertEqual(calvin["depth_obs"]["depth_static"].shape, (2, 3))
        self.assertEqual(calvin["segmentation_static"].shape, (2, 3))

        maniskill = maniskill_observation(obs)
        camera = maniskill["sensor_data"]["base_camera"]
        self.assertEqual(camera["rgb"].shape, (2, 3, 3))
        self.assertEqual(camera["depth"].shape, (2, 3))
        self.assertEqual(camera["segmentation"].shape, (2, 3))

        # Adapters copy arrays; mutating a result must not corrupt the source frame.
        libero["agentview_image"][0, 0, 0] = 0
        self.assertEqual(int(obs.frame.rgb[0, 0, 0]), 128)

    def test_observation_summary_reports_shapes_and_object_count(self):
        summary = observation_summary(make_observation())
        self.assertEqual(summary["frame_id"], 7)
        self.assertEqual(summary["rgb_shape"], (2, 3, 3))
        self.assertEqual(summary["depth_shape"], (2, 3))
        self.assertEqual(summary["segmentation_shape"], (2, 3))
        self.assertEqual(summary["objects"], 1)


if __name__ == "__main__":
    unittest.main()
