"""Wave 2 regression tests for perception, verification, and scenarios hardening."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from roboarm import perception
from roboarm.scenarios import evaluate_placement, make_scenario
from roboarm.types import CameraFrame, CameraInfo, ObjectEstimate
from roboarm.verification import verify_placement


def _make_camera(*, near_m: float = 0.05, far_m: float = 2.0) -> CameraInfo:
    eye = np.eye(4, dtype=np.float64)
    return CameraInfo(
        width=4,
        height=4,
        fov_deg=60.0,
        near_m=near_m,
        far_m=far_m,
        view_matrix=tuple(eye.ravel(order="F")),
        projection_matrix=tuple(eye.ravel(order="F")),
        eye_m=(0.0, 0.0, 1.0),
        target_m=(0.0, 0.0, 0.0),
        table_z_m=0.625,
        workspace_origin_m=(0.15, -0.3),
    )


def _make_frame(
    *,
    rgb_shape: tuple[int, ...] = (4, 4, 3),
    depth_shape: tuple[int, ...] = (4, 4),
    seg_shape: tuple[int, ...] = (4, 4),
    near_m: float = 0.05,
    far_m: float = 2.0,
    auxiliary_frames: tuple[CameraFrame, ...] = (),
) -> CameraFrame:
    return CameraFrame(
        frame_id=0,
        captured_at=0.0,
        rgb=np.zeros(rgb_shape, dtype=np.uint8),
        depth_m=np.full(depth_shape, 0.5, dtype=np.float32),
        segmentation_ids=np.full(seg_shape, perception.BACKGROUND_SEGMENTATION_ID, dtype=np.int32),
        camera=_make_camera(near_m=near_m, far_m=far_m),
        auxiliary_frames=auxiliary_frames,
    )


def _est(
    body_id: int,
    *,
    depth_valid: bool,
    visible_px: int,
    source_frame: str,
    bbox_px: tuple[int, int, int, int] = (0, 0, 10, 10),
) -> ObjectEstimate:
    return ObjectEstimate(
        object_id=f"body-{body_id}",
        color="red",
        x_cm=10.0,
        y_cm=10.0,
        height_cm=5.0,
        width_cm=5.0,
        confidence=0.5,
        depth_valid=depth_valid,
        segmentation_id=body_id,
        visible_px=visible_px,
        source_frame=source_frame,
        bbox_px=bbox_px,
        depth_valid_fraction=1.0 if depth_valid else 0.2,
        median_surface_height_cm=2.5,
    )


class _StubSim:
    def __init__(
        self,
        *,
        pos=(0.45, 0.0, 0.65),
        linear=(0.0, 0.0, 0.0),
        angular=(0.0, 0.0, 0.0),
        aabb_min_z=0.625,
        table_z=0.625,
        workspace_origin_m=(0.15, -0.3),
        width_cm=60.0,
        height_cm=60.0,
    ):
        self.objects = [SimpleNamespace(object_id="red-cube", body_id=1, height_cm=5.0)]
        self.held = None
        self.grasp_constraint_active = False
        self.table_z = table_z
        self.workspace_origin_m = workspace_origin_m
        self.width_cm = width_cm
        self.height_cm = height_cm
        self._pos = pos
        self._linear = linear
        self._angular = angular
        self._aabb_min_z = aabb_min_z
        self.steps = 0

    def _step(self, count: int) -> None:
        self.steps += count

    def get_body_pose(self, body_id: int):
        return self._pos, (0.0, 0.0, 0.0, 1.0)

    def get_body_velocity(self, body_id: int):
        return self._linear, self._angular

    def get_body_aabb(self, body_id: int):
        return (self._pos[0] - 0.025, self._pos[1] - 0.025, self._aabb_min_z), (
            self._pos[0] + 0.025,
            self._pos[1] + 0.025,
            self._aabb_min_z + 0.05,
        )


class PerceptionHardeningTests(unittest.TestCase):
    def test_primary_none_prefers_depth_valid_aux_over_larger_invalid_aux(self):
        primary_frame = _make_frame(auxiliary_frames=(_make_frame(), _make_frame()))
        invalid_big = _est(7, depth_valid=False, visible_px=500, source_frame="wrist")
        valid_small = _est(7, depth_valid=True, visible_px=12, source_frame="wrist")
        with patch.object(
            perception,
            "_estimates_from_frame",
            side_effect=[{}, {7: invalid_big}, {7: valid_small}],
        ):
            obs = perception.perceive(primary_frame)
        self.assertEqual(len(obs.objects), 1)
        self.assertIs(obs.objects[0], valid_small)

    def test_unhealthy_invalid_primary_loses_to_smaller_depth_valid_aux(self):
        primary_frame = _make_frame(auxiliary_frames=(_make_frame(),))
        invalid_primary = _est(3, depth_valid=False, visible_px=500, source_frame="primary")
        valid_aux = _est(3, depth_valid=True, visible_px=20, source_frame="wrist")
        with patch.object(
            perception,
            "_estimates_from_frame",
            side_effect=[{3: invalid_primary}, {3: valid_aux}],
        ):
            obs = perception.perceive(primary_frame)
        self.assertIs(obs.objects[0], valid_aux)

    def test_sliver_depth_valid_primary_beats_invalid_aux_but_loses_to_healthy_wrist_aux(self):
        primary_frame = _make_frame(auxiliary_frames=(_make_frame(),))
        sliver_primary = _est(
            4,
            depth_valid=True,
            visible_px=130,
            source_frame="primary",
            bbox_px=(0, 0, 4, 25),
        )
        invalid_aux = _est(4, depth_valid=False, visible_px=500, source_frame="wrist")
        with patch.object(
            perception,
            "_estimates_from_frame",
            side_effect=[{4: sliver_primary}, {4: invalid_aux}],
        ):
            obs = perception.perceive(primary_frame)
        self.assertIs(obs.objects[0], sliver_primary)

        healthy_wrist_aux = _est(
            4,
            depth_valid=True,
            visible_px=121,
            source_frame="wrist",
            bbox_px=(0, 0, 10, 10),
        )
        with patch.object(
            perception,
            "_estimates_from_frame",
            side_effect=[{4: sliver_primary}, {4: healthy_wrist_aux}],
        ):
            obs = perception.perceive(primary_frame)
        self.assertIs(obs.objects[0], healthy_wrist_aux)

    def test_estimates_from_frame_rejects_bad_depth_range(self):
        for near_m, far_m in (
            (0.0, 2.0),
            (-0.1, 2.0),
            (2.0, 2.0),
            (2.5, 2.0),
            (float("nan"), 2.0),
            (0.1, float("inf")),
            (True, 2.0),
            (0.1, True),
            (False, 2.0),
        ):
            with self.subTest(near_m=near_m, far_m=far_m):
                with self.assertRaises(ValueError):
                    perception._estimates_from_frame(_make_frame(near_m=near_m, far_m=far_m), "primary")

    def test_estimates_from_frame_rejects_shape_mismatches(self):
        cases = (
            dict(seg_shape=(4, 4, 1)),
            dict(depth_shape=(3, 4)),
            dict(rgb_shape=(3, 4, 3)),
            dict(rgb_shape=(4,)),
            dict(rgb_shape=(4, 4)),
            dict(rgb_shape=(4, 4, 1)),
        )
        for kwargs in cases:
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    perception._estimates_from_frame(_make_frame(**kwargs), "primary")


class VerificationHardeningTests(unittest.TestCase):
    def test_rejects_invalid_target_xy_cm(self):
        sim = _StubSim()
        for bad_target in (
            None,
            "12",
            b"12",
            (10.0,),
            (10.0, 20.0, 30.0),
            (True, 20.0),
            (10.0, False),
            (float("nan"), 20.0),
            (10.0, float("inf")),
            ("10", 20.0),
            {0: 10.0, 1: 20.0},
            np.array([[10.0, 20.0]]),
            np.array([True, False]),
            (np.bool_(True), 20.0),
            np.array([float("nan"), 20.0]),
        ):
            with self.subTest(target=bad_target):
                with self.assertRaises(ValueError):
                    verify_placement(sim, "red-cube", bad_target)

    def test_accepts_list_target_xy_cm_and_respects_sim_origin(self):
        sim = _StubSim(pos=(1.2, 2.3, 0.65), workspace_origin_m=(1.0, 2.0))
        res = verify_placement(sim, "red-cube", [20, 30], settle_steps=0)
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.actual_xy_cm[0], 20.0)
        self.assertAlmostEqual(res.actual_xy_cm[1], 30.0)

    def test_accepts_numpy_target_xy_cm_and_real_scalars(self):
        sim = _StubSim(pos=(1.2, 2.3, 0.65), workspace_origin_m=(1.0, 2.0))
        for target in (
            np.array([20.0, 30.0], dtype=np.float64),
            np.array([20.0, 30.0], dtype=np.float32),
            (np.float32(20.0), np.int64(30)),
        ):
            with self.subTest(target=target):
                res = verify_placement(sim, "red-cube", target, settle_steps=0)
                self.assertTrue(res.success)
                self.assertAlmostEqual(res.actual_xy_cm[0], 20.0)
                self.assertAlmostEqual(res.actual_xy_cm[1], 30.0)

    def test_rejects_invalid_settle_steps(self):
        sim = _StubSim()
        for bad_steps in (True, False, -1, 1.5, "0"):
            with self.subTest(settle_steps=bad_steps):
                with self.assertRaises(ValueError):
                    verify_placement(sim, "red-cube", (30.0, 30.0), settle_steps=bad_steps)

    def test_out_of_workspace_xy_fails_on_table(self):
        # Object sits at workspace (-5, 30) cm with valid z on table plane.
        sim = _StubSim(pos=(0.10, 0.0, 0.65), workspace_origin_m=(0.15, -0.3), width_cm=60.0, height_cm=60.0)
        res = verify_placement(sim, "red-cube", (-5.0, 30.0), settle_steps=0)
        self.assertTrue(res.at_target)
        self.assertFalse(res.on_table)
        self.assertFalse(res.success)
        self.assertIn("on table", res.detail)

    def test_non_finite_pose_or_velocity_reports_explicit_detail(self):
        for kwargs in (
            dict(pos=(float("nan"), 0.0, 0.65)),
            dict(pos=(0.45, float("inf"), 0.65)),
            dict(linear=(0.0, float("nan"), 0.0)),
            dict(angular=(0.0, 0.0, float("inf"))),
            dict(aabb_min_z=float("nan")),
        ):
            with self.subTest(**kwargs):
                sim = _StubSim(**kwargs)
                res = verify_placement(sim, "red-cube", (30.0, 30.0), settle_steps=0)
                self.assertFalse(res.success)
                self.assertIn("non-finite pose/velocity", res.detail)


class ScenariosValidationTests(unittest.TestCase):
    def test_make_scenario_rejects_bool_and_non_numeric_variation(self):
        for bad_value in (True, False, "1.0", None, -0.1, float("nan"), float("inf"), 6.1):
            with self.subTest(variation_cm=bad_value):
                with self.assertRaises(ValueError):
                    make_scenario("two_object_sort", seed=0, variation_cm=bad_value)

    def test_evaluate_placement_rejects_bool_and_non_numeric_tolerance(self):
        sim = _StubSim()
        for bad_value in (True, False, "5.0", None, -1.0, float("nan"), float("inf")):
            with self.subTest(tolerance_cm=bad_value):
                with self.assertRaises(ValueError):
                    evaluate_placement(sim, "red-cube", (30.0, 30.0), tolerance_cm=bad_value, settle_steps=0)


if __name__ == "__main__":
    unittest.main()
