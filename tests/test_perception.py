"""Wrist-fusion and estimate-semantics tests for roboarm.perception (#18/#19)."""
import unittest

import numpy as np

from roboarm.constants import (
    COLOR_MATCH_MAX_SQDIST,
    COLORS,
    TABLE_Z_M,
    WORKSPACE_HEIGHT_CM,
    WORKSPACE_ORIGIN_M,
    WORKSPACE_WIDTH_CM,
)
from roboarm.perception import BACKGROUND_SEGMENTATION_ID, _estimates_from_frame, perceive
from roboarm.sim import TableSim
from roboarm.types import Action, CameraFrame, CameraInfo, ObjectEstimate

_BLUE = COLORS["blue"][1]
_GREY = (128, 128, 128)


def _camera(width=40, height=40):
    identity = tuple(np.eye(4).flatten(order="F").tolist())
    return CameraInfo(
        width, height, 0.01, 2.0, identity, identity,
        (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 60.0, 0.0, (0.0, 0.0),
    )


def _frame(blocks=(), *, size=40, auxiliary_frames=(), frame_id=1):
    """Synthetic frame: grey background, identity camera, depth 0.5 m.

    Blocks are ``(body_id, row_slice, col_slice, rgb)`` rectangles.
    """
    rgb = np.full((size, size, 3), _GREY, dtype=np.uint8)
    depth = np.full((size, size), 0.5, dtype=np.float32)
    seg = np.zeros((size, size), dtype=np.int32)
    for body_id, rows, cols, color in blocks:
        seg[rows, cols] = body_id
        rgb[rows, cols] = color
    frame = CameraFrame(
        frame_id, 1.0, rgb, depth, seg, _camera(size, size),
        auxiliary_frames=tuple(auxiliary_frames),
    )
    return frame


def _seg_px(frame, body_id):
    return int(np.sum((frame.segmentation_ids & ((1 << 24) - 1)) == body_id))


class SyntheticPerceptionTests(unittest.TestCase):
    def test_healthy_primary_wins_even_when_wrist_has_more_pixels(self):
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(2, 14), slice(2, 14), _BLUE),), auxiliary_frames=(wrist,))
        estimates = [o for o in perceive(fused).objects if o.segmentation_id == 5]
        self.assertEqual(len(estimates), 1)
        self.assertEqual(estimates[0].source_frame, "primary")
        self.assertEqual(estimates[0].visible_px, 144)

    def test_degraded_primary_loses_to_wrist_with_more_valid_pixels(self):
        wrist = _frame(((5, slice(0, 8), slice(0, 8), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 3), slice(0, 3), _BLUE),), auxiliary_frames=(wrist,))
        estimates = [o for o in perceive(fused).objects if o.segmentation_id == 5]
        self.assertEqual(len(estimates), 1)
        self.assertEqual(estimates[0].source_frame, "wrist")
        self.assertEqual(estimates[0].visible_px, 64)

    def test_primary_wins_tie_when_both_degraded(self):
        block = (5, slice(0, 6), slice(0, 6), _BLUE)
        fused = _frame((block,), auxiliary_frames=(_frame((block,), frame_id=2),))
        estimates = [o for o in perceive(fused).objects if o.segmentation_id == 5]
        self.assertEqual(len(estimates), 1)
        self.assertEqual(estimates[0].source_frame, "primary")
        self.assertEqual(estimates[0].visible_px, 36)

    def test_wrist_only_object_is_emitted_and_primary_only_object_kept(self):
        wrist = _frame(((7, slice(0, 8), slice(0, 8), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 6), slice(0, 6), _BLUE),), auxiliary_frames=(wrist,))
        by_id = {o.segmentation_id: o for o in perceive(fused).objects}
        self.assertEqual(by_id[5].source_frame, "primary")
        self.assertEqual(by_id[7].source_frame, "wrist")
        self.assertEqual(by_id[7].visible_px, 64)

    def test_background_segmentation_id_is_skipped(self):
        # Real renderer background is -1, which masks to (1<<24)-1; also
        # paint the masked value directly. Both carry object-blue pixels
        # and valid depth, so only the explicit background skip rejects them.
        fused = _frame((
            (5, slice(0, 6), slice(0, 6), _BLUE),
            (-1, slice(10, 20), slice(0, 10), _BLUE),
            (BACKGROUND_SEGMENTATION_ID, slice(10, 20), slice(10, 20), _BLUE),
        ))
        estimates = perceive(fused).objects
        self.assertEqual([o.segmentation_id for o in estimates], [5])

    def test_confidence_and_depth_validity_reflect_valid_pixel_fraction(self):
        # 100 segmented px, only a 5x6 corner has usable depth; the rest
        # sit at the far plane (clamped) and must not count as valid.
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        frame.depth_m[5:10, :] = 2.0
        frame.depth_m[0:5, 6:10] = 2.0
        estimate = next(o for o in perceive(frame).objects if o.segmentation_id == 5)
        self.assertEqual(estimate.visible_px, 30)
        self.assertAlmostEqual(estimate.depth_valid_fraction, 0.3)
        self.assertFalse(estimate.depth_valid)
        # min(1, 30/100) * 0.3 * min(1, aspect/0.5) with aspect 5/6 -> 0.09.
        self.assertAlmostEqual(estimate.confidence, 0.09, places=6)

    def test_sliver_bbox_penalises_confidence(self):
        frame = _frame(((5, slice(0, 10), slice(0, 2), _BLUE),))
        estimate = next(o for o in perceive(frame).objects if o.segmentation_id == 5)
        self.assertEqual(estimate.visible_px, 20)
        self.assertEqual(estimate.bbox_px, (0, 0, 1, 9))
        self.assertTrue(estimate.depth_valid)
        # min(1, 20/100) * 1.0 * min(1, 0.2/0.5) = 0.08.
        self.assertAlmostEqual(estimate.confidence, 0.08, places=6)

    def test_healthy_estimate_diagnostics_and_legacy_constructor_defaults(self):
        frame = _frame(((5, slice(2, 14), slice(2, 14), _BLUE),))
        estimate = next(o for o in perceive(frame).objects if o.segmentation_id == 5)
        self.assertEqual(estimate.visible_px, 144)
        self.assertEqual(estimate.source_frame, "primary")
        self.assertEqual(estimate.bbox_px, (2, 2, 13, 13))
        self.assertEqual(estimate.depth_valid_fraction, 1.0)
        self.assertTrue(estimate.depth_valid)
        self.assertAlmostEqual(estimate.confidence, 1.0)

        legacy = ObjectEstimate("body-5", "blue", 1, 2, 3, 4, 0.5, True, 5)
        self.assertEqual(legacy.visible_px, 0)
        self.assertEqual(legacy.source_frame, "primary")
        self.assertIsNone(legacy.bbox_px)
        self.assertEqual(legacy.depth_valid_fraction, 1.0)

    def _body5(self, frame):
        estimates = [o for o in perceive(frame).objects if o.segmentation_id == 5]
        self.assertEqual(len(estimates), 1)
        return estimates[0]

    def test_aspect_sliver_primary_loses_to_larger_wrist(self):
        # 10x21=210 valid px, aspect 10/21<0.5, dvf=1.0: >=100px alone must not win.
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 10), slice(0, 21), _BLUE),), auxiliary_frames=(wrist,))
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertEqual(estimate.visible_px, 400)

    def test_aspect_sliver_primary_beats_smaller_wrist(self):
        # Same 210px sliver: unhealthy, but degraded branch keeps the larger count.
        wrist = _frame(((5, slice(0, 8), slice(0, 8), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 10), slice(0, 21), _BLUE),), auxiliary_frames=(wrist,))
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "primary")
        self.assertEqual(estimate.visible_px, 210)

    def test_depth_invalid_primary_loses_to_larger_wrist(self):
        # Segmented 20x20=400, valid 14x14=196 (dvf 0.49<0.5), valid-bbox aspect 1.0.
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), auxiliary_frames=(wrist,))
        fused.depth_m[14:20, :] = 2.0
        fused.depth_m[0:14, 14:20] = 2.0
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertEqual(estimate.visible_px, 400)

    def test_99px_primary_loses_to_larger_wrist(self):
        # 9x11=99 valid px, aspect 9/11>=0.5, dvf=1.0: just below the 100px term.
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 9), slice(0, 11), _BLUE),), auxiliary_frames=(wrist,))
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertEqual(estimate.visible_px, 400)

    def test_exactly_100px_primary_wins_over_larger_wrist(self):
        # 10x10=100 valid px, aspect 1.0, dvf=1.0: the >=100 boundary itself.
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),), auxiliary_frames=(wrist,))
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "primary")
        self.assertEqual(estimate.visible_px, 100)

    def test_aspect_exactly_half_primary_is_healthy(self):
        # 10x20=200 valid px, aspect 10/20=0.5, dvf=1.0: >=0.5 boundary itself.
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 10), slice(0, 20), _BLUE),), auxiliary_frames=(wrist,))
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "primary")
        self.assertEqual(estimate.visible_px, 200)

    def test_depth_valid_fraction_exactly_half_primary_is_healthy(self):
        # Segmented 20x16=320, valid 10x16=160 (dvf 0.5), valid aspect 10/16>=0.5.
        wrist = _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=2)
        fused = _frame(((5, slice(0, 20), slice(0, 16), _BLUE),), auxiliary_frames=(wrist,))
        fused.depth_m[10:20, :] = 2.0
        estimate = self._body5(fused)
        self.assertEqual(estimate.source_frame, "primary")
        self.assertEqual(estimate.visible_px, 160)

    def test_two_auxiliaries_pick_largest(self):
        primary = _frame(((5, slice(0, 6), slice(0, 6), _BLUE),), auxiliary_frames=(
            _frame(((5, slice(0, 8), slice(0, 8), _BLUE),), frame_id=2),
            _frame(((5, slice(0, 20), slice(0, 20), _BLUE),), frame_id=3),
        ))
        estimate = self._body5(primary)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertEqual(estimate.visible_px, 400)

    def test_two_auxiliaries_tie_picks_first(self):
        # Both aux 64px; displaced second block makes the winner identifiable by bbox.
        primary = _frame(((5, slice(0, 6), slice(0, 6), _BLUE),), auxiliary_frames=(
            _frame(((5, slice(0, 8), slice(0, 8), _BLUE),), frame_id=2),
            _frame(((5, slice(10, 18), slice(10, 18), _BLUE),), frame_id=3),
        ))
        estimate = self._body5(primary)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertEqual(estimate.visible_px, 64)
        self.assertEqual(estimate.bbox_px, (0, 0, 7, 7))

    def test_height_is_visible_top_not_median_two_plane(self):
        # Identity camera: depth 0.5 -> z 96.98 cm, depth 0.6 -> z 97.65 cm
        # (probed). 70px lo + 30px hi: median is lo, max-z top is hi.
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        frame.depth_m[7:10, 0:10] = 0.6
        estimate = self._body5(frame)
        self.assertAlmostEqual(estimate.height_cm, 97.65, delta=0.2)
        self.assertAlmostEqual(estimate.median_surface_height_cm, 96.98, delta=0.2)
        self.assertGreater(estimate.height_cm, estimate.median_surface_height_cm)
        # World-span width: cols/rows 0-9 of a 40px identity frame span 45 cm
        # (old bbox-at-median-depth width would be ~14-17 cm).
        self.assertAlmostEqual(estimate.width_cm, 45.0, delta=0.35)

    def test_thin_top_still_gives_max_z_height(self):
        # 98px lo + 2px hi: a p95 estimator would return lo; max-z returns hi.
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        frame.depth_m[9, 0:2] = 0.6
        estimate = self._body5(frame)
        self.assertAlmostEqual(estimate.height_cm, 97.65, delta=0.2)
        self.assertAlmostEqual(estimate.median_surface_height_cm, 96.98, delta=0.2)

    def test_sub5_valid_pixels_emitted_flagged_not_dropped(self):
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        frame.depth_m[0:10, 0:10] = 2.0
        frame.depth_m[0:2, 0:2] = 0.5
        estimate = self._body5(frame)
        self.assertEqual(estimate.visible_px, 4)
        self.assertAlmostEqual(estimate.depth_valid_fraction, 0.04)
        self.assertFalse(estimate.depth_valid)
        # min(1,4/100) * 0.04 * min(1, aspect 1.0/0.5) = 0.0016.
        self.assertAlmostEqual(estimate.confidence, 0.0016, places=6)

    def test_zero_valid_pixels_emitted_with_placeholders(self):
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        frame.depth_m[0:10, 0:10] = 2.0
        estimate = self._body5(frame)
        self.assertEqual(estimate.visible_px, 0)
        self.assertFalse(estimate.depth_valid)
        self.assertAlmostEqual(estimate.depth_valid_fraction, 0.0)
        self.assertAlmostEqual(estimate.confidence, 0.0)
        self.assertEqual((estimate.x_cm, estimate.y_cm, estimate.height_cm, estimate.width_cm),
                         (0.0, 0.0, 0.0, 0.0))
        self.assertIsNone(estimate.bbox_px)
        self.assertIsNone(estimate.median_surface_height_cm)

    def test_depth_valid_requires_five_valid_pixels_even_at_high_dvf(self):
        # 6 segmented, 4 valid (dvf 0.67): emitted, but depth_valid False.
        frame = _frame(((5, slice(0, 2), slice(0, 3), _BLUE),))
        frame.depth_m[1, 1:3] = 2.0
        estimate = self._body5(frame)
        self.assertEqual(estimate.visible_px, 4)
        self.assertAlmostEqual(estimate.depth_valid_fraction, 4 / 6)
        self.assertFalse(estimate.depth_valid)

    def test_segmented_speck_below_five_pixels_is_absent(self):
        frame = _frame(((5, slice(0, 2), slice(0, 2), _BLUE),))
        self.assertEqual([o for o in perceive(frame).objects if o.segmentation_id == 5], [])
        # Colour gate still applies to >=5px non-object materials.
        grey = _frame(((5, slice(0, 10), slice(0, 10), _GREY),))
        self.assertEqual([o for o in perceive(grey).objects if o.segmentation_id == 5], [])

    def test_single_valid_pixel_width_is_zero_and_legacy_median_defaults_none(self):
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        frame.depth_m[0:10, 0:10] = 2.0
        frame.depth_m[0, 0] = 0.5
        estimate = self._body5(frame)
        self.assertEqual(estimate.visible_px, 1)
        self.assertEqual(estimate.width_cm, 0.0)
        self.assertEqual(estimate.bbox_px, (0, 0, 0, 0))
        legacy = ObjectEstimate("body-5", "blue", 1, 2, 3, 4, 0.5, True, 5)
        self.assertIsNone(legacy.median_surface_height_cm)


class CloseApproachFusionTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim()

    def tearDown(self):
        self.sim.close()

    def _move(self, *pose):
        result = self.sim.execute(Action("move", *pose))
        self.assertTrue(result.accepted, result.detail)

    def _object(self, observation, body_id):
        return next(o for o in observation.objects if o.segmentation_id == body_id)

    def test_healthy_initial_pose_keeps_primary_estimates(self):
        frame = self.sim.capture()
        observation = perceive(frame)
        blue = self._object(observation, self.sim.objects[0].body_id)
        red = self._object(observation, self.sim.objects[1].body_id)
        self.assertEqual(blue.source_frame, "primary")
        self.assertEqual(red.source_frame, "primary")
        self.assertGreaterEqual(blue.visible_px, 100)
        self.assertIsNotNone(blue.bbox_px)
        # Pre-fusion values measured on this scene at master 06ec9e1.
        self.assertAlmostEqual(blue.x_cm, 35.17, delta=0.25)
        self.assertAlmostEqual(blue.y_cm, 16.39, delta=0.25)
        self.assertAlmostEqual(blue.height_cm, 5.0, delta=0.25)
        self.assertAlmostEqual(red.x_cm, 41.65, delta=0.25)
        self.assertAlmostEqual(red.y_cm, 41.65, delta=0.25)
        self.assertAlmostEqual(red.height_cm, 8.0, delta=0.25)

    def test_blue_close_approach_uses_wrist_when_primary_collapses(self):
        blue, _red = self.sim.objects

        self._move(35, 16, 15)
        frame = self.sim.capture()
        self.assertLessEqual(_seg_px(frame, blue.body_id), 40)
        estimate = self._object(perceive(frame), blue.body_id)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertGreater(estimate.visible_px, 1000)
        self.assertAlmostEqual(estimate.x_cm, blue.spawn_x_cm, delta=1.0)
        self.assertAlmostEqual(estimate.y_cm, blue.spawn_y_cm, delta=1.0)
        self.assertAlmostEqual(estimate.height_cm, blue.height_cm, delta=1.0)

        self._move(35, 16, 5)
        frame = self.sim.capture()
        self.assertLessEqual(_seg_px(frame, blue.body_id), 10)
        self.assertGreater(_seg_px(frame.auxiliary_frames[0], blue.body_id), 1000)
        estimate = self._object(perceive(frame), blue.body_id)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertGreater(estimate.visible_px, 1000)
        self.assertAlmostEqual(estimate.x_cm, blue.spawn_x_cm, delta=2.0)
        self.assertAlmostEqual(estimate.y_cm, blue.spawn_y_cm, delta=1.0)
        self.assertAlmostEqual(estimate.height_cm, blue.height_cm, delta=1.0)

    def test_red_hover_uses_wrist_when_primary_is_occluded(self):
        _blue, red = self.sim.objects
        self._move(30, 30, 25)
        self._move(42, 42, 15)
        frame = self.sim.capture()
        self.assertEqual(_seg_px(frame, red.body_id), 0)
        self.assertGreater(_seg_px(frame.auxiliary_frames[0], red.body_id), 1000)
        # Previously absent from the fused observation entirely.
        estimate = self._object(perceive(frame), red.body_id)
        self.assertEqual(estimate.source_frame, "wrist")
        self.assertGreater(estimate.visible_px, 1000)
        self.assertAlmostEqual(estimate.x_cm, red.spawn_x_cm, delta=1.0)
        self.assertAlmostEqual(estimate.y_cm, red.spawn_y_cm, delta=1.0)
        self.assertAlmostEqual(estimate.height_cm, red.height_cm, delta=1.0)

    def test_initial_primary_and_wrist_top_height_and_world_span_width(self):
        # Probed on this build: primary blue/red max=median=true top,
        # world-span 4.92/4.95 (old bbox widths 5.22/6.09); wrist blue
        # max=median=5.0, world-span 5.00 (old bbox width 7.46).
        frame = self.sim.capture()
        blue, red = self.sim.objects
        primary = _estimates_from_frame(frame, "primary")
        wrist = _estimates_from_frame(frame.auxiliary_frames[0], "wrist")
        for obj in (blue, red):
            with self.subTest(source="primary", color=obj.color):
                estimate = primary[obj.body_id]
                self.assertAlmostEqual(estimate.height_cm, obj.height_cm, delta=0.25)
                self.assertAlmostEqual(estimate.median_surface_height_cm, estimate.height_cm, delta=0.25)
                self.assertAlmostEqual(estimate.width_cm, 5.0, delta=0.35)
        with self.subTest(source="wrist", color="blue"):
            estimate = wrist[blue.body_id]
            self.assertAlmostEqual(estimate.height_cm, blue.height_cm, delta=0.25)
            self.assertAlmostEqual(estimate.median_surface_height_cm, estimate.height_cm, delta=0.25)
            self.assertAlmostEqual(estimate.width_cm, 5.0, delta=0.35)

    def test_initial_wrist_red_side_view_height_is_lower_bound(self):
        # Wrist FOV cuts the tall red cube: no visible point reaches its top.
        # Probed max 5.01, median 2.74 (true top 8); the gap is the signal.
        frame = self.sim.capture()
        _blue, red = self.sim.objects
        estimate = _estimates_from_frame(frame.auxiliary_frames[0], "wrist")[red.body_id]
        self.assertAlmostEqual(estimate.height_cm, 5.0, delta=0.5)
        self.assertAlmostEqual(estimate.median_surface_height_cm, 2.7, delta=0.5)
        self.assertGreater(estimate.height_cm - estimate.median_surface_height_cm, 1.5)
        self.assertAlmostEqual(estimate.width_cm, 5.0, delta=0.35)

    def test_primary_sliver_at_blue_close_pose_has_top_height(self):
        # Probed primary sliver (7px): median 2.84 but max-z 5.00 = true top,
        # while the fused estimate still comes from the wrist.
        blue, _red = self.sim.objects
        self._move(35, 16, 15)
        self._move(35, 16, 5)
        frame = self.sim.capture()
        primary_blue = _estimates_from_frame(frame, "primary")[blue.body_id]
        self.assertAlmostEqual(primary_blue.height_cm, 5.0, delta=0.35)
        self.assertLess(primary_blue.median_surface_height_cm, 3.5)
        fused = self._object(perceive(frame), blue.body_id)
        self.assertEqual(fused.source_frame, "wrist")


class RenderedColourCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim(objects=[
            ("blue-cube", "blue", 15, 15, 5), ("red-cube", "red", 45, 15, 5),
            ("green-cube", "green", 15, 45, 5), ("yellow-cube", "yellow", 45, 45, 5)])

    def tearDown(self):
        self.sim.close()

    def test_rendered_colours_match_palette_and_pass_perception_gate(self):
        frame = self.sim.capture()
        instances = frame.segmentation_ids & ((1 << 24) - 1)
        estimates = {o.segmentation_id: o for o in perceive(frame).objects}
        for obj in self.sim.objects:
            with self.subTest(color=obj.color):
                mask = instances == obj.body_id
                self.assertGreaterEqual(int(mask.sum()), 100)  # stable median; probe: 221
                median = tuple(np.median(frame.rgb[mask], axis=0).astype(int).tolist())
                dists = {n: sum((a - b) ** 2 for a, b in zip(median, rgb))
                         for n, (_, rgb) in COLORS.items()}
                self.assertEqual(min(dists, key=dists.get), obj.color)
                self.assertLessEqual(dists[obj.color], COLOR_MATCH_MAX_SQDIST)
                self.assertIn(obj.body_id, estimates)  # end-to-end through the gate
                self.assertEqual(estimates[obj.body_id].color, obj.color)

    def test_camera_info_carries_canonical_table_and_origin(self):
        for info in (self.sim.camera.info, self.sim.wrist_camera.info):
            self.assertEqual(info.table_z_m, TABLE_Z_M)
            self.assertEqual(info.workspace_origin_m, WORKSPACE_ORIGIN_M)
        self.assertEqual(TableSim.table_z, TABLE_Z_M)
        self.assertEqual((TableSim.width_cm, TableSim.height_cm),
                         (WORKSPACE_WIDTH_CM, WORKSPACE_HEIGHT_CM))


if __name__ == "__main__":
    unittest.main()
