"""Optional SAM 2.1 perception backend tests (fake segmenter, no weights).

Covers the RGB-mask path only: ``apply_sam2`` label rasterisation, the
``"sam2"`` scheme gate in ``roboarm.perception``, and the ``Sam2Provider``
wiring in ``roboarm.perception_v2``. The real torch/sam2 stack is optional
(``requirements-sam2.txt``) and lazy, so the default suite needs neither.
"""
import os
import unittest
from unittest import mock

import numpy as np

from roboarm.constants import COLORS
from roboarm.perception import perceive
from roboarm.perception_sam2 import Sam2Segmenter, SamMask, apply_sam2, find_checkpoint
from roboarm.perception_v2 import Sam2Provider, provider_for_mode
from roboarm.settings import PERCEPTION_MODES
from roboarm.types import CameraFrame, CameraInfo

_RED = COLORS["red"][1]
_GREY = (128, 128, 128)


def _camera(width=40, height=40):
    identity = tuple(np.eye(4).flatten(order="F").tolist())
    return CameraInfo(
        width, height, 0.01, 2.0, identity, identity,
        (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 60.0, 0.0, (0.0, 0.0),
    )


def _frame():
    rgb = np.full((40, 40, 3), _GREY, dtype=np.uint8)
    rgb[10:20, 10:20] = _RED
    depth = np.full((40, 40), 0.5, dtype=np.float32)
    seg = np.zeros((40, 40), dtype=np.int32)
    return CameraFrame(1, 1.0, rgb, depth, seg, _camera())


def _block_mask():
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:20, 10:20] = True
    return mask


class _FakeSegmenter:
    """Segmenter stand-in: one red-block proposal, no label_image method."""

    def segment(self, rgb):
        mask = _block_mask()
        return (SamMask(mask=mask, score=0.9, area=int(mask.sum())),)


class Sam2PerceptionTests(unittest.TestCase):
    def test_apply_sam2_then_perceive_finds_red_object(self):
        converted = apply_sam2(_frame(), _FakeSegmenter())
        self.assertEqual(converted.camera.segmentation_scheme, "sam2")
        self.assertEqual(int(converted.segmentation_ids.max()), 1)
        observation = perceive(converted)
        self.assertEqual(len(observation.objects), 1)
        obj = observation.objects[0]
        self.assertEqual(obj.color, "red")
        self.assertTrue(obj.depth_valid)
        self.assertGreater(obj.visible_px, 50)
        # Identity view/projection: block centre (15,15) of 40px unprojects
        # to NDC (-0.225, +0.225) -> workspace cm (-22.5, +22.5), roughly.
        self.assertAlmostEqual(obj.x_cm, -22.5, delta=7.5)
        self.assertAlmostEqual(obj.y_cm, 22.5, delta=7.5)

    def test_label_image_highest_score_wins_overlap(self):
        class _Overlap:
            def segment(self, rgb):
                first = np.zeros((40, 40), dtype=bool)
                first[5:15, 5:15] = True
                second = np.zeros((40, 40), dtype=bool)
                second[10:20, 10:20] = True
                return (
                    SamMask(mask=first, score=0.9, area=int(first.sum())),
                    SamMask(mask=second, score=0.8, area=int(second.sum())),
                )

        segmenter = Sam2Segmenter(checkpoint="/nonexistent/sam.pt")
        segmenter._generator = object()  # label_image must not need the stack

        def fake_segment(self, rgb):
            return _Overlap().segment(rgb)

        with mock.patch.object(Sam2Segmenter, "segment", fake_segment):
            labels, masks = segmenter.label_image(np.zeros((40, 40, 3), np.uint8))
        self.assertEqual(len(masks), 2)
        self.assertEqual(int(labels[12, 12]), 1)   # overlap: higher score wins
        self.assertEqual(int(labels[18, 18]), 2)
        self.assertEqual(int(labels[0, 0]), -1)

    def test_sam2_provider_regions_from_fake_segmenter(self):
        provider = Sam2Provider(segmenter=_FakeSegmenter())
        regions = provider.detect(_frame(), None)
        self.assertEqual(len(regions), 1)
        region = regions[0]
        self.assertEqual(region.detector, "sam2")
        self.assertEqual(region.mask_quality, "mask")
        self.assertEqual(region.color_attr, "red")
        self.assertEqual(region.label, "red object")
        self.assertAlmostEqual(region.label_score, 0.9)

    def test_mode_registered_and_provider_factory(self):
        self.assertIn("sam2", PERCEPTION_MODES)
        provider = provider_for_mode("sam2")
        self.assertIsInstance(provider, Sam2Provider)
        self.assertEqual(provider.name, "sam2")
        self.assertEqual(provider.mode, "sam2")

    def test_missing_checkpoint_error_is_informative(self):
        segmenter = Sam2Segmenter(checkpoint="/nonexistent/sam2.1_hiera_small.pt")
        with self.assertRaises(RuntimeError) as ctx:
            segmenter.segment(np.zeros((8, 8, 3), dtype=np.uint8))
        message = str(ctx.exception)
        self.assertIn("requirements-sam2.txt", message)
        self.assertIn("ROBOARM_SAM2_CHECKPOINT", message)

    def test_find_checkpoint_env_wins(self):
        with mock.patch.dict(os.environ, {"ROBOARM_SAM2_CHECKPOINT": "/tmp/custom.pt"}):
            self.assertEqual(str(find_checkpoint()), "/tmp/custom.pt")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROBOARM_SAM2_CHECKPOINT", None)
            self.assertTrue(str(find_checkpoint()).endswith("sam2.1_hiera_small.pt"))

    def test_unknown_model_size_raises(self):
        with self.assertRaises(ValueError):
            find_checkpoint(model_size="nonexistent")
        with self.assertRaises(ValueError):
            Sam2Segmenter(model_size="base")

    def test_segment_rejects_non_uint8_and_bad_shape_before_load(self):
        seg = Sam2Segmenter("/nonexistent/sam2.pt")
        with self.assertRaisesRegex(ValueError, "uint8"):
            seg.segment(np.zeros((16, 16, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "HxWx3"):
            seg.segment(np.zeros((16, 16), dtype=np.uint8))

    def test_coerce_mask_guards_ndim_zero_dim_and_recomputes_resized_area(self):
        from roboarm.perception_sam2 import _coerce_mask

        with self.assertRaises(ValueError):
            _coerce_mask(SamMask(np.ones((4, 4, 1), dtype=bool), 0.9, 16), (4, 4))
        with self.assertRaises(ValueError):
            _coerce_mask(SamMask(np.ones((0, 4), dtype=bool), 0.9, 0), (4, 4))
        resized = _coerce_mask(SamMask(np.ones((4, 4), dtype=bool), 0.9, 16), (8, 8))
        self.assertEqual(resized.mask.shape, (8, 8))
        self.assertEqual(resized.area, 64)

    def test_unsorted_overlapping_masks_still_paint_highest_score_first(self):
        m_low = np.zeros((40, 40), dtype=bool)
        m_low[2:18, 2:18] = True
        m_high = np.zeros((40, 40), dtype=bool)
        m_high[5:15, 5:15] = True

        class UnsortedFake:
            def segment(self, rgb):
                return (SamMask(m_low, 0.4, int(m_low.sum())), SamMask(m_high, 0.95, int(m_high.sum())))

        frame = _frame()
        out = apply_sam2(frame, segmenter=UnsortedFake())
        # Highest-score mask gets id 1 in the overlap region.
        self.assertEqual(int(out.segmentation_ids[10, 10]), 1)
        self.assertEqual(int(out.segmentation_ids[3, 3]), 2)

    def test_sam2_provider_rejects_mismatched_mask_shape_and_filters_tiny_masks(self):
        frame = _frame()
        bad_mask = np.ones((4, 4), dtype=bool)
        class _StubSeg:
            def __init__(self, masks):
                self._masks = masks
            def segment(self, rgb):
                return self._masks

        bad_provider = Sam2Provider(segmenter=_StubSeg([SamMask(bad_mask, 0.9, 16)]))
        with self.assertRaisesRegex(ValueError, "does not match"):
            bad_provider.detect(frame, query=None)

        tiny = np.zeros((40, 40), dtype=bool)
        tiny[0:2, 0:2] = True
        tiny_provider = Sam2Provider(segmenter=_StubSeg([SamMask(tiny, 0.9, 4)]))
        self.assertEqual(tiny_provider.detect(frame, query=None), ())


if __name__ == "__main__":
    unittest.main()
