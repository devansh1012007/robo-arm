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
        original = Sam2Segmenter.segment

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


if __name__ == "__main__":
    unittest.main()
