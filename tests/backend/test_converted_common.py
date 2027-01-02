"""Tests for the shared converted-CLI image-model validation helper."""
from http.client import HTTPException
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from benchmarks.converted.common import validate_image_model
from benchmarks.live_evaluation import IMAGE_INPUT_MODALITY
from benchmarks.model_catalog import ModelCandidate
from roboarm.settings import MODEL


def candidate(model_id, *, image=True):
    return ModelCandidate(model_id, model_id,
                          ("text", "image/png") if image else ("text",),
                          True, 0.0, 0.0)


class ValidateImageModelTests(unittest.TestCase):
    def test_default_model_shortcut_never_calls_discovery(self):
        discover = Mock(side_effect=AssertionError("discovery must not be called"))
        self.assertEqual(validate_image_model(MODEL, discover=discover), IMAGE_INPUT_MODALITY)
        self.assertEqual(discover.call_count, 0)

    def test_default_model_shortcut_verifies_settings_modalities(self):
        discover = Mock(side_effect=AssertionError("discovery must not be called"))
        with patch("roboarm.settings.MODEL_INPUT_MODALITIES", {"text"}):
            with self.assertRaisesRegex(ValueError, "is text-only"):
                validate_image_model(MODEL, discover=discover)
        self.assertEqual(discover.call_count, 0)

    def test_catalog_image_model_is_accepted(self):
        discover = Mock(return_value=(candidate("free-text", image=False),
                                      candidate("free-image")))
        self.assertEqual(validate_image_model("free-image", discover=discover),
                         IMAGE_INPUT_MODALITY)
        self.assertEqual(discover.call_count, 1)

    def test_catalog_text_only_model_is_rejected(self):
        discover = Mock(return_value=(candidate("free-text", image=False),))
        with self.assertRaisesRegex(ValueError, "is text-only"):
            validate_image_model("free-text", discover=discover)

    def test_unknown_model_is_rejected_naming_the_default(self):
        discover = Mock(return_value=(candidate("free-image"),))
        with self.assertRaisesRegex(ValueError, "is not a current free model") as ctx:
            validate_image_model("unknown-model", discover=discover)
        self.assertIn(MODEL, str(ctx.exception))

    def test_discovery_failure_is_unverifiable_with_cause(self):
        error = URLError("Name or service not known")
        discover = Mock(side_effect=error)
        with self.assertRaisesRegex(ValueError, "cannot be verified") as ctx:
            validate_image_model("free-image", discover=discover)
        self.assertIn("catalog unavailable", str(ctx.exception))
        self.assertIs(ctx.exception.__cause__, error)

    def test_http_exception_discovery_failure_is_unverifiable_with_cause(self):
        # #145: bare HTTPException (not OSError/ValueError) must degrade
        # to the unverifiable ValueError with the original as cause.
        error = HTTPException("malformed status line")
        discover = Mock(side_effect=error)
        with self.assertRaisesRegex(ValueError, "cannot be verified") as ctx:
            validate_image_model("free-image", discover=discover)
        self.assertIn("catalog unavailable", str(ctx.exception))
        self.assertIn("HTTPException", str(ctx.exception))
        self.assertIs(ctx.exception.__cause__, error)

    def test_default_discovery_is_looked_up_at_call_time(self):
        # discover=None sentinel: patching common.discover_free_models works.
        with patch("benchmarks.converted.common.discover_free_models",
                   return_value=(candidate("free-image"),)) as discover:
            self.assertEqual(validate_image_model("free-image"), IMAGE_INPUT_MODALITY)
            self.assertEqual(discover.call_count, 1)


if __name__ == "__main__":
    unittest.main()
