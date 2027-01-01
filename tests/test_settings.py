"""Model-modality policy and local .env loading tests (no network, no simulation)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roboarm.settings import (
    MODEL,
    MODEL_INPUT_MODALITIES,
    REQUIRE_IMAGE_INPUT,
    load_local_env,
    model_request_policy_sources,
    supports_image,
)


class SettingsModalityTests(unittest.TestCase):
    def test_default_model_is_image_capable(self):
        self.assertTrue(REQUIRE_IMAGE_INPUT)
        self.assertIn("image", MODEL_INPUT_MODALITIES)
        self.assertTrue(supports_image(MODEL))

    def test_default_model_uses_settings_modalities_over_supplied_ones(self):
        self.assertTrue(supports_image(MODEL, ("text",)))

    def test_other_models_resolve_image_support_from_supplied_modalities(self):
        self.assertTrue(supports_image("some-model", ("text", "image/png")))
        self.assertTrue(supports_image("some-model", ("image",)))
        self.assertFalse(supports_image("some-model", ("text",)))
        self.assertFalse(supports_image("some-model", ("text", "audio")))
        self.assertFalse(supports_image("some-model", ()))
        self.assertFalse(supports_image("some-model", None))


class LoadLocalEnvTests(unittest.TestCase):
    def test_missing_file_is_a_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                load_local_env(Path(tmp) / "absent.env")
                self.assertEqual(os.environ, {})

    def test_parses_simple_entries_and_skips_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# a comment\n"
                "\n"
                "ROBOARM_TEST_ALPHA=one\n"
                "ROBOARM_TEST_BETA = \"two words\"\n"
                "ROBOARM_TEST_GAMMA='three'\n"
                "ROBOARM_TEST_WITH_EQUALS=a=b\n"
                "line-without-an-equals-sign\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"ROBOARM_TEST_BETA": "already-set"}, clear=True):
                load_local_env(env_file)
                self.assertEqual(os.environ["ROBOARM_TEST_ALPHA"], "one")
                # Existing shell environment wins over the file.
                self.assertEqual(os.environ["ROBOARM_TEST_BETA"], "already-set")
                self.assertEqual(os.environ["ROBOARM_TEST_GAMMA"], "three")
                self.assertEqual(os.environ["ROBOARM_TEST_WITH_EQUALS"], "a=b")
                self.assertNotIn("line-without-an-equals-sign", os.environ)


class ModelRequestPolicySourceTests(unittest.TestCase):
    def _sources_in_empty_cwd(self, env):
        # Empty temp CWD so no repo-root ./.env can setdefault values in.
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, env, clear=True):
                    return model_request_policy_sources()
            finally:
                os.chdir(previous)

    def test_absent_variables_are_default(self):
        self.assertEqual(self._sources_in_empty_cwd({}), {
            "timeout_seconds": "default",
            "max_attempts": "default",
            "backoff_base_seconds": "default",
            "backoff_max_seconds": "default",
        })

    def test_whitespace_is_default_and_present_value_is_env_per_field(self):
        sources = self._sources_in_empty_cwd({
            "ROBOARM_MODEL_TIMEOUT_SECONDS": "  ",
            "ROBOARM_MODEL_MAX_ATTEMPTS": "60",
            "ROBOARM_MODEL_BACKOFF_BASE_SECONDS": "1",
        })
        self.assertEqual(sources, {
            "timeout_seconds": "default",
            "max_attempts": "env",
            "backoff_base_seconds": "env",
            "backoff_max_seconds": "default",
        })

    def test_empty_string_is_default(self):
        sources = self._sources_in_empty_cwd({"ROBOARM_MODEL_TIMEOUT_SECONDS": ""})
        self.assertEqual(sources["timeout_seconds"], "default")


if __name__ == "__main__":
    unittest.main()
