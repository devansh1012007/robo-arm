"""Model-modality policy and local .env loading tests (no network, no simulation)."""
import os
import re
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

from roboarm.settings import (
    MODEL,
    MODEL_INPUT_MODALITIES,
    REQUIRE_IMAGE_INPUT,
    COPPELIA_ENGINE_DEFAULT,
    COPPELIA_AUTO_LAUNCH_ENV,
    COPPELIA_BIN_ENV,
    COPPELIA_ENGINE_ENV,
    COPPELIA_ENGINES,
    COPPELIA_HOST_ENV,
    COPPELIA_PORT_ENV,
    SIM_BACKENDS,
    SIM_BACKEND_DEFAULT,
    SIM_BACKEND_ENV,
    CoppeliaSettings,
    coppelia_settings,
    load_local_env,
    model_request_policy_sources,
    sim_backend,
    supports_image,
)

# Every variable the simulator-backend settings read; cleared per test so a
# developer shell value can never leak into an assertion.
_SIMULATOR_VARIABLES = (SIM_BACKEND_ENV, COPPELIA_HOST_ENV, COPPELIA_PORT_ENV, COPPELIA_ENGINE_ENV, COPPELIA_AUTO_LAUNCH_ENV, COPPELIA_BIN_ENV)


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
            "attempt_timeouts_seconds": "default",
            "max_attempts": "default",
            "backoff_base_seconds": "default",
            "backoff_max_seconds": "default",
        })

    def test_whitespace_is_default_and_present_value_is_env_per_field(self):
        sources = self._sources_in_empty_cwd({
            "ROBOARM_MODEL_TIMEOUT_SECONDS": "  ",
            "ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS": "5,10,20",
            "ROBOARM_MODEL_MAX_ATTEMPTS": "60",
            "ROBOARM_MODEL_BACKOFF_BASE_SECONDS": "1",
        })
        self.assertEqual(sources, {
            "timeout_seconds": "default",
            "attempt_timeouts_seconds": "env",
            "max_attempts": "env",
            "backoff_base_seconds": "env",
            "backoff_max_seconds": "default",
        })

    def test_empty_string_is_default(self):
        sources = self._sources_in_empty_cwd({"ROBOARM_MODEL_TIMEOUT_SECONDS": ""})
        self.assertEqual(sources["timeout_seconds"], "default")


class SimulatorBackendSettingTests(unittest.TestCase):
    """``ROBOARM_SIM_BACKEND`` / ``ROBOARM_COPPELIA_*``: resolved per call, never at import."""

    def _resolve_in(self, env, resolve, *, dot_env=None):
        # Cleared simulator variables (plus ``env``); an optional ``.env`` is
        # written into an empty temp CWD so the repo-root file never leaks in.
        with tempfile.TemporaryDirectory() as tmp:
            if dot_env is not None:
                (Path(tmp) / ".env").write_text(dot_env, encoding="utf-8")
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, dict.fromkeys(_SIMULATOR_VARIABLES, ""), clear=False):
                    for name in _SIMULATOR_VARIABLES:
                        os.environ.pop(name, None)
                    os.environ.update(env)
                    return resolve()
            finally:
                os.chdir(previous)

    def test_defaults_are_pybullet_and_a_local_coppelia_endpoint(self):
        self.assertEqual(SIM_BACKENDS, ("pybullet", "coppeliasim"))
        # ADR 0001 section 4: lower-case engine names, MuJoCo the default;
        # only the engines the backend implements are accepted.
        self.assertEqual(COPPELIA_ENGINES, ("mujoco", "bullet"))
        self.assertEqual(COPPELIA_ENGINE_DEFAULT, "mujoco")
        self.assertEqual(self._resolve_in({}, sim_backend), SIM_BACKEND_DEFAULT)
        self.assertEqual(self._resolve_in({}, coppelia_settings), CoppeliaSettings("127.0.0.1", 23000, "mujoco"))
        self.assertEqual(CoppeliaSettings(), CoppeliaSettings("127.0.0.1", 23000, "mujoco"))

    def test_environment_overrides_are_resolved_per_call(self):
        env = {SIM_BACKEND_ENV: "coppeliasim", COPPELIA_HOST_ENV: "10.0.0.5",
               COPPELIA_PORT_ENV: "24000", COPPELIA_ENGINE_ENV: "Bullet"}
        self.assertEqual(self._resolve_in(env, sim_backend), "coppeliasim")
        self.assertEqual(self._resolve_in(env, coppelia_settings),
                         CoppeliaSettings("10.0.0.5", 24000, "bullet"))
        # Resolved at call time: the next call sees the variable gone again.
        self.assertEqual(self._resolve_in({}, sim_backend), "pybullet")

    def test_engine_names_are_matched_case_insensitively_and_normalised(self):
        # The documented commands use lower-case; any spelling of the two
        # implemented engines resolves to the canonical lower-case name,
        # from the environment (which also strips whitespace, like the host)
        # and from direct construction (which folds case only, like the host).
        for raw, canonical in (("mujoco", "mujoco"), ("MuJoCo", "mujoco"), ("MUJOCO", "mujoco"),
                               (" bullet ", "bullet"), ("Bullet", "bullet"), ("bUlLeT", "bullet")):
            with self.subTest(raw=raw):
                self.assertEqual(self._resolve_in({COPPELIA_ENGINE_ENV: raw}, coppelia_settings).engine, canonical)
        for raw, canonical in (("mujoco", "mujoco"), ("MuJoCo", "mujoco"), ("Bullet", "bullet"), ("BULLET", "bullet")):
            with self.subTest(direct=raw):
                self.assertEqual(CoppeliaSettings(engine=raw).engine, canonical)
        # The backend name itself stays case-sensitive: only the engine folds.
        with self.assertRaisesRegex(ValueError, re.escape(
                f"{SIM_BACKEND_ENV} must be one of {SIM_BACKENDS}, got 'PyBullet'")):
            self._resolve_in({SIM_BACKEND_ENV: "PyBullet"}, sim_backend)

    def test_empty_or_whitespace_values_fall_back_to_the_defaults(self):
        for raw in ("", "   "):
            with self.subTest(raw=raw):
                self.assertEqual(self._resolve_in({SIM_BACKEND_ENV: raw}, sim_backend), "pybullet")
                self.assertEqual(self._resolve_in({COPPELIA_HOST_ENV: raw}, coppelia_settings).host, "127.0.0.1")
                self.assertEqual(self._resolve_in({COPPELIA_ENGINE_ENV: raw}, coppelia_settings).engine, "mujoco")

    def test_unknown_backend_or_engine_names_the_variable(self):
        with self.assertRaisesRegex(ValueError, re.escape(
                f"{SIM_BACKEND_ENV} must be one of {SIM_BACKENDS}, got 'Vortex'")):
            self._resolve_in({SIM_BACKEND_ENV: "Vortex"}, sim_backend)
        # ODE and Newton are named in ADR 0001 but not implemented by the
        # backend, so the settings reject them (before any artifact) like any
        # unknown name; the error names the variable and the raw value.
        for raw in ("vortex", "ode", "Newton"):
            with self.subTest(engine=raw), self.assertRaisesRegex(ValueError, re.escape(
                    f"{COPPELIA_ENGINE_ENV} must be one of {COPPELIA_ENGINES}, got '{raw}'")):
                self._resolve_in({COPPELIA_ENGINE_ENV: raw}, coppelia_settings)

    def test_port_must_be_an_integer_within_bounds(self):
        with self.assertRaisesRegex(ValueError, re.escape(f"{COPPELIA_PORT_ENV} must be an integer, got 'abc'")):
            self._resolve_in({COPPELIA_PORT_ENV: "abc"}, coppelia_settings)
        with self.assertRaisesRegex(ValueError, re.escape(f"{COPPELIA_PORT_ENV} must be <= 65535, got 70000")):
            self._resolve_in({COPPELIA_PORT_ENV: "70000"}, coppelia_settings)
        # Below 1 is rejected by the dataclass; the re-raise names the variable.
        with self.assertRaisesRegex(ValueError, re.escape(f"{COPPELIA_PORT_ENV}: coppelia port must be between 1 and 65535, got 0")):
            self._resolve_in({COPPELIA_PORT_ENV: "0"}, coppelia_settings)
        self.assertEqual(self._resolve_in({COPPELIA_PORT_ENV: "65535"}, coppelia_settings).port, 65535)

    def test_dot_env_supplies_the_scripted_path_and_shell_wins(self):
        dot_env = (f"{SIM_BACKEND_ENV}=coppeliasim\n"
                   f"{COPPELIA_PORT_ENV}='24500'\n"
                   f"{COPPELIA_ENGINE_ENV}=Bullet\n")
        # The scripted evaluators never import ``intent`` (which loads .env
        # for the model path), so the simulator settings must load it themselves.
        self.assertEqual(self._resolve_in({}, sim_backend, dot_env=dot_env), "coppeliasim")
        self.assertEqual(self._resolve_in({}, coppelia_settings, dot_env=dot_env),
                         CoppeliaSettings("127.0.0.1", 24500, "bullet"))
        shell_wins = self._resolve_in({COPPELIA_ENGINE_ENV: "MuJoCo"}, coppelia_settings, dot_env=dot_env)
        self.assertEqual(shell_wins, CoppeliaSettings("127.0.0.1", 24500, "mujoco"))

    def test_coppelia_settings_validates_direct_construction(self):
        self.assertEqual(CoppeliaSettings(host=" host ", port=1, engine="Bullet"),
                         CoppeliaSettings(host=" host ", port=1, engine="bullet"))
        with self.assertRaisesRegex(ValueError, "coppelia host must be a non-empty string"):
            CoppeliaSettings(host="   ")
        for port in (0, -1, 65536, True, 23000.0, "23000"):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, "coppelia port must be (?:an integer|between 1 and 65535)"):
                CoppeliaSettings(port=port)
        for engine in ("Vortex", "ode", "newton", None, 4):
            with self.subTest(engine=engine), self.assertRaisesRegex(
                    ValueError, re.escape(f"coppelia engine must be one of {COPPELIA_ENGINES}, got {engine!r}")):
                CoppeliaSettings(engine=engine)
        with self.assertRaises(FrozenInstanceError):
            CoppeliaSettings().engine = "bullet"

    def test_auto_launch_and_bin_settings_resolve_and_validate(self):
        for raw, expected in (("true", True), ("1", True), ("YES", True), ("on", True),
                              ("false", False), ("0", False), ("no", False), ("OFF", False),
                              ("", False), ("  ", False)):
            with self.subTest(raw=raw):
                self.assertEqual(
                    self._resolve_in({COPPELIA_AUTO_LAUNCH_ENV: raw}, coppelia_settings).auto_launch,
                    expected,
                )
        with self.assertRaisesRegex(ValueError, re.escape(f"{COPPELIA_AUTO_LAUNCH_ENV} must be a boolean")):
            self._resolve_in({COPPELIA_AUTO_LAUNCH_ENV: "maybe"}, coppelia_settings)
        resolved = self._resolve_in(
            {COPPELIA_AUTO_LAUNCH_ENV: "true", COPPELIA_BIN_ENV: "/opt/coppelia/coppeliaSim.sh"},
            coppelia_settings,
        )
        self.assertTrue(resolved.auto_launch)
        self.assertEqual(resolved.coppelia_bin, "/opt/coppelia/coppeliaSim.sh")
        with self.assertRaisesRegex(ValueError, "coppelia auto_launch must be a boolean"):
            CoppeliaSettings(auto_launch="yes")
        with self.assertRaisesRegex(ValueError, "coppelia bin must be a string"):
            CoppeliaSettings(coppelia_bin=123)

if __name__ == "__main__":
    unittest.main()
