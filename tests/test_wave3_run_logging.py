"""Wave 3 regression tests for run_logging sanitization, session safety, and chat history."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from roboarm.run_logging import chat_history, sanitize as sanitize_mod, session as session_mod
from roboarm.run_logging.sanitize import _normalize_key, json_default, sanitize
from roboarm.run_logging.session import RunLogger, _write_json


class TestWave3Sanitize(unittest.TestCase):
    def test_long_unspaced_token_fast_skip_is_fast_and_exact(self):
        secret = "sk-test-secret-1234567890"
        planted = "planted-value-12345"
        long_token = "a" * 32768
        quoted = '{"data": "' + long_token + '"}'
        near_miss = "alpha=1 " * 5000
        big_json = '{"data": "' + long_token + '", "api_key": "' + planted + '"}'
        with patch.dict("os.environ", {"OPENAI_API_KEY": secret}, clear=True):
            start = time.perf_counter()
            self.assertEqual(sanitize(long_token), long_token)
            self.assertEqual(sanitize(quoted), quoted)
            self.assertEqual(sanitize(near_miss), near_miss)
            self.assertEqual(
                sanitize(f"{long_token} token={planted}"),
                f"{long_token} token=[REDACTED]",
            )
            self.assertEqual(
                sanitize(big_json),
                '{"data": "' + long_token + '", "api_key": "[REDACTED]"}',
            )
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 0.25)

    def test_credential_assignment_fast_skip_edge_cases(self):
        planted = "planted-value-12345"
        with patch.dict("os.environ", {}, clear=True):
            # Escaped quote + whitespace before separator + secret key right at 64-char limit.
            spaced = '   "api_key"    :    "' + planted + '"'
            self.assertEqual(sanitize(spaced), '   "api_key"    :    "[REDACTED]"')
            # Long prefix before a key padded with spaces before ':'.
            padded = "x" * 5000 + "   token" + (" " * 40) + f"= {planted}"
            self.assertEqual(
                sanitize(padded),
                "x" * 5000 + "   token" + (" " * 40) + "= [REDACTED]",
            )
            # Escaped JSON key/value pair.
            escaped = r'\"secret\":\"' + planted + r'\"'
            self.assertEqual(sanitize(escaped), r'\"secret\":\"[REDACTED]\"')
            # Exact 64-char key starting with secret substring.
            key64 = "token" + "z" * 59
            self.assertEqual(len(key64), 64)
            self.assertEqual(sanitize(f"{key64}={planted}"), f"{key64}=[REDACTED]")
            # Nested assignment inside a benign key's quoted value.
            nested = f'{{"note": "api_key={planted}"}}'
            self.assertEqual(sanitize(nested), '{"note": "api_key=[REDACTED]"}')
            # URL without userinfo or with userinfo.
            self.assertEqual(sanitize("no-scheme-here"), "no-scheme-here")
            self.assertEqual(
                sanitize(f"https://user:{planted}@example.com/path"),
                "https://user:[REDACTED]@example.com/path",
            )

    def test_xdg_session_class_does_not_redact_url_username(self):
        planted = "planted-value-12345"
        env = {
            "XDG_SESSION_CLASS": "user",
            "XDG_SESSION_TYPE": "wayland",
            "GDMSESSION": "ubuntu",
            "DESKTOP_SESSION": "ubuntu",
            "XDG_API_KEY": "xdg-real-secret-999",
            "QT_SECRET_TOKEN": "qt-real-secret-888",
        }
        with patch.dict("os.environ", env, clear=True):
            self.assertEqual(
                sanitize(f"https://user:{planted}@example.com/ubuntu"),
                "https://user:[REDACTED]@example.com/ubuntu",
            )
            self.assertEqual(
                sanitize("leaked xdg-real-secret-999 and qt-real-secret-888"),
                "leaked [REDACTED] and [REDACTED]",
            )

    def test_sanitize_base_exception_redacts_message_instead_of_dict(self):
        class CustomError(RuntimeError):
            pass

        with patch.dict("os.environ", {}, clear=True):
            err = CustomError("request failed with api_key=supersecret12345")
            err.extra_detail = "some-attr"
            result = sanitize(err)
        self.assertIsInstance(result, str)
        self.assertIn("request failed with api_key=[REDACTED]", result)
        self.assertNotIn("supersecret12345", result)

    def test_normalize_key_and_spaced_secret_keys(self):
        self.assertEqual(_normalize_key("api key"), "api_key")
        self.assertEqual(_normalize_key("private\tkey"), "private_key")
        self.assertEqual(_normalize_key("access-key.v1"), "access_key_v1")
        payload = {
            "api key": "secret-1",
            "private key": "secret-2",
            "access key": "secret-3",
            "normal field": "keep-me",
        }
        with patch.dict("os.environ", {}, clear=True):
            cleaned = sanitize(payload)
        self.assertEqual(cleaned["api key"], "[REDACTED]")
        self.assertEqual(cleaned["private key"], "[REDACTED]")
        self.assertEqual(cleaned["access key"], "[REDACTED]")
        self.assertEqual(cleaned["normal field"], "keep-me")

    def test_json_default_dataclass_uses_fields_not_asdict(self):
        @dataclass
        class Inner:
            val: float

        @dataclass
        class Outer:
            name: str
            inner: Inner

        obj = Outer(name="test", inner=Inner(val=float("nan")))
        self.assertEqual(json_default(obj), {"name": "test", "inner": {"val": "NaN"}})
        self.assertFalse(hasattr(sanitize_mod, "asdict"))


class TestWave3Session(unittest.TestCase):
    def test_init_closes_events_handle_on_episode_start_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            created_handles = []
            real_open = Path.open

            def tracking_open(self_path, *args, **kwargs):
                handle = real_open(self_path, *args, **kwargs)
                if self_path.name == "events.jsonl":
                    created_handles.append(handle)
                return handle

            with patch.object(Path, "open", tracking_open), patch.object(
                RunLogger, "_append", side_effect=RuntimeError("boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    RunLogger(run_dir, {"task": "t", "model_id": "m"})
            self.assertEqual(len(created_handles), 1)
            self.assertTrue(created_handles[0].closed)

    def test_finish_after_close_does_not_crash_and_marks_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            logger = RunLogger(run_dir, {"task": "t", "model_id": "m"})
            logger.close()
            self.assertTrue(logger._events.closed)
            summary = logger.finish(success=True, outcome_kind="ok")
            self.assertTrue(logger._finished)
            self.assertEqual(summary["outcome"], "ok")
            self.assertTrue((run_dir / "summary.json").is_file())
            self.assertTrue((run_dir / "summary.md").is_file())

    def test_write_json_atomic_preserves_target_and_cleans_tmp_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "manifest.json"
            _write_json(target, {"version": 1})
            before = target.read_text(encoding="utf-8")

            with patch("roboarm.run_logging.session.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    _write_json(target, {"version": 2})

            self.assertEqual(target.read_text(encoding="utf-8"), before)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["manifest.json"])

    def test_write_json_already_sanitized_skips_sanitize(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.json"
            with patch("roboarm.run_logging.session.sanitize") as mock_sanitize:
                _write_json(target, {"a": 1}, already_sanitized=True)
                mock_sanitize.assert_not_called()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"a": 1})

    def test_session_record_simulator_and_finish_pass_already_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            calls = []
            real_write_json = session_mod._write_json

            def spy_write_json(path, value, *, already_sanitized=False):
                calls.append((path.name, already_sanitized))
                return real_write_json(path, value, already_sanitized=already_sanitized)

            class FakeSim:
                backend = "custom_sim"
                simulator_version = "2.0"
                physics_engine = "custom"

            with patch("roboarm.run_logging.session._write_json", spy_write_json):
                logger = RunLogger(run_dir, {"task": "t", "model_id": "m"})
                logger.record_simulator(FakeSim())
                logger.finish(success=True, outcome_kind="ok")

            self.assertEqual(
                calls,
                [("manifest.json", True), ("manifest.json", True), ("summary.json", True)],
            )


class TestWave3ChatHistory(unittest.TestCase):
    def test_build_chat_artifact_sanitizes_once_and_redacts_sensor_summary(self):
        trace = {
            "model": "m",
            "system_prompt": "sys",
            "sensor_summary": {
                "api_key": "top-secret-value",
                "objects_from_rgbd_segmentation": [{"id": "obj_1"}],
            },
        }
        with patch.object(chat_history, "sanitize", wraps=chat_history.sanitize) as spy:
            artifact = chat_history.build_chat_artifact(trace, turn=1, call_id="c1")
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(artifact["sensor_summary"]["api_key"], "[REDACTED]")
        self.assertEqual(artifact["perceived_object_ids"], ["obj_1"])


if __name__ == "__main__":
    unittest.main()
