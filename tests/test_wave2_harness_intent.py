"""Wave 2 regression tests for intent, harness, run_logging, and CLI hardening."""
from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from roboarm import cli, harness, intent, settings
from roboarm.run_logging.session import RunLogger
from roboarm.types import Action, CameraFrame, CameraInfo, ObjectEstimate, Observation
from roboarm.verification import PlacementVerification


def _observation(objects=()):
    class Row:
        def tobytes(self):
            return b"\x00" * 6

    class RGB:
        shape = (2, 2, 3)

        def __getitem__(self, index):
            return Row()

    camera = CameraInfo(2, 2, 0.01, 2.0, (), (), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 60.0, 0.0, (0.0, 0.0))
    frame = CameraFrame(7, 1.0, RGB(), None, None, camera)
    return Observation(frame, tuple(objects))


def _raw_bytes_response(raw: bytes):
    response_obj = Mock()
    response_obj.__enter__ = Mock(return_value=response_obj)
    response_obj.__exit__ = Mock(return_value=False)
    response_obj.status = 200
    response_obj.read.return_value = raw
    return response_obj


class _MinimalSim:
    def __init__(self, *, close_error: Exception | None = None, capture_error: Exception | None = None):
        self.backend = "pybullet"
        self.physics_engine = "bullet"
        self._close_error = close_error
        self._capture_error = capture_error
        self.closed = False
        self.objects = [SimpleNamespace(object_id="blue-cube", body_id=5)]

    def capture(self):
        if self._capture_error is not None:
            raise self._capture_error
        return _observation((ObjectEstimate("body-5", "blue", 54.0, 8.0, 5.0, 5.0, 0.95, True, 5),)).frame

    def gripper_state(self):
        return SimpleNamespace(open=True, held_object=None, tip_position_m=(0.54, 0.08, 0.25))

    def object_pose(self, object_id):
        return SimpleNamespace(position_m=(0.54, 0.08, 0.05))

    def close(self):
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class Wave2IntentTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # Shield every test from ambient ROBOARM_MODEL_* values (shell env or CWD .env).
        policy_vars = (
            settings.MODEL_REQUEST_TIMEOUT_ENV,
            settings.MODEL_REQUEST_MAX_ATTEMPTS_ENV,
            settings.MODEL_REQUEST_BACKOFF_BASE_ENV,
            settings.MODEL_REQUEST_BACKOFF_MAX_ENV,
        )
        patcher = patch.dict("os.environ", {name: "" for name in policy_vars})
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_duplicate_keys_in_outer_envelope_rejected_and_traced(self, urlopen):
        raw = b'{"choices":[{"message":{"content":"{\\"kind\\":\\"gripper\\",\\"state\\":\\"open\\"}"}}],"choices":[]}'
        urlopen.return_value = _raw_bytes_response(raw)
        traces = []
        with self.assertRaises(intent.InvalidModelActionError):
            intent.choose_actions("test", _observation(), on_request=traces.append)
        self.assertEqual(len(traces), 1)
        self.assertEqual(len(traces[0]["attempt_records"]), 1)
        self.assertEqual(traces[0]["attempt_records"][0]["outcome"], "invalid_response")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_nonfinite_number_in_object_form_content_rejected(self, urlopen):
        raw = b'{"choices":[{"message":{"content":{"kind":"move","x_cm":NaN,"y_cm":10,"z_cm":10}}}]}'
        urlopen.return_value = _raw_bytes_response(raw)
        traces = []
        with self.assertRaises(intent.InvalidModelActionError):
            intent.choose_actions("test", _observation(), on_request=traces.append)
        self.assertEqual(len(traces), 1)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_invalid_utf8_in_envelope_records_attempt_record(self, urlopen):
        urlopen.return_value = _raw_bytes_response(b"\xff\xfe\xfd")
        traces = []
        with self.assertRaises(intent.InvalidModelActionError):
            intent.choose_actions("test", _observation(), on_request=traces.append)
        self.assertEqual(len(traces), 1)
        self.assertEqual(len(traces[0]["attempt_records"]), 1)
        self.assertEqual(traces[0]["attempt_records"][0]["outcome"], "invalid_response")
        self.assertIn("UnicodeDecodeError", traces[0]["attempt_records"][0]["error"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_none_raw_body_records_invalid_response_attempt_record(self, urlopen):
        urlopen.return_value = _raw_bytes_response(None)
        traces = []
        with self.assertRaises(intent.InvalidModelActionError):
            intent.choose_actions("test", _observation(), on_request=traces.append)
        self.assertEqual(len(traces), 1)
        self.assertEqual(len(traces[0]["attempt_records"]), 1)
        self.assertEqual(traces[0]["attempt_records"][0]["outcome"], "invalid_response")
        self.assertIn("TypeError", traces[0]["attempt_records"][0]["error"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_deeply_nested_json_in_envelope_raises_invalid_action(self, urlopen):
        depth = sys.getrecursionlimit() + 200
        raw = (b"[" * depth) + b"]" * depth
        urlopen.return_value = _raw_bytes_response(raw)
        traces = []
        with self.assertRaises(intent.InvalidModelActionError):
            intent.choose_actions("test", _observation(), on_request=traces.append)
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["attempt_records"][0]["outcome"], "invalid_response")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_deeply_nested_json_in_message_content_raises_invalid_action(self, urlopen):
        depth = sys.getrecursionlimit() + 200
        nested = ("[" * depth) + "]" * depth
        payload = {"choices": [{"message": {"content": nested}}]}
        urlopen.return_value = _raw_bytes_response(json.dumps(payload).encode("utf-8"))
        with self.assertRaises(intent.InvalidModelActionError):
            intent.choose_actions("test", _observation())

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_outgoing_summary_rejects_nan(self, urlopen):
        bad_obj = ObjectEstimate("body-5", "blue", math.nan, 8.0, 5.0, 5.0, 0.95, True, 5)
        with self.assertRaises(ValueError):
            intent.choose_actions("test", _observation((bad_obj,)))
        urlopen.assert_not_called()

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_outgoing_payload_uses_allow_nan_false(self, urlopen):
        calls = []
        real_dumps = json.dumps

        def spy_dumps(obj, *args, **kwargs):
            calls.append(kwargs.get("allow_nan"))
            return real_dumps(obj, *args, **kwargs)

        payload = {"choices": [{"message": {"content": json.dumps({"kind": "gripper", "state": "open"})}}]}
        urlopen.return_value = _raw_bytes_response(json.dumps(payload).encode("utf-8"))
        with patch.object(intent.json, "dumps", side_effect=spy_dumps):
            intent.choose_actions("test", _observation())
        self.assertGreaterEqual(calls.count(False), 2)


class Wave2HarnessTests(unittest.TestCase):
    def test_simulator_label_defaults_to_lowercase_bullet(self):
        self.assertEqual(harness._simulator_label(SimpleNamespace()), "pybullet/bullet")
        self.assertEqual(harness._simulator_label(SimpleNamespace(backend="pybullet", physics_engine="")), "pybullet/bullet")
        self.assertEqual(harness._simulator_label(SimpleNamespace(backend="coppeliasim", physics_engine="Bullet")), "coppeliasim/Bullet")

    def test_tee_write_survives_sanitize_error(self):
        stdout_buf = io.StringIO()
        artifact_buf = io.StringIO()
        tee = harness._Tee(stdout_buf, artifact_buf)
        with patch("roboarm.run_logging.sanitize.sanitize", side_effect=RuntimeError("sanitize boom")):
            written = tee.write("hello world")
        self.assertEqual(written, len("hello world"))
        self.assertEqual(stdout_buf.getvalue(), "hello world")
        self.assertEqual(artifact_buf.getvalue(), "")

    def test_sim_close_does_not_mask_in_flight_episode_exception(self):
        sim = _MinimalSim(
            capture_error=RuntimeError("primary capture failure"),
            close_error=RuntimeError("secondary close failure"),
        )
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaisesRegex(RuntimeError, "primary capture failure"):
            harness.run_episode(
                "move cube",
                sim_factory=lambda scene, gui=False: sim,
                max_turns=1,
            )
        self.assertTrue(sim.closed)
        self.assertIn("warning: simulator close failed during error cleanup", out.getvalue())

    def test_sim_close_still_raises_on_clean_episode(self):
        sim = _MinimalSim(close_error=RuntimeError("clean close failure"))
        target = ObjectEstimate("body-5", "blue", 54.0, 8.0, 5.0, 5.0, 0.95, True, 5)
        with patch.object(harness, "perceive", return_value=_observation((target,))), \
             patch.object(harness, "choose_actions", return_value=(Action("done", object_id="body-5", goal_xy_cm=(54.0, 8.0)),)), \
             patch.object(harness, "verify_placement", return_value=PlacementVerification(True, True, True, True, True, 0.0, "ok")):
            with self.assertRaisesRegex(RuntimeError, "clean close failure"):
                harness.run_episode(
                    "move cube",
                    sim_factory=lambda scene, gui=False: sim,
                    max_turns=1,
                )
        self.assertTrue(sim.closed)

    def test_done_action_rejects_bool_or_bad_length_goal_xy(self):
        for bad_goal in ((True, 8.0), (54.0,), (54.0, 8.0, 0.0)):
            sim = _MinimalSim()
            target = ObjectEstimate("body-5", "blue", 54.0, 8.0, 5.0, 5.0, 0.95, True, 5)
            with patch.object(harness, "perceive", return_value=_observation((target,))), \
                 patch.object(harness, "choose_actions", return_value=(Action("done", object_id="body-5", goal_xy_cm=bad_goal),)):
                with self.assertRaisesRegex(RuntimeError, "2-element numeric goal_xy_cm"):
                    harness.run_episode(
                        "move cube",
                        sim_factory=lambda scene, gui=False: sim,
                        max_turns=1,
                    )


class Wave2RunLoggerTests(unittest.TestCase):
    def test_finish_does_not_cache_state_when_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            logger = RunLogger(run_dir, manifest={"task": "t", "model_id": "m"})
            with patch("roboarm.run_logging.session._write_json", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    logger.finish(success=True, outcome_kind="verified_success")
            self.assertFalse(logger._finished)
            self.assertIsNone(logger._summary)
            self.assertFalse(logger._events.closed)

            summary = logger.finish(success=True, outcome_kind="verified_success")
            self.assertTrue(logger._finished)
            self.assertEqual(summary["outcome_kind"], "verified_success")
            self.assertTrue((run_dir / "summary.json").is_file())
            persisted = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["outcome_kind"], "verified_success")
            events = [
                json.loads(line)
                for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            episode_end_events = [e for e in events if e["kind"] == "episode_end"]
            self.assertEqual(len(episode_end_events), 1)
            self.assertTrue(logger._events.closed)

    def test_append_does_not_increment_event_count_on_write_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            logger = RunLogger(run_dir, manifest={"task": "t", "model_id": "m"})
            before = logger._event_count
            with patch.object(logger._events, "write", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    logger._append("custom", 1, {"k": "v"})
            self.assertEqual(logger._event_count, before)
            logger.close()

    def test_log_observation_handles_string_turn_via_safe_int(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            logger = RunLogger(run_dir, manifest={"task": "t", "model_id": "m"})
            logger.log_observation("1", {"frame_id": 10, "views": []})
            self.assertIn(1, logger._turn_images)
            self.assertEqual(logger.turns_started, 1)
            logger.close()


class Wave2CliWarningTests(unittest.TestCase):
    def test_max_tasks_without_evaluate_catalog_warns_to_stderr(self):
        err = io.StringIO()
        with patch.object(sys, "argv", ["roboarm", "--max-tasks", "2"]), \
             patch.object(cli, "run", return_value=None) as run_mock, \
             redirect_stderr(err):
            cli.main()
        run_mock.assert_called_once()
        self.assertIn("--max-tasks", err.getvalue())

    def test_gui_with_evaluate_catalog_warns_to_stderr(self):
        err = io.StringIO()
        out = io.StringIO()
        with patch.object(sys, "argv", ["roboarm", "--evaluate-catalog", "--gui"]), \
             patch.object(cli, "run_catalog", return_value=[]) as catalog_mock, \
             redirect_stderr(err), redirect_stdout(out):
            cli.main()
        catalog_mock.assert_called_once()
        self.assertIn("--gui", err.getvalue())


if __name__ == "__main__":
    unittest.main()
