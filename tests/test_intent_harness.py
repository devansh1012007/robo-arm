"""Isolated tests for model request history and bounded transport retries."""
import hashlib
import io
import json
import os
import urllib.error
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from roboarm import intent, settings
from roboarm.types import CameraFrame, CameraInfo, ObjectEstimate, Observation


class CallbackBoom(RuntimeError):
    pass


BOOM = CallbackBoom("caller callback exploded")
CREDENTIAL_ERROR = "model artifact must not contain credentials, session IDs, or request headers"


class StubRng:
    """Deterministic rng stand-in: yields queued values, then 0.0."""

    def __init__(self, values=()):
        self._values = iter(values)

    def random(self):
        return next(self._values, 0.0)


def observation(objects=()):
    class Row:
        def tobytes(self):
            return b"\x00" * 6
    class RGB:
        shape = (2, 2, 3)
        def __getitem__(self, index):
            return Row()
    camera = CameraInfo(2, 2, .01, 2., (), (), (0., 0., 1.), (0., 0., 0.), 60., 0., (0., 0.))
    frame = CameraFrame(7, 1., RGB(), None, None, camera)
    return Observation(frame, tuple(objects))


def response(action):
    payload = {"choices": [{"message": {"content": json.dumps(action)}}]}
    response_obj = Mock()
    response_obj.__enter__ = Mock(return_value=response_obj)
    response_obj.__exit__ = Mock(return_value=False)
    response_obj.read.return_value = json.dumps(payload).encode()
    return response_obj


def raw_payload_response(payload):
    response_obj = Mock()
    response_obj.__enter__ = Mock(return_value=response_obj)
    response_obj.__exit__ = Mock(return_value=False)
    response_obj.read.return_value = json.dumps(payload).encode()
    return response_obj


class IntentHarnessTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # Shield every test from ambient ROBOARM_MODEL_* values (shell env or
        # a CWD .env loaded via setdefault): empty means "use the default".
        policy_vars = (
            settings.MODEL_REQUEST_TIMEOUT_ENV,
            settings.MODEL_REQUEST_MAX_ATTEMPTS_ENV,
            settings.MODEL_REQUEST_BACKOFF_BASE_ENV,
            settings.MODEL_REQUEST_BACKOFF_MAX_ENV,
        )
        patcher = patch.dict(os.environ, {name: "" for name in policy_vars})
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_done_claim_must_name_a_visible_depth_valid_object_and_goal(self, urlopen):
        target = ObjectEstimate("body-5", "blue", 40, 42, 5, 5, .95, True, 5)
        urlopen.return_value = response({"kind": "done", "object_id": "body-5", "goal_xy_cm": [40, 42]})
        action = intent.choose_action("place the blue cube at 40,42", observation((target,)))
        self.assertEqual(action.kind, "done")
        self.assertEqual(action.object_id, "body-5")
        self.assertEqual(action.goal_xy_cm, (40, 42))

        urlopen.return_value = response({"kind": "done", "object_id": "body-9", "goal_xy_cm": [40, 42]})
        with self.assertRaisesRegex(RuntimeError, "currently visible"):
            intent.choose_action("place the blue cube at 40,42", observation((target,)))

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_raising_on_request_does_not_replace_success_or_warn_twice(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        seen = []

        def raising(trace):
            seen.append(trace)
            raise BOOM

        out = io.StringIO()
        with redirect_stdout(out):
            action = intent.choose_action("sort", observation(), on_request=raising)
        self.assertEqual(action.kind, "gripper")
        self.assertEqual(seen[0]["callback_error"], "CallbackBoom: caller callback exploded")
        self.assertEqual(
            out.getvalue().count("warning: on_request callback failed: CallbackBoom: caller callback exploded"), 1)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_value_error_on_request_does_not_replace_success(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        seen = []

        def raising(trace):
            seen.append(trace)
            raise ValueError(CREDENTIAL_ERROR)

        out = io.StringIO()
        with redirect_stdout(out):
            action = intent.choose_action("sort", observation(), on_request=raising)
        self.assertEqual(action.kind, "gripper")
        self.assertEqual(seen[0]["callback_error"], f"ValueError: {CREDENTIAL_ERROR}")
        self.assertIn(f"warning: on_request callback failed: ValueError: {CREDENTIAL_ERROR}", out.getvalue())

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_non_raising_on_request_leaves_callback_error_none(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        seen = []
        action = intent.choose_action("sort", observation(), on_request=seen.append)
        self.assertEqual(action.kind, "gripper")
        self.assertIsNone(seen[0]["callback_error"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_raising_on_request_preserves_invalid_action_error(self, urlopen):
        urlopen.return_value = response({"kind": "teleport"})
        seen = []

        def raising(trace):
            seen.append(trace)
            raise BOOM

        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(RuntimeError) as raised:
            intent.choose_action("sort", observation(), on_request=raising)
        self.assertIsNot(raised.exception, BOOM)
        self.assertEqual(str(raised.exception), "model returned an invalid action: unsupported action")
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertEqual(str(raised.exception.__cause__), "unsupported action")
        self.assertEqual(seen[0]["error"], "unsupported action")
        self.assertEqual(seen[0]["callback_error"], "CallbackBoom: caller callback exploded")
        self.assertIn("warning: on_request callback failed: CallbackBoom: caller callback exploded", out.getvalue())

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_raising_on_request_preserves_transport_error_identity(self, urlopen):
        timeout = TimeoutError("slow")
        urlopen.side_effect = timeout
        seen = []

        def raising(trace):
            seen.append(trace)
            raise BOOM

        out = io.StringIO()
        with redirect_stdout(out), self.assertRaisesRegex(RuntimeError, "timed out after 2 attempts") as raised:
            intent.choose_action("sort", observation(), on_request=raising,
                                 max_request_attempts=2, sleep=lambda _: None, retry_rng=StubRng())
        self.assertIsNot(raised.exception, BOOM)
        self.assertIs(raised.exception.__cause__, timeout)
        self.assertEqual(seen[0]["attempts"], 2)
        self.assertEqual(seen[0]["error"], "slow")
        self.assertEqual(seen[0]["callback_error"], "CallbackBoom: caller callback exploded")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_keyboard_interrupt_from_on_request_propagates(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})

        def raising(trace):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            intent.choose_action("sort", observation(), on_request=raising)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent, "time")
    @patch.object(intent.urllib.request, "urlopen")
    def test_retry_transient_status_and_include_compact_history(self, urlopen, clock):
        urlopen.side_effect = [urllib.error.HTTPError("url", 503, "busy", {}, None), response({"kind": "gripper", "state": "open"})]
        action = intent.choose_action(
            "sort", observation(), [f"turn {i}" for i in range(8)],
            model_id="muse-ember-1.1", include_image=True, retry_rng=StubRng(),
        )
        self.assertEqual(action.kind, "gripper")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual([call.kwargs["timeout"] for call in urlopen.call_args_list],
                         [intent.REQUEST_TIMEOUT_SECONDS, 44.651])
        sent = json.loads(urlopen.call_args.args[0].data)
        summary = json.loads(sent["messages"][1]["content"][0]["text"])
        self.assertEqual(summary["recent_turns"], [f"turn {i}" for i in range(2, 8)])
        clock.sleep.assert_called_once_with(.5)


    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent, "time")
    @patch.object(intent.urllib.request, "urlopen", side_effect=TimeoutError("slow"))
    def test_transport_failure_is_bounded(self, urlopen, clock):
        with self.assertRaisesRegex(RuntimeError, "timed out after 3 attempts"):
            intent.choose_action("sort", observation(), retry_rng=StubRng())
        self.assertEqual(urlopen.call_count, intent.MAX_REQUEST_ATTEMPTS)
        self.assertEqual([call.args[0] for call in clock.sleep.call_args_list], [.5, 1.0])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent, "time")
    @patch.object(intent.urllib.request, "urlopen")
    def test_timeout_is_retried_and_recovery_is_reported(self, urlopen, clock):
        urlopen.side_effect = [TimeoutError("slow first response"), response({"kind": "gripper", "state": "open"})]
        events = []
        action = intent.choose_action("sort", observation(), on_request=events.append, retry_rng=StubRng())
        self.assertEqual(action.kind, "gripper")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(events[0]["attempts"], 2)
        self.assertEqual(events[0]["retry_count"], 1)
        self.assertEqual(events[0]["attempt_errors"], ["TimeoutError: slow first response"])
        records = events[0]["attempt_records"]
        self.assertEqual([r["attempt"] for r in records], [1, 2])
        self.assertEqual([r["outcome"] for r in records], ["timeout", "ok"])
        self.assertEqual([r["status_code"] for r in records], [None, 200])
        self.assertEqual([r["backoff_s_after"] for r in records], [.5, 0.0])
        self.assertEqual([r["http_error_body"] for r in records], [None, None])
        self.assertEqual(records[0]["error"], "TimeoutError: slow first response")
        self.assertIsNone(records[1]["error"])
        # New fields stay JSON-serializable (whole-event dumps is not asserted
        # here: the pre-existing latency_seconds is a MagicMock under the
        # patched clock above).
        self.assertTrue(all(isinstance(r["latency_s"], float) for r in records))
        json.dumps(records)
        clock.sleep.assert_called_once_with(.5)


    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_malformed_json_body_records_invalid_response_attempt(self, urlopen):
        bad = Mock()
        bad.__enter__ = Mock(return_value=bad)
        bad.__exit__ = Mock(return_value=False)
        bad.read.return_value = b"not-json{{"
        urlopen.return_value = bad
        events = []
        with self.assertRaisesRegex(RuntimeError, "model returned an invalid action"):
            intent.choose_action("sort", observation(), on_request=events.append)
        self.assertEqual(urlopen.call_count, 1)
        records = events[0]["attempt_records"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["attempt"], 1)
        self.assertEqual(records[0]["outcome"], "invalid_response")
        self.assertEqual(records[0]["status_code"], 200)
        self.assertEqual(records[0]["backoff_s_after"], 0.0)
        self.assertIsNone(records[0]["http_error_body"])
        self.assertIn("JSONDecodeError", records[0]["error"])
        json.dumps(records)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_shape_invalid_200_bodies_record_invalid_response_attempt(self, urlopen):
        # #13 boundary: the envelope must yield choices[0].message.content
        # (a string or object) before an attempt may be recorded "ok".
        cases = [
            ("missing choices", {"id": "x", "usage": {}}),
            ("choices empty", {"id": "x", "choices": []}),
            ("choices not an array", {"choices": {"message": {"content": "{}"}}}),
            ("choice not an object", {"choices": ["nope"]}),
            ("message missing", {"choices": [{"finish_reason": "stop"}]}),
            ("message not an object", {"choices": [{"message": "hi"}]}),
            ("content missing", {"choices": [{"message": {}}]}),
            ("content None", {"choices": [{"message": {"content": None}}]}),
            ("content number", {"choices": [{"message": {"content": 42}}]}),
            ("content array", {"choices": [{"message": {"content": []}}]}),
            ("top-level array", ["not", "an", "object"]),
            ("top-level string", "just a string"),
            ("top-level number", 42),
        ]
        for name, payload in cases:
            with self.subTest(name=name):
                urlopen.reset_mock()
                urlopen.return_value = raw_payload_response(payload)
                events = []
                with self.assertRaisesRegex(RuntimeError, "model returned an invalid action"):
                    intent.choose_action("sort", observation(), on_request=events.append)
                self.assertEqual(urlopen.call_count, 1)
                records = events[0]["attempt_records"]
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["attempt"], 1)
                self.assertEqual(records[0]["outcome"], "invalid_response")
                self.assertEqual(records[0]["status_code"], 200)
                self.assertEqual(records[0]["backoff_s_after"], 0.0)
                self.assertIsNone(records[0]["http_error_body"])
                self.assertTrue(records[0]["error"])
                json.dumps(records)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_action_validation_failure_after_valid_envelope_records_ok(self, urlopen):
        # Decision encoded (#13): once message content (str/object) is
        # extracted, transport/envelope succeeded, so the attempt stays
        # "ok"; content-JSON and action-field failures keep the existing
        # invalid-action RuntimeError path.
        cases = [
            ("content not JSON", "not-json{{"),
            ("action missing fields", json.dumps({"kind": "move", "x_cm": 1})),
            ("unsupported kind", json.dumps({"kind": "teleport"})),
            ("action out of workspace",
             json.dumps({"kind": "move", "x_cm": 99, "y_cm": 1, "z_cm": 1})),
        ]
        for name, content in cases:
            with self.subTest(name=name):
                urlopen.reset_mock()
                payload = {"choices": [{"message": {"content": content}}]}
                urlopen.return_value = raw_payload_response(payload)
                events = []
                with self.assertRaisesRegex(RuntimeError, "model returned an invalid action"):
                    intent.choose_action("sort", observation(), on_request=events.append)
                self.assertEqual(urlopen.call_count, 1)
                records = events[0]["attempt_records"]
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["outcome"], "ok")
                self.assertEqual(records[0]["status_code"], 200)
                self.assertIsNone(records[0]["error"])
                self.assertEqual(records[0]["backoff_s_after"], 0.0)
                self.assertIsNone(records[0]["http_error_body"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_dict_message_content_is_shape_valid(self, urlopen):
        payload = {"choices": [{"message": {"content": {"kind": "gripper", "state": "open"}}}]}
        urlopen.return_value = raw_payload_response(payload)
        events = []
        action = intent.choose_action("sort", observation(), on_request=events.append)
        self.assertEqual(action.kind, "gripper")
        self.assertEqual(events[0]["attempt_records"][0]["outcome"], "ok")
        self.assertEqual(events[0]["raw_response"], {"kind": "gripper", "state": "open"})

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_backoff_s_after_records_duration_slept_between_attempts(self, urlopen):
        urlopen.side_effect = [
            TimeoutError("slow"), TimeoutError("slow again"),
            response({"kind": "gripper", "state": "open"}),
        ]
        sleeps, events = [], []
        intent.choose_action("sort", observation(), on_request=events.append,
                             sleep=sleeps.append, retry_rng=StubRng())
        self.assertEqual(sleeps, [.5, 1.0])
        records = events[0]["attempt_records"]
        self.assertEqual([r["outcome"] for r in records], ["timeout", "timeout", "ok"])
        self.assertEqual([r["backoff_s_after"] for r in records], [.5, 1.0, 0.0])
        self.assertEqual([r["http_error_body"] for r in records], [None, None, None])
        json.dumps(records)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_backoff_s_after_is_zero_without_retry(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        sleeps, events = [], []
        intent.choose_action("sort", observation(), on_request=events.append,
                             sleep=sleeps.append, retry_rng=StubRng())
        self.assertEqual(sleeps, [])
        self.assertEqual([r["backoff_s_after"] for r in events[0]["attempt_records"]], [0.0])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_small_choice_fields_and_fingerprint_are_retained(self, urlopen):
        logprobs = {"content": [{"token": "x", "logprob": -0.1}]}
        payload = {
            "id": "resp-1",
            "system_fingerprint": "fp_123",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "logprobs": logprobs,
                "extra_field": {"a": 1},
                "message": {"content": json.dumps({"kind": "gripper", "state": "open"})},
            }],
        }
        urlopen.return_value = raw_payload_response(payload)
        events = []
        intent.choose_action("sort", observation(), on_request=events.append)
        self.assertEqual(events[0]["response_id"], "resp-1")
        self.assertEqual(events[0]["response_system_fingerprint"], "fp_123")
        self.assertEqual(events[0]["system_fingerprint"], "fp_123")
        # message/finish_reason are traced separately and not duplicated here.
        self.assertEqual(events[0]["response_choice_fields"], {
            "index": 0, "logprobs": logprobs, "extra_field": {"a": 1},
        })
        json.dumps(events[0]["response_choice_fields"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_system_fingerprint_falls_back_to_choice_field(self, urlopen):
        payload = {"id": "resp-2", "choices": [{
            "index": 0,
            "system_fingerprint": "fp-choice",
            "message": {"content": json.dumps({"kind": "gripper", "state": "open"})},
        }]}
        urlopen.return_value = raw_payload_response(payload)
        events = []
        intent.choose_action("sort", observation(), on_request=events.append)
        self.assertEqual(events[0]["response_system_fingerprint"], "fp-choice")
        self.assertEqual(events[0]["system_fingerprint"], "fp-choice")
        self.assertEqual(events[0]["response_choice_fields"]["system_fingerprint"], "fp-choice")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_system_fingerprint_precedence_and_alias_equality(self, urlopen):
        # #86: body fingerprint wins over choice; only a missing/null body
        # fingerprint falls back ("" is retained verbatim); neither present
        # leaves both aliases None. response_system_fingerprint always
        # equals its system_fingerprint alias.
        absent = object()
        cases = [
            ("both present, body wins", "fp-body", "fp-choice", "fp-body"),
            ("choice only", absent, "fp-choice", "fp-choice"),
            ("body null falls back", None, "fp-choice", "fp-choice"),
            ("body empty string retained", "", "fp-choice", ""),
            ("neither present", absent, absent, None),
        ]
        for name, body_fp, choice_fp, expected in cases:
            with self.subTest(name=name):
                urlopen.reset_mock()
                choice = {"index": 0,
                          "message": {"content": json.dumps({"kind": "gripper", "state": "open"})}}
                if choice_fp is not absent:
                    choice["system_fingerprint"] = choice_fp
                payload = {"id": "resp-fp", "choices": [choice]}
                if body_fp is not absent:
                    payload["system_fingerprint"] = body_fp
                urlopen.return_value = raw_payload_response(payload)
                events = []
                intent.choose_action("sort", observation(), on_request=events.append)
                self.assertEqual(events[0]["response_system_fingerprint"], expected)
                self.assertEqual(events[0]["system_fingerprint"], expected)
                self.assertEqual(events[0]["response_system_fingerprint"],
                                 events[0]["system_fingerprint"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_large_choice_fields_are_replaced_by_bounded_refs(self, urlopen):
        cases = [
            ("dict logprobs", {"content": [{"token": "t" * 3000}]}, ["content"]),
            ("list logprobs", [{"token": "t" * 3000}], []),
        ]
        for name, logprobs, expected_keys in cases:
            with self.subTest(name=name):
                urlopen.reset_mock()
                payload = {"choices": [{
                    "index": 0,
                    "logprobs": logprobs,
                    "message": {"content": json.dumps({"kind": "gripper", "state": "open"})},
                }]}
                urlopen.return_value = raw_payload_response(payload)
                events = []
                intent.choose_action("sort", observation(), on_request=events.append)
                ref = events[0]["response_choice_fields"]["logprobs"]
                encoded = json.dumps(logprobs, sort_keys=True).encode("utf-8")
                self.assertGreaterEqual(len(encoded), 2048)
                self.assertEqual(ref, {
                    "keys": expected_keys,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "length": len(encoded),
                })
                self.assertNotIn("t" * 100, json.dumps(events[0]))
                self.assertEqual(events[0]["response_choice_fields"]["index"], 0)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_choice_field_2048_byte_boundary_is_pinned(self, urlopen):
        # #86: verbatim iff serialized length < 2048 bytes; exactly 2048
        # becomes a {keys, sha256, length} ref. A plain string serializes
        # with two quote chars, so 2045/2046 x's land on 2047/2048 bytes.
        cases = [
            ("just under: 2047 bytes verbatim", "x" * 2045, 2047, True),
            ("at bound: 2048 bytes ref", "x" * 2046, 2048, False),
        ]
        for name, value, expected_length, verbatim in cases:
            with self.subTest(name=name):
                urlopen.reset_mock()
                encoded = json.dumps(value, sort_keys=True).encode("utf-8")
                self.assertEqual(len(encoded), expected_length)
                payload = {"choices": [{
                    "index": 0,
                    "logprobs": value,
                    "message": {"content": json.dumps({"kind": "gripper", "state": "open"})},
                }]}
                urlopen.return_value = raw_payload_response(payload)
                events = []
                intent.choose_action("sort", observation(), on_request=events.append)
                retained = events[0]["response_choice_fields"]["logprobs"]
                if verbatim:
                    self.assertEqual(retained, value)
                else:
                    self.assertEqual(retained, {
                        "keys": [],
                        "sha256": hashlib.sha256(encoded).hexdigest(),
                        "length": expected_length,
                    })

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_nonfinite_choice_fields_are_sanitized_for_strict_json(self, urlopen):
        # #85: providers emitting NaN/Infinity tokens must not poison the
        # trace; non-finite floats become string markers recursively and
        # the whole trace must survive a strict-JSON dump.
        logprobs = {"v": float("nan"), "w": float("inf"), "z": float("-inf"),
                    "nested": [float("nan"), {"deep": float("inf")}]}
        payload = {"choices": [{
            "index": 0,
            "logprobs": logprobs,
            "message": {"content": json.dumps({"kind": "gripper", "state": "open"})},
        }]}
        urlopen.return_value = raw_payload_response(payload)
        events = []
        intent.choose_action("sort", observation(), on_request=events.append)
        self.assertEqual(events[0]["response_choice_fields"], {
            "index": 0,
            "logprobs": {"v": "NaN", "w": "Infinity", "z": "-Infinity",
                         "nested": ["NaN", {"deep": "Infinity"}]},
        })
        json.dumps(events[0], allow_nan=False)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_http_error_body_is_captured_bounded_and_backoff_recorded(self, urlopen):
        body = b"E" * 2000
        urlopen.side_effect = [
            urllib.error.HTTPError("url", 503, "busy", {}, io.BytesIO(body)),
            response({"kind": "gripper", "state": "open"}),
        ]
        sleeps, events = [], []
        intent.choose_action("sort", observation(), on_request=events.append,
                             sleep=sleeps.append, retry_rng=StubRng())
        self.assertEqual(sleeps, [.5])
        records = events[0]["attempt_records"]
        self.assertEqual([r["outcome"] for r in records], ["http_error", "ok"])
        self.assertEqual(records[0]["status_code"], 503)
        self.assertEqual(records[0]["error"], "HTTP 503: busy")
        self.assertEqual(records[0]["http_error_body"], "E" * 512)
        self.assertEqual([r["backoff_s_after"] for r in records], [.5, 0.0])
        self.assertIsNone(records[1]["http_error_body"])
        json.dumps(records)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_http_error_without_body_records_null_body(self, urlopen):
        urlopen.side_effect = [
            urllib.error.HTTPError("url", 503, "busy", {}, None),
            response({"kind": "gripper", "state": "open"}),
        ]
        sleeps, events = [], []
        intent.choose_action("sort", observation(), on_request=events.append,
                             sleep=sleeps.append, retry_rng=StubRng())
        records = events[0]["attempt_records"]
        self.assertIsNone(records[0]["http_error_body"])
        self.assertEqual([r["backoff_s_after"] for r in records], [.5, 0.0])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_http_error_body_non_utf8_is_replaced_not_raised(self, urlopen):
        urlopen.side_effect = urllib.error.HTTPError(
            "url", 400, "bad request", {}, io.BytesIO(b"\xff\xfe quota exceeded"))
        events = []
        with self.assertRaisesRegex(RuntimeError, r"HTTP 400"):
            intent.choose_action("sort", observation(), on_request=events.append,
                                 sleep=lambda _: None, retry_rng=StubRng())
        records = events[0]["attempt_records"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["outcome"], "http_error")
        self.assertEqual(records[0]["status_code"], 400)
        self.assertIn("quota exceeded", records[0]["http_error_body"])
        self.assertIn("\ufffd", records[0]["http_error_body"])
        self.assertEqual(records[0]["backoff_s_after"], 0.0)
        json.dumps(records)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_http_error_body_truncates_to_512_chars_not_bytes(self, urlopen):
        # #84: the limit is 512 decoded chars. "é" is 2 UTF-8 bytes and
        # "🙂" is 4, so a byte-based capture would retain far fewer chars
        # (and could split a sequence into a replacement char).
        for char in ("é", "🙂"):
            with self.subTest(char=char):
                urlopen.reset_mock()
                body = (char * 2000).encode("utf-8")
                urlopen.side_effect = urllib.error.HTTPError(
                    "url", 400, "bad request", {}, io.BytesIO(body))
                events = []
                with self.assertRaisesRegex(RuntimeError, r"HTTP 400"):
                    intent.choose_action("sort", observation(), on_request=events.append,
                                         sleep=lambda _: None, retry_rng=StubRng())
                captured = events[0]["attempt_records"][0]["http_error_body"]
                self.assertEqual(captured, char * 512)
                self.assertEqual(len(captured), 512)
                self.assertNotIn("\ufffd", captured)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_reasoning_details_marks_reasoning_present(self, urlopen):
        details = [{"type": "reasoning.text", "text": "hmm"}]
        payload = {"choices": [{"message": {"content": json.dumps({"kind": "gripper", "state": "open"}),
                                             "reasoning_details": details}}],
                   "usage": {"completion_tokens": 42, "prompt_tokens": 10}}
        resp = Mock()
        resp.__enter__ = Mock(return_value=resp)
        resp.__exit__ = Mock(return_value=False)
        resp.read.return_value = json.dumps(payload).encode()
        urlopen.return_value = resp
        events = []
        intent.choose_action("sort", observation(), on_request=events.append)
        self.assertTrue(events[0]["reasoning_present"])
        self.assertEqual(events[0]["response_message"]["reasoning_details"], details)
        self.assertEqual(events[0]["completion_tokens"], 42)
        self.assertEqual(events[0]["reasoning_chars"],
                         len(json.dumps(details, sort_keys=True, default=str)))
        self.assertEqual(events[0]["attempt_records"][0]["status_code"], 200)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen", side_effect=TimeoutError("read timed out"))
    def test_all_attempts_timeout_names_timeout_attempts_and_budget(self, urlopen):
        # Default sequence is the measured percentile formula (pinned in
        # test_settings_policy_defaults_env_and_validation); here it is read
        # from the policy so the budget text is checked against the trace.
        policy = settings.model_request_policy()
        timeouts = policy.attempt_timeouts_seconds
        timeouts_text = ", ".join(f"{value:g}s" for value in timeouts)
        sleeps, events = [], []
        with self.assertRaisesRegex(
            RuntimeError,
            r"timed out after 3 attempts \(per-attempt timeouts "
            + timeouts_text.replace(",", r",")
            + rf", nominal worst-case turn budget {policy.worst_case_seconds:g}s; "
            r"per-attempt socket timeouts, not a total deadline\)",
        ):
            intent.choose_action("sort", observation(), on_request=events.append,
                                 sleep=sleeps.append, retry_rng=StubRng())
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual([call.kwargs["timeout"] for call in urlopen.call_args_list],
                         list(timeouts))
        self.assertEqual(sleeps, [.5, 1.0])
        self.assertEqual(events[0]["attempts"], 3)
        self.assertEqual(events[0]["request_timeout_seconds"], timeouts[0])
        self.assertEqual(events[0]["attempt_timeouts_seconds"], list(timeouts))
        self.assertEqual(events[0]["worst_case_seconds"], policy.worst_case_seconds)
        self.assertEqual(events[0]["attempt_errors"], ["TimeoutError: read timed out"] * 3)
        records = events[0]["attempt_records"]
        self.assertEqual([r["attempt"] for r in records], [1, 2, 3])
        self.assertEqual([r["timeout_s"] for r in records], list(timeouts))
        self.assertEqual([r["outcome"] for r in records], ["timeout"] * 3)
        self.assertEqual([r["status_code"] for r in records], [None] * 3)
        self.assertTrue(all(isinstance(r["latency_s"], float) and r["latency_s"] >= 0 for r in records))
        json.dumps(events[0])  # trace stays JSON-serializable

    def test_exhausted_exceptions_carry_structured_outcome_kind(self):
        cases = [
            ("timeout", TimeoutError("read timed out"), "timeout", "timed out after 3 attempts"),
            ("http", urllib.error.HTTPError("url", 503, "busy", {}, None), "http_error",
             "OpenCode Go vision request failed (HTTP 503) after 3 attempts"),
            ("dns", urllib.error.URLError("Name or service not known"), "transport_error",
             "failed after 3 attempts"),
        ]
        for name, error, expected_kind, message_part in cases:
            with self.subTest(name=name), patch.dict("os.environ", {"OPENAI_API_KEY": "test"}), \
                    patch.object(intent.urllib.request, "urlopen", side_effect=error), \
                    self.assertRaises(RuntimeError) as raised:
                intent.choose_action("sort", observation(), sleep=lambda _: None, retry_rng=StubRng())
            self.assertEqual(raised.exception.outcome_kind, expected_kind)
            self.assertIn(message_part, str(raised.exception))
            self.assertIs(raised.exception.__cause__, error)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen", side_effect=TimeoutError("read timed out"))
    def test_backoff_ceiling_and_jitter_follow_policy(self, urlopen):
        sleeps = []
        env = {
            "ROBOARM_MODEL_TIMEOUT_SECONDS": "5",
            "ROBOARM_MODEL_BACKOFF_BASE_SECONDS": "4",
            "ROBOARM_MODEL_BACKOFF_MAX_SECONDS": "8",
        }
        with patch.dict("os.environ", env):
            with self.assertRaisesRegex(RuntimeError, "timed out after 3 attempts"):
                intent.choose_action("sort", observation(), sleep=sleeps.append,
                                     retry_rng=StubRng([0.0, 1.0]))
        # Ceilings 4s then 8s (cap): 4 * (0.5 + 0.5*0.0) = 2, then 8 * (0.5 + 0.5*1.0) = 8.
        self.assertEqual(sleeps, [2.0, 8.0])
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 5.0)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen", side_effect=TimeoutError("read timed out"))
    def test_explicit_timeout_and_attempt_overrides(self, urlopen):
        with self.assertRaisesRegex(
            RuntimeError,
            r"timed out after 2 attempts \(per-attempt timeouts 5s, 5s, nominal worst-case "
            r"turn budget 11s; per-attempt socket timeouts, not a total deadline\)",
        ):
            intent.choose_action("sort", observation(), request_timeout_seconds=5,
                                 max_request_attempts=2, sleep=lambda _: None, retry_rng=StubRng())
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual([call.kwargs["timeout"] for call in urlopen.call_args_list], [5.0, 5.0])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test", "ROBOARM_MODEL_TIMEOUT_SECONDS": "7.5"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_env_timeout_override_is_used_and_traced(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        events = []
        intent.choose_action("sort", observation(), on_request=events.append)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 7.5)
        self.assertEqual(events[0]["request_timeout_seconds"], 7.5)
        self.assertEqual(events[0]["attempt_timeouts_seconds"], [7.5, 7.5, 7.5])
        self.assertEqual(events[0]["attempt_records"][0]["timeout_s"], 7.5)
        # Payload shape is unchanged by the timing policy.
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    def test_settings_policy_defaults_env_and_validation(self):
        policy = settings.model_request_policy()
        # Measured 2027-01-02 pooled percentiles (n=160; probe + historical
        # secondary): attempt1=1.5*p75, retry1=p95, retry2=1.5*max.
        self.assertEqual(policy.attempt_timeouts_seconds, (29.202, 44.651, 87.441))
        self.assertEqual(policy.timeout_seconds, 29.202)
        self.assertEqual(policy.attempt_timeout(0), 29.202)
        self.assertEqual(policy.attempt_timeout(1), 44.651)
        self.assertEqual(policy.attempt_timeout(2), 87.441)
        self.assertEqual(policy.max_attempts, 3)
        self.assertAlmostEqual(policy.worst_case_seconds, 164.294, places=6)
        env = {
            "ROBOARM_MODEL_TIMEOUT_SECONDS": "7.5",
            "ROBOARM_MODEL_MAX_ATTEMPTS": "2",
            "ROBOARM_MODEL_BACKOFF_BASE_SECONDS": "0.25",
            "ROBOARM_MODEL_BACKOFF_MAX_SECONDS": "4",
        }
        with patch.dict("os.environ", env):
            overridden = settings.model_request_policy()
        self.assertEqual(overridden.timeout_seconds, 7.5)
        self.assertEqual(overridden.max_attempts, 2)
        self.assertEqual(overridden.worst_case_seconds, 15.25)
        with patch.dict("os.environ", {"ROBOARM_MODEL_TIMEOUT_SECONDS": "soon"}):
            with self.assertRaisesRegex(ValueError, "ROBOARM_MODEL_TIMEOUT_SECONDS"):
                settings.model_request_policy()
        with patch.dict("os.environ", {"ROBOARM_MODEL_MAX_ATTEMPTS": "0"}):
            with self.assertRaisesRegex(ValueError, "ROBOARM_MODEL_MAX_ATTEMPTS"):
                settings.model_request_policy()
        # Combined cap via env (#94/G24): timeout=600 alone composes to 1803 s,
        # and the mapper prefixes all timeout variables (matched first).
        combined_prefix = (
            r"ROBOARM_MODEL_TIMEOUT_SECONDS\+ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS\+"
            r"ROBOARM_MODEL_MAX_ATTEMPTS\+"
            r"ROBOARM_MODEL_BACKOFF_BASE_SECONDS\+ROBOARM_MODEL_BACKOFF_MAX_SECONDS"
            r": model request worst_case_seconds .* exceeds combined cap 600s"
        )
        with patch.dict("os.environ", {"ROBOARM_MODEL_TIMEOUT_SECONDS": "600"}):
            with self.assertRaisesRegex(ValueError, combined_prefix):
                settings.model_request_policy()
        with patch.dict("os.environ", {"ROBOARM_MODEL_MAX_ATTEMPTS": "10"}):
            with self.assertRaisesRegex(ValueError, combined_prefix):
                settings.model_request_policy()

    def test_settings_policy_validation_bounds_and_messages(self):
        with self.assertRaisesRegex(ValueError, "attempt timeout must be a number"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=("soon",))
        with self.assertRaisesRegex(ValueError, "attempt timeout must be finite"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(float("inf"),))
        with self.assertRaisesRegex(ValueError, "attempt timeout must be finite"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(float("nan"),))
        with self.assertRaisesRegex(ValueError, r"attempt timeout must be <= 600s"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(601,))
        with self.assertRaisesRegex(ValueError, "attempt timeouts must be a tuple/list"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=60)
        with self.assertRaisesRegex(ValueError, "attempt timeouts must be a tuple/list"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds="60")
        with self.assertRaisesRegex(ValueError, "attempt timeouts must be non-empty"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=())
        with self.assertRaisesRegex(ValueError, "attempt timeout must be a number"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(True,))
        with self.assertRaisesRegex(ValueError, "attempt timeout must be > 0"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(0,))
        with self.assertRaisesRegex(ValueError, r"max attempts must be <= 10"):
            settings.ModelRequestPolicy(max_attempts=11)
        with self.assertRaisesRegex(ValueError, "max attempts must be a positive integer"):
            settings.ModelRequestPolicy(max_attempts="3")
        self.assertEqual(settings.ModelRequestPolicy(max_attempts=2.0).max_attempts, 2)
        with self.assertRaisesRegex(ValueError, "backoff max must be >= backoff base"):
            settings.ModelRequestPolicy(backoff_base_seconds=8, backoff_max_seconds=1)
        # Combined worst-case cap (#94/G24): per-field-legal compositions whose
        # nominal budget exceeds 600 s are rejected after coercion.
        with self.assertRaisesRegex(ValueError, r"worst_case_seconds .* exceeds combined cap 600s"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(600,), max_attempts=10,
                                        backoff_base_seconds=600, backoff_max_seconds=600)
        with self.assertRaisesRegex(ValueError, r"worst_case_seconds 1803\.0s exceeds combined cap 600s"):
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(600, 600, 600))
        with self.assertRaisesRegex(ValueError, r"worst_case_seconds .* exceeds combined cap 600s"):
            settings.ModelRequestPolicy(max_attempts=10)
        # Exactly at the cap is accepted (> not >=), as is a legit slower endpoint.
        self.assertEqual(
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(600,), max_attempts=1).worst_case_seconds, 600.0)
        self.assertEqual(
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(120, 120, 120), max_attempts=3).worst_case_seconds, 363.0)
        with patch.dict("os.environ", {"ROBOARM_MODEL_TIMEOUT_SECONDS": "inf"}):
            with self.assertRaisesRegex(ValueError, "ROBOARM_MODEL_TIMEOUT_SECONDS: model request attempt timeout must be finite"):
                settings.model_request_policy()

    def test_settings_policy_attempt_timeout_sequence_and_env(self):
        # Percentile basis pinned to the 2027-01-02 pooled probe (n=160):
        # p50/p75/p90/p95/max below; owner formula gives the default tuple.
        self.assertEqual(settings.MODEL_REQUEST_LATENCY_P50_SECONDS, 9.093)
        self.assertEqual(settings.MODEL_REQUEST_LATENCY_P75_SECONDS, 19.468)
        self.assertEqual(settings.MODEL_REQUEST_LATENCY_P90_SECONDS, 34.252)
        self.assertEqual(settings.MODEL_REQUEST_LATENCY_P95_SECONDS, 44.651)
        self.assertEqual(settings.MODEL_REQUEST_LATENCY_MAX_SECONDS, 58.294)
        self.assertEqual(settings.MODEL_REQUEST_LATENCY_SAMPLE_COUNT, 160)
        self.assertEqual(
            settings.MODEL_REQUEST_ATTEMPT_TIMEOUTS_SECONDS,
            (round(1.5 * 19.468, 3), 44.651, round(1.5 * 58.294, 3)),
        )
        self.assertGreaterEqual(
            settings.MODEL_REQUEST_WORST_CASE_UPPER_BOUND_SECONDS,
            settings.ModelRequestPolicy().worst_case_seconds,
        )
        # Normalisation: repeat-last extension and truncation.
        self.assertEqual(
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(5,), max_attempts=3).attempt_timeouts_seconds,
            (5.0, 5.0, 5.0))
        self.assertEqual(
            settings.ModelRequestPolicy(attempt_timeouts_seconds=(5, 10, 20, 30), max_attempts=2).attempt_timeouts_seconds,
            (5.0, 10.0))
        policy = settings.ModelRequestPolicy()
        for bad in (3, -1, "0", True, 1.0):
            with self.subTest(bad=bad), self.assertRaises(IndexError):
                policy.attempt_timeout(bad)
        # Scalar env override applies uniformly; sequence env wins over it.
        with patch.dict("os.environ", {"ROBOARM_MODEL_TIMEOUT_SECONDS": "7.5"}):
            self.assertEqual(settings.model_request_policy().attempt_timeouts_seconds, (7.5, 7.5, 7.5))
        with patch.dict("os.environ", {
            "ROBOARM_MODEL_TIMEOUT_SECONDS": "7.5",
            "ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS": "5,10,20",
        }):
            self.assertEqual(settings.model_request_policy().attempt_timeouts_seconds, (5.0, 10.0, 20.0))
        with patch.dict("os.environ", {
            "ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS": "5,10",
            "ROBOARM_MODEL_MAX_ATTEMPTS": "4",
        }):
            self.assertEqual(settings.model_request_policy().attempt_timeouts_seconds, (5.0, 10.0, 10.0, 10.0))
        for raw in ("5,,10", "soon", "5,"):
            with self.subTest(raw=raw), patch.dict(
                    "os.environ", {"ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS": raw}):
                with self.assertRaisesRegex(ValueError, "ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS"):
                    settings.model_request_policy()

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_batched_actions_are_parsed_in_order(self, urlopen):
        urlopen.return_value = response({"actions": [
            {"kind": "move", "x_cm": 20, "y_cm": 20, "z_cm": 15},
            {"kind": "gripper", "state": "closed"},
        ]})
        events = []
        actions = intent.choose_actions("pick and grasp", observation(), on_request=events.append)
        self.assertEqual([item.kind for item in actions], ["move", "gripper"])
        self.assertEqual(actions[0].x_cm, 20)
        self.assertEqual(actions[1].state, "closed")
        self.assertEqual(events[0]["parsed_actions"][1]["kind"], "gripper")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_batch_larger_than_limit_is_rejected(self, urlopen):
        urlopen.return_value = response({"actions": [
            {"kind": "gripper", "state": "open"}
            for _ in range(intent.MAX_BATCH_ACTIONS + 1)
        ]})
        with self.assertRaisesRegex(RuntimeError, "action batch must contain"):
            intent.choose_actions("sort", observation())

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_prompt_states_grasp_depth_contract_and_summary_grasp_z(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        objects = (
            ObjectEstimate("body-5", "blue", 40, 42, 5, 5, .95, True, 5),
            ObjectEstimate("body-6", "red", 20, 20, 8, 5, .9, True, 6),
            ObjectEstimate("body-7", "green", 20, 40, 3, 5, .9, True, 7),
        )
        events = []
        intent.choose_action("pick up the blue cube", observation(objects), on_request=events.append)
        # v5 (#19/#78) distinguishes traces carrying the visible-top/diagnostics
        # summary and grasp-batching clause from v4 (#24) traces.
        self.assertEqual(intent.PROMPT_VERSION, "bounded-rgbd-next-action-v5")
        self.assertEqual(events[0]["prompt_version"], "bounded-rgbd-next-action-v5")
        prompt = events[0]["system_prompt"]
        self.assertIn("height_cm is the estimated object top", prompt)
        self.assertIn("median_surface_cm well below height_cm", prompt)
        self.assertIn('source_frame "wrist"', prompt)
        self.assertIn("width_cm is the largest visible horizontal extent", prompt)
        self.assertIn("depth_valid=false or visible_px<5", prompt)
        self.assertIn("do not descend to or close on them", prompt)
        self.assertIn("retain the last reliable pose/grasp_z_cm", prompt)
        self.assertIn("grasp_z_cm in the sensor summary is the authoritative descend-to height", prompt)
        self.assertIn("fingertip tips sit about 3.1 cm below commanded z_cm", prompt)
        self.assertIn("height_cm/2+3.1", prompt)
        self.assertIn("never a separate descend target", prompt)
        self.assertIn("descend and close as separate checked steps in separate responses", prompt)
        self.assertIn("Never batch a descend to grasp_z_cm and a close in the same response", prompt)
        self.assertIn("do not close the gripper from a hover z_cm above grasp_z_cm", prompt)
        self.assertNotIn("descend to about this z_cm", prompt)
        self.assertNotIn("about height_cm, and at least", prompt)
        self.assertIn("retain its last reliable x_cm/y_cm and grasp_z_cm", prompt)
        self.assertIn("centre with the wrist image", prompt)
        self.assertIn("do not chase sliver x_cm/y_cm/height_cm", prompt)
        self.assertIn("back off and re-observe if it is lost", prompt)
        self.assertIn("settled and retried internally a bounded number of times by the simulator", prompt)
        self.assertIn("instead of repeating the same target unchanged", prompt)
        # grasp_z_cm = round(max(height_cm, height_cm/2 + 3.1), 1): 5 -> 5.6, 8 -> 8.0, 3 -> 4.6.
        by_id = {item["id"]: item for item in events[0]["sensor_summary"]["objects_from_rgbd_segmentation"]}
        self.assertEqual(by_id["body-5"]["grasp_z_cm"], 5.6)
        self.assertEqual(by_id["body-6"]["grasp_z_cm"], 8.0)
        self.assertEqual(by_id["body-7"]["grasp_z_cm"], 4.6)
        # Legacy-constructed estimates (dataclass defaults) surface sane
        # diagnostic defaults; bbox_px is never exposed to the model.
        for item in by_id.values():
            self.assertEqual(item["source_frame"], "primary")
            self.assertEqual(item["visible_px"], 0)
            self.assertEqual(item["depth_valid_fraction"], 1.0)
            self.assertIsNone(item["median_surface_cm"])
            self.assertNotIn("bbox_px", item)
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertIn("grasp_z_cm in the sensor summary is the authoritative descend-to height", payload["messages"][0]["content"])
        self.assertIn("Never batch a descend to grasp_z_cm and a close in the same response", payload["messages"][0]["content"])
        sent_summary = json.loads(payload["messages"][1]["content"][0]["text"])
        sent_by_id = {item["id"]: item for item in sent_summary["objects_from_rgbd_segmentation"]}
        self.assertEqual(sent_by_id["body-5"]["grasp_z_cm"], 5.6)
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_summary_exposes_diagnostics_and_tolerates_legacy_fakes(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        diagnostic = ObjectEstimate(
            "body-5", "blue", 35, 16, 5, 5, .5, False, 5,
            visible_px=7, source_frame="wrist", bbox_px=(0, 0, 1, 9),
            depth_valid_fraction=0.666, median_surface_height_cm=2.84)
        legacy_fake = SimpleNamespace(
            object_id="body-6", color="red", x_cm=42, y_cm=42, height_cm=8,
            width_cm=5, confidence=.9, depth_valid=True, segmentation_id=6)
        events = []
        intent.choose_action("pick", observation((diagnostic, legacy_fake)), on_request=events.append)
        by_id = {item["id"]: item for item in events[0]["sensor_summary"]["objects_from_rgbd_segmentation"]}
        self.assertEqual(by_id["body-5"]["source_frame"], "wrist")
        self.assertEqual(by_id["body-5"]["visible_px"], 7)
        self.assertEqual(by_id["body-5"]["depth_valid_fraction"], 0.67)
        self.assertEqual(by_id["body-5"]["median_surface_cm"], 2.8)
        self.assertNotIn("bbox_px", by_id["body-5"])
        self.assertEqual(by_id["body-6"]["source_frame"], "primary")
        self.assertEqual(by_id["body-6"]["visible_px"], 0)
        self.assertEqual(by_id["body-6"]["depth_valid_fraction"], 1.0)
        self.assertIsNone(by_id["body-6"]["median_surface_cm"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_multiview_payload_sends_primary_and_auxiliary_rgb(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        primary = observation().frame
        auxiliary = SimpleNamespace(
            frame_id=8,
            captured_at=2.,
            rgb=primary.rgb,
            camera=primary.camera,
        )
        frame = SimpleNamespace(
            frame_id=primary.frame_id,
            captured_at=primary.captured_at,
            rgb=primary.rgb,
            camera=primary.camera,
            auxiliary_frames=(auxiliary,),
        )
        events = []
        intent.choose_actions(
            "grasp", SimpleNamespace(frame=frame, objects=()), on_request=events.append
        )
        payload = json.loads(urlopen.call_args.args[0].data)
        content = payload["messages"][1]["content"]
        self.assertEqual(sum(item["type"] == "image_url" for item in content), 2)
        summary = json.loads(content[0]["text"])
        self.assertEqual(summary["image_order"], ["workspace_camera", "auxiliary_camera_0"])
        self.assertIn("fixed workspace camera first", payload["messages"][0]["content"])
        self.assertEqual(len(summary["additional_cameras"]), 1)
        self.assertEqual(events[0]["input_mode"], "rgb_multi_view_plus_sensor_summary")
        self.assertEqual(events[0]["view_count"], 2)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_recovery_mode_rejects_a_multi_action_response(self, urlopen):
        urlopen.return_value = response({"actions": [
            {"kind": "gripper", "state": "open"},
            {"kind": "move", "x_cm": 20, "y_cm": 20, "z_cm": 15},
        ]})
        with self.assertRaisesRegex(RuntimeError, "recovery mode requires exactly one action"):
            intent.choose_actions("recover", observation(), force_single=True)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-secret"})
    @patch.object(intent.urllib.request, "urlopen")
    def test_image_model_gets_rgb_and_sensor_summary_with_sanitized_request_trace(self, urlopen):
        urlopen.return_value = response({"kind": "gripper", "state": "open"})
        events = []
        action = intent.choose_action(
            "sort the blue cube", observation(), model_id="muse-ember-1.1",
            include_image=True, structured_output=False, session_id="episode-session", on_request=events.append,
        )
        sent_request = urlopen.call_args.args[0]
        payload = json.loads(sent_request.data)
        self.assertEqual(payload["model"], "muse-ember-1.1")
        self.assertNotIn("response_format", payload)
        content = payload["messages"][1]["content"]
        self.assertIsInstance(content, list)
        self.assertIn("image_url", content[1])
        self.assertEqual(sent_request.get_header("X-opencode-session"), "episode-session")
        self.assertEqual(action.state, "open")
        self.assertEqual(events[0]["input_mode"], "rgb_plus_sensor_summary")
        self.assertEqual(events[0]["parsed_action"]["state"], "open")
        self.assertIn("recent history can be stale", events[0]["system_prompt"])
        self.assertIn("do not repeat that rejected action or claim unchanged", events[0]["system_prompt"])
        self.assertNotIn("test-secret", json.dumps(events[0]))
        self.assertNotIn("Authorization", events[0])

