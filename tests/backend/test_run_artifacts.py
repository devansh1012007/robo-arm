"""Per-run artifact logging tests (mocked model, temp dirs, no live calls)."""
import base64
import hashlib
import io
import json
import os
import platform
import struct
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from roboarm import cli, harness, intent, settings
from roboarm.harness import _observation_payload, capture_diagnostic_ground_truth
from roboarm.run_logging import (
    NULL_LOGGER,
    NullRunLogger,
    RunLogger,
    create_run_logger,
    default_run_dir,
    json_default,
    sanitize,
)
from roboarm.run_logging.diagnostics import DIAGNOSTICS_SCHEMA_VERSION
from roboarm.run_logging.media import encode_png
from roboarm.types import Action, ActionResult, CameraInfo, ObjectEstimate, Observation
from roboarm.verification import PlacementVerification


SECRET = "sk-test-secret-value-98765"
DONE = (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),)


class CallbackBoom(RuntimeError):
    pass


BOOM = CallbackBoom("caller callback exploded")
CREDENTIAL_ERROR = "model artifact must not contain credentials, session IDs, or request headers"


def make_observation(frame_id=1):
    camera = CameraInfo(
        3, 2, 0.01, 2.0, (1.0,) * 16, (2.0,) * 16, (0.45, 0.0, 1.45),
        (0.45, 0.0, 0.625), 60.0, 0.625, (0.15, -0.3),
    )
    wrist_camera = CameraInfo(
        3, 2, 0.015, 0.8, (3.0,) * 16, (4.0,) * 16, (0.35, -0.1, 0.8),
        (0.35, -0.1, 0.7), 75.0, 0.625, (0.15, -0.3),
    )
    auxiliary = SimpleNamespace(
        frame_id=frame_id, captured_at=1.5,
        rgb=np.full((2, 3, 3), 200, dtype=np.uint8),
        depth_m=np.full((2, 3), 0.3, dtype=np.float32),
        segmentation_ids=np.zeros((2, 3), dtype=np.int32),
        camera=wrist_camera,
    )
    frame = SimpleNamespace(
        frame_id=frame_id, captured_at=1.0,
        rgb=np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
        depth_m=np.ones((2, 3), dtype=np.float32),
        segmentation_ids=np.zeros((2, 3), dtype=np.int32),
        camera=camera, auxiliary_frames=(auxiliary,),
    )
    obj = ObjectEstimate("body-5", "blue", 20.0, 20.0, 2.5, 5.0, 0.9, True, 5)
    return Observation(frame, (obj,))


class FakeP:
    def __init__(self, sim):
        self._sim = sim

    def getLinkState(self, robot, link, computeForwardKinematics=True, physicsClientId=None):
        pos = (0.35, -0.1, 0.705) if link == 11 else (0.35, -0.1, 0.675)
        return (None, None, None, None, pos, (0.0, 0.0, 0.0, 1.0))

    def getEulerFromQuaternion(self, orn, physicsClientId=None):
        return (3.141592653589793, 0.0, 0.0)

    def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
        positions = {5: (0.35, -0.1, 0.65), 6: (0.55, 0.1, 0.66)}
        return positions[body_id], (0.0, 0.0, 0.0, 1.0)

    def getAABB(self, body, link=-1, physicsClientId=None):
        if body == 5:
            return (0.325, -0.125, 0.625), (0.375, -0.075, 0.675)
        if body == 6:
            return (0.525, 0.075, 0.625), (0.575, 0.125, 0.695)
        if link == 11:
            return (0.34, -0.11, 0.695), (0.36, -0.09, 0.715)
        # Finger links: true tip (AABB low) sits 5 cm below the joint
        # origin at z=0.675, unlike the origin itself.
        return (0.33, -0.12, 0.625), (0.37, -0.08, 0.73)

    def getJointState(self, robot, joint, physicsClientId=None):
        position = 0.0 if self._sim.held is not None else 0.04
        return (position,) + (0.0,) * 7

    def invertTransform(self, pos, orn):
        return tuple(-float(v) for v in pos), orn

    def multiplyTransforms(self, a_pos, a_orn, b_pos, b_orn):
        return tuple(float(x) + float(y) for x, y in zip(a_pos, b_pos)), a_orn

    def getContactPoints(self, bodyA=None, physicsClientId=None):
        if self._sim.held is None:
            return []
        return [(1, self._sim.robot, 5, 9, -1, (0.35, -0.1, 0.65), (0.35, -0.1, 0.66),
                 (0.0, 0.0, 1.0), 0.0, 10.0) + (0.0,) * 16]


class FakeSim:
    def __init__(self):
        self.p = FakeP(self)
        self.robot = 2
        self.client = 0
        self.ee_link = 11
        self.gripper_joints = [9, 10]
        self.table_z = 0.625
        self.objects = [
            SimpleNamespace(object_id="blue-cube", color="blue", body_id=5, height_cm=5.0),
            SimpleNamespace(object_id="red-cube", color="red", body_id=6, height_cm=7.0),
        ]
        self.held = None
        self._grasp_constraint = None
        self.closed = False
        self.execute_results = []
        self.executed = []

    def capture(self):
        return make_observation(1).frame

    def execute(self, action):
        self.executed.append(action)
        result = self.execute_results.pop(0) if self.execute_results else ActionResult(True, "accepted")
        if result.accepted and action.kind == "gripper":
            if action.state == "closed":
                self.held = self.objects[0]
                self._grasp_constraint = 1
            elif action.state == "open":
                self.held = None
                self._grasp_constraint = None
        return result

    def close(self):
        self.closed = True


def make_choose(plans, calls, trace_mutator=None, call_delay_s: float = 0.0, bypass_turns=()):
    def fake_choose(task, observation, history, **kwargs):
        calls.append(SimpleNamespace(task=task, history=list(history), kwargs=dict(kwargs),
                                     observation=observation))
        if call_delay_s:
            time.sleep(call_delay_s)
        plan = plans[len(calls) - 1]
        raw = json.dumps({"plan": str(plan)})
        trace = {
            "model": kwargs.get("model_id"),
            "prompt_version": "bounded-rgbd-next-action-v5",
            "frame_id": observation.frame.frame_id,
            "input_mode": "rgb_multi_view_plus_sensor_summary",
            "view_count": 2,
            "structured_output": kwargs.get("structured_output"),
            "system_prompt": "fake system prompt",
            "user_text": json.dumps({"task": task, "recent_turns": list(history)}),
            "sensor_summary": {"task": task, "recent_turns": list(history),
                               "objects_from_rgbd_segmentation": [
                                   {"id": o.object_id} for o in observation.objects]},
            "recent_turns": list(history),
            "raw_response": raw,
            "response_message": {"role": "assistant", "content": raw},
            "reasoning_present": False,
            "parsed_actions": [asdict(a) for a in plan] if not isinstance(plan, BaseException) else [],
            "status_code": 200,
            "attempts": 1,
            "attempt_errors": [],
            "attempt_records": [{"attempt": 1, "latency_s": 0.01, "outcome": "ok",
                                 "status_code": 200, "error": None}],
            "retry_count": 0,
            "latency_seconds": 0.01,
            "usage": {"total_tokens": 3},
            "error": None,
        }
        if trace_mutator is not None:
            trace_mutator(trace, len(calls))
        if kwargs.get("on_request") is not None and len(calls) not in bypass_turns:
            kwargs["on_request"](trace)
        if isinstance(plan, BaseException):
            raise plan
        return tuple(plan)
    return fake_choose


@contextmanager
def fake_episode(plans, execute_results=(), trace_mutator=None, call_delay_s: float = 0.0,
                 bypass_turns=()):
    sim = FakeSim()
    sim.execute_results = list(execute_results)
    calls = []
    counter = {"n": 0}

    def fake_perceive(frame):
        counter["n"] += 1
        return make_observation(counter["n"])

    with patch.object(harness.TableSim, "from_scenario", return_value=sim), \
            patch.object(harness, "perceive", side_effect=fake_perceive), \
            patch.object(harness, "choose_actions",
                         side_effect=make_choose(plans, calls, trace_mutator, call_delay_s,
                                                 bypass_turns)), \
            patch.object(harness, "verify_placement",
                         return_value=PlacementVerification(
                             True, True, True, True, True, 0.0, "placement verified")) as verify:
        yield SimpleNamespace(sim=sim, calls=calls, verify=verify)


def load_events(directory: Path):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line]


def png_size(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", data[16:24])


def _image_ref(name, frame):
    data = encode_png(frame.rgb)
    return {
        "type": "image_url", "image_order": name, "frame_id": frame.frame_id,
        "width_px": int(frame.rgb.shape[1]), "height_px": int(frame.rgb.shape[0]),
        "png_byte_length": len(data), "png_sha256": hashlib.sha256(data).hexdigest(),
    }


class RunArtifactsTests(unittest.TestCase):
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

    def test_sanitize_redacts_substring_keys_url_params_and_env_secrets(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}):
            cleaned = sanitize({
                "Authorization": "Bearer abc-token",
                "X-Api-Key": "planted-x-api-key",
                "x-api-key": "planted-lower",
                "client_secret": "planted-client-secret",
                "private_key": "planted-private-key-value",
                "accesskey": "planted-accesskey-value",
                "signature": "planted-signature-value",
                "error_text": "provider failed: token term-secret-2 while token count is 3",
                "auth_token": "planted-auth-token",
                "session_token": "planted-session-token",
                "headers": {"x-opencode-session": "sess-1"},
                "nested": {"session_id": "sess-2", "note": f"leaked {SECRET} and Bearer other-token"},
                "link": "https://example.test/run?key=planted-url-key&page=2&api_key=planted-url-api",
                "author": "Ada Lovelace",
                "usage": {"total_tokens": 42, "prompt_tokens": 10},
                "fine": [1, "ok"],
            })
        dumped = json.dumps(cleaned)
        for planted in (SECRET, "abc-token", "other-token", "planted-x-api-key", "planted-lower",
                        "planted-client-secret", "planted-private-key-value", "planted-accesskey-value",
                        "planted-signature-value", "term-secret-2",
                        "planted-auth-token", "planted-session-token",
                        "sess-1", "sess-2", "planted-url-key", "planted-url-api"):
            self.assertNotIn(planted, dumped)
        self.assertIn("token count is 3", cleaned["error_text"])
        self.assertEqual(cleaned["author"], "Ada Lovelace")
        self.assertEqual(cleaned["usage"], {"total_tokens": 42, "prompt_tokens": 10})
        self.assertIn("page=2", cleaned["link"])
        self.assertEqual(cleaned["fine"], [1, "ok"])

    def test_sanitize_redacts_free_text_credential_forms(self):
        # Issue #32: planted forms from the triage probe table. Every value
        # is distinct from every env value, so pattern redaction (not the
        # env-exact scrub) is what passes. clear=True keeps ambient
        # *SESSION* desktop values out of the assertions.
        planted = "planted-value-12345"
        hint_planted = "hint-planted-session-99"
        forms = [
            (f"token={planted}", planted),
            (f"api_key={planted}", planted),
            (f"password={planted}", planted),
            (f"secret={planted}", planted),
            (f"session={planted}", planted),
            (f"sig={planted}", planted),
            (f"x_sig_y={planted}", planted),
            (f"x-sig-y={planted}", planted),
            (f"aws_sig_v4={planted}", planted),
            (f"signature={planted}", planted),
            (f"token: {planted}", planted),
            (f"api_key:{planted}", planted),
            (f'password: "{planted}"', planted),
            (f"api_key: '{planted}'", planted),
            (f'{{"api_key":"{planted}"}}', planted),
            (f'{{"token": "{planted}"}}', planted),
            (f'{{"outer":{{"password":"{planted}"}}}}', planted),
            (f'{{"note": "api_key={planted}"}}', planted),
            (r'{\"api_key\":\"' + planted + r'\"}', planted),
            (r'{\"token\": \"' + planted + r'\"}', planted),
            (json.dumps(json.dumps({"api_key": planted})), planted),
            (r"api_key: \'" + planted + r"\'", planted),
            (f"https://example.test/cb?sig={planted}&ok=1", planted),
            (f"https://example.test/cb?a=1&sig={planted}", planted),
            (f"Authorization: Basic {planted}", planted),
            (f"Authorization: {planted}", planted),
            (f"Authorization={planted}", planted),
            (f"Authorization=Basic {planted}", planted),
            (f"Authorization: Bearer {planted}", planted),
            (f"X-Api-Key: {planted}", planted),
            (f"x-api-key={planted}", planted),
            (f"x-opencode-session: {planted}", planted),
            (f"Cookie: session={planted}", planted),
            (f"https://user:{planted}@h.test/path", planted),
            (f"https://example.test/token/{planted}/next", planted),
            (f"https://example.test/reset/{planted}/done", planted),
            (f"https://example.test/cb#access_token={planted}", planted),
            (f"provider failed: token={planted}", planted),
            ("token=" + "a" * 100, "a" * 100),
            ("token: " + "a" * 100, "a" * 100),
            ("token=42", "42"),
            ("password=1234", "1234"),
            (f"leaked {hint_planted} end", hint_planted),
        ]
        env = {"OPENAI_API_KEY": SECRET, "MY_SESSION_ID": hint_planted}
        with patch.dict("os.environ", env, clear=True):
            for text, secret_value in forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertNotIn(secret_value, cleaned)
                    self.assertIn("[REDACTED]", cleaned)
                    dumped = json.dumps(sanitize({"raw_response": text}))
                    self.assertNotIn(secret_value, dumped)
                    self.assertIn("[REDACTED]", dumped)
            # Escaped delimiters are preserved around the redaction.
            self.assertEqual(
                sanitize(r'{\"api_key\":\"' + planted + r'\"}'),
                r'{\"api_key\":\"[REDACTED]\"}')

    def test_sanitize_preserves_narrative_and_token_counts(self):
        # Issue #32 preservation controls: narrative prose, benign keys,
        # numeric token counts, and non-credential URL/text must survive.
        planted = "planted-value-12345"
        preserved = [
            "token count is 3",
            "token: expected a move action",
            "session: 3 blocks moved",
            "token: abc",
            "password is required",
            "author=Ada Lovelace",
            "authority: local only",
            "total_tokens=42",
            "total_tokens=" + "1" * 100,
            "token_count=3",
            "max_tokens=128",
            '{"total_tokens": 42}',
            '{"token_count": 3, "max_tokens": 128}',
            "?page=2&ok=1",
            "https://user@h.test/",
            "https://host:8080/path",
            f"design={planted}",
            f"signal={planted}",
            f"assign={planted}",
            f"mysig={planted}",
            "authorization: required",
            '{"token": ""}',
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)
            self.assertEqual(
                sanitize({"design": "some-value-123", "signal_strength": 88}),
                {"design": "some-value-123", "signal_strength": 88})
            # Positive controls beside the sig-substring guards: exact and
            # interior `_sig_` components redact (issue #125).
            self.assertEqual(sanitize({"sig": planted}), {"sig": "[REDACTED]"})
            self.assertEqual(
                sanitize({"x_sig_y": planted}), {"x_sig_y": "[REDACTED]"})
            self.assertEqual(
                sanitize({"x-sig-y": planted}), {"x-sig-y": "[REDACTED]"})

    def test_sanitize_is_idempotent_on_redacted_text(self):
        # Issue #32: writer paths double-sanitize (manifest/chat/summary),
        # so redacted output must be a fixed point.
        planted = "planted-value-12345"
        forms = [
            f"token={planted}",
            f'{{"api_key":"{planted}"}}',
            f"Authorization: Basic {planted}",
            f"Authorization={planted}",
            f"Authorization=Basic {planted}",
            f"https://user:{planted}@h.test/path",
            f"https://example.test/token/{planted}/next",
            f"https://example.test/cb?sig={planted}&ok=1",
            f"Cookie: session={planted}",
            r'{\"api_key\":\"' + planted + r'\"}',
            f"x_sig_y={planted}",
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for text in forms:
                with self.subTest(text=text):
                    once = sanitize(text)
                    self.assertEqual(sanitize(once), once)
                    once_dict = sanitize({"raw_response": text})
                    self.assertEqual(sanitize(once_dict), once_dict)

    def test_sanitize_issue127_grouped_residuals(self):
        # Issue #127 (PR #119 grouped residuals): Digest multi-parameter
        # values, compound credential path segments, unquoted `&`/
        # bracketed value tails, short mixed-alnum colon values, and
        # exponent numeric token counts. Sub-items the issue marks as
        # spec-accepted bounds (solutions/32 §2/§7) are pinned as
        # preserved below: short pure-alpha unquoted-colon values
        # (`token: abc` -- indistinguishable from the `token: expected`
        # narrative carve-out), space-delimiter tails, and the inherited
        # substring-vocabulary false positives (`authorship=` etc.,
        # same semantics as the structured path).
        planted = "planted-value-12345"
        redacted_forms = [
            ("password: hunter2", "password: [REDACTED]"),
            ("password=abc&tailfake123", "password=[REDACTED]"),
            ("password=abc&ok=1", "password=[REDACTED]&ok=1"),
            ("token=[bracketfake123]", "token=[REDACTED]"),
            ('Authorization: Digest username="u", '
             'response="digestfake123", nonce="n123"',
             "Authorization: Digest [REDACTED]"),
            ("authorization: digest response=fake12345",
             "authorization: digest [REDACTED]"),
            (f"https://h.test/x-token/{planted}/next",
             "https://h.test/x-token/[REDACTED]/next"),
            (f"https://h.test/tokens/{planted}/next",
             "https://h.test/tokens/[REDACTED]/next"),
            (f"https://h.test/reset-password/{planted}/done",
             "https://h.test/reset-password/[REDACTED]/done"),
            (f"https://h.test/access-token/{planted}",
             "https://h.test/access-token/[REDACTED]"),
        ]
        preserved = [
            "token: abc",
            "secret: xyz",
            "token: abcdefgh",
            "token: expected a move action",
            "session: 3 blocks moved",
            "total_tokens=1e5",
            "total_tokens=1.5e-3",
            "?total_tokens=1e5&ok=1",
            '{"total_tokens": 1e5}',
            "https://h.test/design/pathfake123",
            "https://h.test/signal/pathfake123",
            "https://h.test/tokenizer/pathfake123",
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in redacted_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)
            # Space-delimiter tail stays cut (accepted bound): the word
            # after the space is narrative-separator text, not consumed.
            # Digit-heavy/digit-start plain values are not scheme words
            # (#212 gate pin; see test_sanitize_issue212_*).
            self.assertEqual(
                sanitize("password=abc12345678 word"),
                "password=[REDACTED] word")
            self.assertEqual(
                sanitize("password=1234abcd5678 word"),
                "password=[REDACTED] word")
            # Inherited substring false positives keep the structured
            # path's semantics in free text (accepted bound, #127 item 5).
            for key in ("authorship", "tokenizer", "secretary"):
                with self.subTest(key=key):
                    cleaned = sanitize(f"{key}={planted}")
                    self.assertNotIn(planted, cleaned)
                    self.assertIn("[REDACTED]", cleaned)

    def test_sanitize_issue181_grouped_residuals(self):
        # Issue #181 (PR #180 grouped residuals): literal-`@` email-shaped
        # userinfo, digit-heavy >32-char schemes, and scheme-word payload
        # tails on padded-authorization and ordinary secret keys. The
        # scheme word is preserved (mirroring the exact-key Authorization
        # rule) and its payload consumed; narrative colon forms without a
        # scheme word stay preserved.
        planted = "planted-value-12345"
        padded52 = "authorization" + "a" * 52 + "=Basic " + planted
        digit_scheme = "a" + "1" * 32 + f"://user:{planted}@h.test/p"
        redacted_forms = [
            (f"https://user@corp.example.com:{planted}@h.test/p",
             "https://user@corp.example.com:[REDACTED]@h.test/p"),
            (digit_scheme, "a" + "1" * 32 + "://user:[REDACTED]@h.test/p"),
            (padded52, "authorization" + "a" * 52 + "=Basic [REDACTED]"),
            ("authorizationaaaaaaa=Basic " + planted,
             "authorizationaaaaaaa=Basic [REDACTED]"),
            (f"token=Basic {planted}", "token=Basic [REDACTED]"),
            (f'token=Basic "{planted}"', "token=Basic [REDACTED]"),
            (f"token=Basic {planted}&tailfake123",
             "token=Basic [REDACTED]"),
            (f"token: Basic {planted}", "token: Basic [REDACTED]"),
            (f"authorizationaaa: Custom {planted}",
             "authorizationaaa: Custom [REDACTED]"),
            ('token=Digest username="u", response="' + planted + '"',
             "token=Digest [REDACTED]"),
            # Rescue-path (>64-char key) scheme tails, & continuations.
            ("authorization" + "a" * 60
             + '=Digest username="u", response="' + planted + '"',
             "authorization" + "a" * 60 + "=Digest [REDACTED]"),
            ("authorization" + "a" * 52 + f"=Basic {planted}&tailfake123",
             "authorization" + "a" * 52 + "=Basic [REDACTED]"),
            ("token" + "a" * 60 + "=abc&tailfake123",
             "token" + "a" * 60 + "=[REDACTED]"),
        ]
        preserved = [
            "https://user@h.test/",
            "https://user@h.test:8080/path",
            "token: expected a move action",
            "session: 3 blocks moved",
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in redacted_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)

    def test_sanitize_issue203_custom_scheme_words(self):
        # Issue #203: unknown/custom scheme words (MAC/OAuth/ApiKey/
        # Custom) after NON-authorization secret keys redacted only
        # the scheme word and stranded the payload. They are now
        # consumed like known schemes: unconditionally on the strong
        # `=` anchor and after authorization-prefixed keys (any
        # separator), and on unquoted colons when the payload is
        # credential-shaped. The scheme word is preserved and outputs
        # stay idempotent. Accepted narrative cost, pinned: on `=`,
        # `token=Hello world` redacts `world` (the `=` anchor already
        # redacted `Hello` before #203); colon narrative survives.
        planted = "planted-value-12345"
        redacted_forms = [
            (f"api_key=ApiKey {planted}", "api_key=ApiKey [REDACTED]"),
            (f"api_key=MAC {planted}", "api_key=MAC [REDACTED]"),
            (f"api_key=OAuth {planted}", "api_key=OAuth [REDACTED]"),
            (f"token=Custom {planted}", "token=Custom [REDACTED]"),
            (f"password=Custom {planted}&tailfake123",
             "password=Custom [REDACTED]"),
            (f"api_key: Custom {planted}", "api_key: Custom [REDACTED]"),
            (f'token: Custom "{planted}"', "token: Custom [REDACTED]"),
            ("token=Hello world", "token=Hello [REDACTED]"),
            # >64-char rescue mirrors the primary scanner.
            ("token" + "a" * 60 + f"=Custom {planted}",
             "token" + "a" * 60 + "=Custom [REDACTED]"),
            ("api_key" + "a" * 60 + f": Custom {planted}",
             "api_key" + "a" * 60 + ": Custom [REDACTED]"),
        ]
        preserved = [
            "token: expected a move action",
            "token: Hello world",
            "token: Custom scheme explained",
            "session: 3 blocks moved",
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in redacted_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)

    def test_sanitize_issue212_bare_basic_and_digest_escapes(self):
        # Issue #212 items 1+3. (1) Bare `Basic <fake>` fragments
        # (no Authorization key) now redact under a stricter shape
        # gate than _is_credential_shaped: the pure-length tier is
        # absent, so narrative words after "Basic" survive and a
        # pure-alpha token of any length is the pinned accepted
        # remainder (indistinguishable from narrative). (3) Digest
        # quoted parameters and quoted scheme payloads are
        # escape-aware (including backslash-newline), so an escaped
        # quote no longer strands the rest of the secret. The plain
        # assignment quoted-value escaped-quote bound documented on
        # _CREDENTIAL_ASSIGNMENT_RE is unchanged and pinned here.
        planted = "planted-value-12345"
        redacted_forms = [
            (f"Basic {planted}", "Basic [REDACTED]"),
            (f"Basic {planted} and more", "Basic [REDACTED] and more"),
            (f'Basic "{planted}"', "Basic [REDACTED]"),
            (f"Basic [{planted}]", "Basic [REDACTED]"),
            ("Basic hunter2", "Basic [REDACTED]"),
            (f"Authorization: Digest response='ab\\'{planted}'",
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest response="ab\\"{planted}"',
             "token=Digest [REDACTED]"),
            (f'Authorization: Digest response="ab\\"{planted}"',
             "Authorization: Digest [REDACTED]"),
            ("authorization" + "a" * 60 + f'=Digest response="ab\\"{planted}"',
             "authorization" + "a" * 60 + "=Digest [REDACTED]"),
            (f'token=Basic "ab\\"{planted}"', "token=Basic [REDACTED]"),
            (f'token=Basic "ab\\\n{planted}"', "token=Basic [REDACTED]"),
            # Issue #231: exact-key Basic quoted payloads with an
            # escaped quote stranded whole (the AUTHORIZATION_RE
            # value class could not represent a quoted payload and
            # the bare-Basic quoted alternatives stopped at the
            # escaped quote). Both paths are escape-aware now.
            (f'Authorization: Basic "ab\\"{planted}"',
             "Authorization: Basic [REDACTED]"),
            (f"Authorization: Basic 'ab\\'{planted}'",
             "Authorization: Basic [REDACTED]"),
            (f'Basic "ab\\"{planted}"', "Basic [REDACTED]"),
            (f'Authorization=Basic "ab\\"{planted}"',
             "Authorization=Basic [REDACTED]"),
            (f'Authorization: Bearer "ab\\"{planted}"',
             "Authorization: Bearer [REDACTED]"),
        ]
        preserved = [
            "Basic authentication is used here",
            "Basic settings page",
            "Basic steps: do x",
            # Pinned accepted remainder: pure-alpha payloads.
            "Basic abcdefghijkl",
            "Basic dXNlcjpwYXNz",
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in redacted_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)
            # Accepted bound (documented on _CREDENTIAL_ASSIGNMENT_RE):
            # a plain assignment quoted value still ends at an escaped
            # quote -- only Digest parameters/scheme payloads above
            # became escape-aware.
            self.assertEqual(
                sanitize(f'token="ab\\"{planted}"'),
                f'token="[REDACTED]\\"{planted}"')
            # Leak-safe scheme-word bound (#212, carried from the
            # abandoned #209 refinement): digit-heavy/long credential
            # values are NOT scheme words, so the value itself redacts
            # and the following word survives. These forms pass under
            # both the alphabetic gate here and PR #213's shape gate
            # (short/no-long-digit-run), so the pin survives the
            # rebase onto #213 unchanged.
            plain_value_forms = [
                (f"token={planted} word", "token=[REDACTED] word"),
                ("password=abc12345678 word", "password=[REDACTED] word"),
                ("token=Plant58Task111aa api_key=Plant58Key222bb",
                 "token=[REDACTED] api_key=[REDACTED]"),
                ("token" + "a" * 60 + f"={planted} tailword",
                 "token" + "a" * 60 + "=[REDACTED] tailword"),
            ]
            for text, expected in plain_value_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
    def test_sanitize_issue204_grouped_residuals(self):
        # Issue #204 (PR #202 grouped residuals), dispositioned per
        # sub-item. FIXED here: (1) literal `@` inside the password --
        # the password scan now settles on the last `@` in the host
        # segment (it cannot cross `/`, so path/query `@`s and ports
        # stay safe); (3) Digest semicolon separators and
        # single-quoted/bracketed parameter values, in both the
        # exact-key and assignment-tail scanners; (5) `&` scheme-tail
        # continuations after colon separators (primary and >64-char
        # rescue alike; `&ok=1` boundaries stay intact); (6) escaped
        # quotes inside a quoted scheme payload. PINNED accepted
        # bounds: (2) digit-starting schemes are not valid RFC 3986
        # schemes (ALPHA first) at any length, and (4) scheme-tail
        # comma/semicolon tails are list/cookie separators, cut
        # exactly like the plain-value delimiter bound (#127).
        planted = "planted-value-12345"
        digit_start_scheme = "1a" + "1" * 40 + f"://user:{planted}@h.test/p"
        redacted_forms = [
            (f"https://user:pa@{planted}@h.test/p",
             "https://user:[REDACTED]@h.test/p"),
            ("a" + "1" * 32 + f"://user:pa@{planted}@h.test/p",
             "a" + "1" * 32 + "://user:[REDACTED]@h.test/p"),
            ('Authorization: Digest username="u"; response="fake12345"',
             "Authorization: Digest [REDACTED]"),
            ("Authorization: Digest username='u', response='fake12345'",
             "Authorization: Digest [REDACTED]"),
            ("Authorization: Digest response=[fake12345]",
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest username="u"; response="{planted}"',
             "token=Digest [REDACTED]"),
            (f"token=Digest username='u'; response=[{planted}]",
             "token=Digest [REDACTED]"),
            ("authorization" + "a" * 60 + f": Basic {planted}&tailfake123",
             "authorization" + "a" * 60 + ": Basic [REDACTED]"),
            (f"token: Basic {planted}&tailfake123",
             "token: Basic [REDACTED]"),
            (f'token=Basic "ab\\"{planted}"', "token=Basic [REDACTED]"),
            (f"token=Basic {planted}&ok=1", "token=Basic [REDACTED]&ok=1"),
            (f"token=Basic {planted}, other",
             "token=Basic [REDACTED], other"),
            ("https://user:pass@h.test/p@x",
             "https://user:[REDACTED]@h.test/p@x"),
        ]
        preserved = [
            "https://user@h.test/",
            "https://user@h.test:8080/path",
        ]
        # Accepted bounds (#204 items 2 and 4), pinned exactly.
        accepted_bounds = [
            (digit_start_scheme, digit_start_scheme),
            (f"token=Basic {planted},tail", "token=Basic [REDACTED],tail"),
            (f"token=Basic {planted};tail", "token=Basic [REDACTED];tail"),
            (f"Authorization: Basic {planted},tail",
             "Authorization: Basic [REDACTED],tail"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in redacted_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)
            for text, expected in accepted_bounds:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)
            # The greedy last-`@` password scan must stay linear on
            # long no-`@` runs and repeated password-`@` URLs.
            timing_cases = [
                "https://user:" + "p" * 100000,
                ("https://user:pa@" + planted + "@h.test/p ") * 2000,
            ]
            for text in timing_cases:
                with self.subTest(length=len(text)):
                    start = time.perf_counter()
                    cleaned = sanitize(text)
                    self.assertLess(time.perf_counter() - start, 1.0)
                    self.assertNotIn(planted, cleaned)

    def test_sanitize_issue209_210_211_review_regressions(self):
        # PR #206 review follow-ups. #209: alphanumeric/hyphen/underscore
        # custom scheme words (OAuth2/MAC-HMAC/...) stranded payloads
        # after secret keys -- the `.isalpha()` gate now admits
        # scheme-shaped words (short, non-alpha at index >= 3, no long
        # digit run; digit-leading/long values keep the plain-value
        # path), and an already-redacted colon payload is a fixed point
        # (a shaped scheme word like `OAuth2` must not re-redact on
        # pass 2).
        # #210: `&segment`/`&param=value` continuations after quoted
        # Digest parameters stranded on the primary and exact-key
        # scanners (non-idempotent on the assignment form); all three
        # scanners now consume them, keeping `&ok=1` boundaries.
        # #211: colon-bearing passwords regressed to verbatim when `:`
        # left the password class; admitted again (stops at `/`/`?`/`#`,
        # ports and path/query `@`s stay preserved).
        planted = "planted-value-12345"
        long_token_key = "token" + "a" * 60
        long_auth_key = "authorization" + "a" * 60
        redacted_forms = [
            (f"api_key=OAuth2 {planted}", "api_key=OAuth2 [REDACTED]"),
            (f"api_key=MAC-HMAC {planted}", "api_key=MAC-HMAC [REDACTED]"),
            (f"api_key=Custom2x {planted}", "api_key=Custom2x [REDACTED]"),
            (f"token=MAC_OAuth {planted}", "token=MAC_OAuth [REDACTED]"),
            (f"api_key: MAC-HMAC {planted}", "api_key: MAC-HMAC [REDACTED]"),
            (f"{long_token_key}=OAuth2 {planted}",
             f"{long_token_key}=OAuth2 [REDACTED]"),
            (f"{long_token_key}: MAC-HMAC {planted}",
             f"{long_token_key}: MAC-HMAC [REDACTED]"),
            (f"{long_auth_key}=OAuth2 {planted}",
             f"{long_auth_key}=OAuth2 [REDACTED]"),
            ("api_key: OAuth2 [REDACTED]", "api_key: OAuth2 [REDACTED]"),
            (f'token=Digest username="u"&{planted}',
             "token=Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&{planted}',
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest username="u"&nonce={planted}',
             "token=Digest [REDACTED]"),
            (f'token=Digest username="u"&nonce="{planted}"',
             "token=Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&nonce={planted}',
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest username="u"&"{planted}"',
             "token=Digest [REDACTED]"),
            (f"{long_token_key}=Digest username=\"u\"&{planted}",
             f"{long_token_key}=Digest [REDACTED]"),
            (f'token=Digest username="u"&{planted}&ok=1',
             "token=Digest [REDACTED]&ok=1"),
            (f"https://user:pa:ss@{planted}@h.test/p",
             "https://user:[REDACTED]@h.test/p"),
        ]
        preserved = [
            "token: expected a move action",
            "token: Custom scheme explained",
            "https://user@h.test/",
            "https://user@h.test:8080/path",
            "https://user:pass@h.test/p@x?next=a@b",
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in redacted_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    if "user:pass" in text:
                        self.assertNotIn("pass", sanitize(text))
                        continue
                    self.assertEqual(sanitize(text), text)
            # Colon-heavy password scans stay linear.
            for text in (
                "https://user:" + "p:" * 50000,
                ("https://user:p:a@" + planted + "@h.test/p ") * 1000,
            ):
                with self.subTest(length=len(text)):
                    start = time.perf_counter()
                    cleaned = sanitize(text)
                    self.assertLess(time.perf_counter() - start, 1.0)
                    self.assertNotIn(planted, cleaned)

    def test_sanitize_issue214_scheme_word_digit_runs(self):
        # Issue #214: _scheme_word_shape_ok rejected a long digit run
        # only when the first non-alpha char was a digit with an
        # all-digit remainder, so `MAC-123456` / `abc_123456` /
        # `abc1234x` qualified as scheme words and consumed the
        # following innocent word on the `=` anchor. Any digit run
        # of 4+ now disqualifies (genuine short-run schemes and the
        # known-scheme exemption are unchanged), in both scanners.
        planted = "planted-value-12345"
        plain_forms = [
            "password=MAC-123456 word",
            "password=abc_123456 word",
            "api_key=abc1234x word",
            "password=abc12345678 word",
            "token" + "a" * 60 + "=MAC-123456 word",
        ]
        scheme_forms = [
            (f"api_key=OAuth2 {planted}", "api_key=OAuth2 [REDACTED]"),
            (f"api_key=MAC-HMAC {planted}", "api_key=MAC-HMAC [REDACTED]"),
            (f"api_key=Custom2x {planted}", "api_key=Custom2x [REDACTED]"),
            (f"api_key=MAC_OAuth {planted}", "api_key=MAC_OAuth [REDACTED]"),
            (f"api_key=XCustom123 {planted}", "api_key=XCustom123 [REDACTED]"),
            (f"api_key=oauth2 {planted}", "api_key=oauth2 [REDACTED]"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text in plain_forms:
                with self.subTest(text=text):
                    expected = text.split("=")[0] + "=[REDACTED] word" \
                        if "=" in text else text
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text, expected in scheme_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)

    def test_sanitize_issue215_digest_amp_gating(self):
        # Issue #215: the #210 `&param=value` extension over-consumed.
        # The exact-key (Authorization:) folded continuation was
        # ungated, dropping `&ok=1`/`&state=ok`; the assignment gate
        # was a substring search, so `&author=` (contains "auth") was
        # consumed whole. All scanners now gate on the same
        # whole-component predicate (_digest_param_is_secret):
        # non-secret `&param=value` boundaries survive verbatim on
        # every scanner, genuine secret continuations still consume.
        planted = "planted-value-12345"
        long_key = "token" + "a" * 60
        preserved_forms = [
            ('Authorization: Digest username="u"&ok=1',
             "Authorization: Digest [REDACTED]&ok=1"),
            ('Authorization: Digest username="u"&state=ok',
             "Authorization: Digest [REDACTED]&state=ok"),
            (f'Authorization: Digest username="u"&author={planted}',
             f"Authorization: Digest [REDACTED]&author={planted}"),
            ('token=Digest username="u"&ok=1',
             "token=Digest [REDACTED]&ok=1"),
            ('token=Digest username="u"&state=ok',
             "token=Digest [REDACTED]&state=ok"),
            (f'token=Digest username="u"&author={planted}',
             f"token=Digest [REDACTED]&author={planted}"),
            (f'{long_key}=Digest username="u"&author={planted}',
             f"{long_key}=Digest [REDACTED]&author={planted}"),
            # Boundary preserved from Digest consumption; the value
            # then redacts as its own `token`-substring assignment
            # (#127 semantics, same as base).
            (f'token=Digest username="u"&tokenizer={planted}',
             "token=Digest [REDACTED]&tokenizer=[REDACTED]"),
        ]
        consumed_forms = [
            (f'Authorization: Digest username="u"&nonce={planted}',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&nonce="{planted}"',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&{planted}',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&"{planted}"',
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest username="u"&nonce={planted}',
             "token=Digest [REDACTED]"),
            (f'token=Digest username="u"&cnonce={planted}',
             "token=Digest [REDACTED]"),
            (f'token=Digest username="u"&auth_token={planted}',
             "token=Digest [REDACTED]"),
            (f'token=Digest username="u"&authToken={planted}',
             "token=Digest [REDACTED]"),
            (f'{long_key}=Digest username="u"&nonce={planted}',
             f"{long_key}=Digest [REDACTED]"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in preserved_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text, expected in consumed_forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)

    def test_sanitize_issue228_digest_continuation_quotes(self):
        # Issue #228 (BLOCKING, PR #217 review): Digest `&`-continuation
        # handling was not quote-aware. Exact-key: an `&<nonsecret>=`
        # inside a quoted parameter value was taken as the #215 cut
        # point, stranding the rest of the secret verbatim
        # (`response="x&ok=<fake>"` leaked; regression vs base).
        # Assignment scanners: `&param=` values and bare quoted
        # continuations matched escape-blind helpers, leaking
        # `&nonce="ab\"<fake>"` tails. Both continuation scanners now
        # skip escape-aware quoted spans (and bracketed spans) whole;
        # an `&` inside quotes is payload, never a boundary, while
        # genuine outside-quote boundaries still survive (#215).
        planted = "planted-value-12345"
        long_key = "token" + "a" * 60
        consumed = [
            (f'Authorization: Digest response="x&ok={planted}"',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest response="x&state={planted}"',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest response="x&author={planted}"',
             "Authorization: Digest [REDACTED]"),
            (f"Authorization: Digest response='x&ok={planted}'",
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest response="ab\\"&ok={planted}"',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest response=[x&ok={planted}]',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest response="ab\\"x"&nonce={planted}',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&nonce="ab\\"{planted}"',
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest username="u"&nonce="ab\\"{planted}"',
             "token=Digest [REDACTED]"),
            # Issue #234: backslash-before-quote (double-encoded)
            # continuations -- the matchers dropped the optional-
            # backslash delimiters in the #228 fix (assignment
            # regression vs 24bec1c) and exact/scheme-tail/Basic
            # paths never had them. All consume whole now, beside
            # the escaped-inside forms above.
            (f'token=Digest username="u"&\\"{planted}\\"',
             "token=Digest [REDACTED]"),
            (f'token=Digest username="u"&nonce=\\"{planted}\\"',
             "token=Digest [REDACTED]"),
            (f'{long_key}=Digest username="u"&nonce=\\"{planted}\\"',
             f"{long_key}=Digest [REDACTED]"),
            (f"token=Digest username=\"u\"&nonce=\\'{planted}\\'",
             "token=Digest [REDACTED]"),
            (f"token=Digest username=\"u\"&\\'{planted}\\'",
             "token=Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&nonce=\\"{planted}\\"',
             "Authorization: Digest [REDACTED]"),
            (f'Authorization: Digest username="u"&\\"{planted}\\"',
             "Authorization: Digest [REDACTED]"),
            (f'token=Digest response=\\"{planted}\\"',
             "token=Digest [REDACTED]"),
            (f'Authorization: Digest response=\\"{planted}\\"',
             "Authorization: Digest [REDACTED]"),
            (f'token=Basic \\"{planted}\\"', "token=Basic [REDACTED]"),
            (f'Authorization: Basic \\"{planted}\\"',
             "Authorization: Basic [REDACTED]"),
            (f'Authorization=Basic \\"{planted}\\"',
             "Authorization=Basic [REDACTED]"),
            (f'Basic \\"{planted}\\"', "Basic [REDACTED]"),
            (f'{long_key}=Digest username="u"&nonce="ab\\"{planted}"',
             f"{long_key}=Digest [REDACTED]"),
            (f'token=Digest username="u"&"ab\\"{planted}"',
             "token=Digest [REDACTED]"),
            (f"token=Digest username=\"u\"&nonce='ab\\'{planted}'",
             "token=Digest [REDACTED]"),
        ]
        preserved = [
            ('Authorization: Digest response="x&nonce=abc123"&ok=1',
             "Authorization: Digest [REDACTED]&ok=1"),
            (f'token=Digest username="u"&nonce="ab\\"{planted}"&ok=1',
             "token=Digest [REDACTED]&ok=1"),
            (f'token=Digest username="u"&nonce=\\"{planted}\\"&ok=1',
             "token=Digest [REDACTED]&ok=1"),
            (f'Authorization: Digest username="u"&nonce=\\"{planted}\\"&ok=1',
             "Authorization: Digest [REDACTED]&ok=1"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in consumed:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertNotIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text, expected in preserved:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)

    def test_sanitize_issue216_pinned_bounds(self):
        # Issue #216 (PINNED accepted bounds, Refs-not-Fixes): the
        # #209 shape bounds and the single-`@` userinfo shape are
        # documented trade-offs, pinned here so any future widening
        # is a conscious change. (1) Scheme words >12 chars or with
        # first non-alpha before index 3 still strand their payload
        # on the `=` anchor (the plain value redacts; the payload
        # survives) -- the bounds protecting pinned plain values
        # (`password=abc12345678 word`, #214/#212). Pure-alpha words
        # of any length still consume. (2) A single-`@` merged-host
        # colon password redacts the password segment; the merged
        # `<fake>h.test` remains because syntactically it is the
        # host, indistinguishable from a real host.
        planted = "planted-value-12345"
        stranded = [
            (f"api_key=CustomScheme1 {planted}",
             f"api_key=[REDACTED] {planted}"),
            (f"api_key=Ab1 {planted}", f"api_key=[REDACTED] {planted}"),
            (f"api_key=OAuth2toolong1 {planted}",
             f"api_key=[REDACTED] {planted}"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, expected in stranded:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertEqual(cleaned, expected)
                    self.assertIn(planted, cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            self.assertEqual(
                sanitize(f"api_key=CustomScheme {planted}"),
                "api_key=CustomScheme [REDACTED]")
            merged = sanitize(f"https://user:pa:ss@{planted}h.test/p")
            self.assertEqual(
                merged, f"https://user:[REDACTED]@{planted}h.test/p")
            self.assertEqual(sanitize(merged), merged)

    def test_sanitize_issue181_probes_are_linear(self):
        # Issue #181 timing: literal-`@` usernames, digit-heavy schemes,
        # and scheme-word tails must not reintroduce quadratic scans
        # (the #124/#133 bounds). Each case is far past the old limits
        # yet must finish well under a second; sizes are large enough
        # that a quadratic regression would blow the bound by orders of
        # magnitude.
        planted = "planted-value-12345"
        digit_scheme = "a" + "1" * 40 + f"://user:{planted}@h.test/p "
        cases = [
            "https://" + "u@" * 100000,  # literal-@ run, no colon: preserved
            "a" + "1" * 200000,  # digit-heavy run without `://`: preserved
            digit_scheme * 2000,  # >32-char schemes with userinfo
            f"token=Basic {planted} " * 5000,  # scheme-word tails
            "https://" + "u" * 200000,  # no-colon username run: preserved
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            cleaned_cases = []
            for index, text in enumerate(cases):
                with self.subTest(case=index, length=len(text)):
                    start = time.perf_counter()
                    cleaned = sanitize(text)
                    elapsed = time.perf_counter() - start
                    self.assertLess(elapsed, 1.0)
                    self.assertNotIn(planted, cleaned)
                    cleaned_cases.append(cleaned)
            self.assertEqual(cleaned_cases[0], cases[0])
            self.assertEqual(cleaned_cases[1], cases[1])
            self.assertEqual(cleaned_cases[4], cases[4])

    def test_sanitize_long_unspaced_token_is_linear(self):
        # Issue #124 regression: a 32KB unspaced token took ~12s with the
        # unbounded key quantifier. Bounded keys keep the scan linear;
        # the bound is generous so the test stays fast on fixed code.
        planted = "planted-value-12345"
        long_token = "a" * 32768
        quoted = '{"data": "' + long_token + '"}'
        near_miss = "alpha=1 " * 5000
        big_json = ('{"data": "' + long_token
                    + '", "api_key": "' + planted + '"}')
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            start = time.perf_counter()
            self.assertEqual(sanitize(long_token), long_token)
            self.assertEqual(sanitize(quoted), quoted)
            self.assertEqual(sanitize(near_miss), near_miss)
            self.assertEqual(
                sanitize(f"{long_token} token={planted}"),
                f"{long_token} token=[REDACTED]")
            self.assertEqual(
                sanitize(big_json),
                '{"data": "' + long_token + '", "api_key": "[REDACTED]"}')
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 1.0)
            # Repeated preserved assignments must not rescan quadratically.
            self.assertEqual(sanitize("https://a.b/" * 2000), "https://a.b/" * 2000)
            self.assertEqual(sanitize("author=1" * 5000), "author=1" * 5000)

    def test_sanitize_redacts_overlong_url_userinfo_and_keys(self):
        # Issue #133 (PR #119 round 2): the #124 perf bounds must not fail
        # open. Over-64-char URL usernames (including email-shaped) and
        # token-prefixed >64-char credential keys redact whole values,
        # while narrative/empty/numeric long forms stay preserved.
        planted = "planted-value-12345"
        long_token_key = "token" + "a" * 60  # 65 chars, secret substring first
        long_password_key = "password" + "b" * 70
        user65 = "u" * 65
        email_user = "u" * 64 + "%40corp.example.com"
        forms = [
            (f"https://{user65}:{planted}@h.test/p", planted),
            (f"https://{email_user}:{planted}@h.test/p", planted),
            (f"{long_token_key}={planted}", planted),
            (f"{long_token_key}: {planted}", planted),
            (f"{long_token_key}=" + "v" * 100, "v" * 100),
            (f'"{long_password_key}": "{planted}"', planted),
            (f"'{long_password_key}': '{planted}'", planted),
            (r'{\"password' + "b" * 70 + r'\":\"' + planted + r'\"}', planted),
            (f"{long_token_key} = {planted}", planted),
            (f"{long_token_key} : {planted}", planted),
            ("9" + f"{long_token_key}={planted}", planted),
            ("a" * 100 + f"token={planted}", planted),  # suffix form pinned
        ]
        preserved = [
            long_token_key + " is required",  # long secret key, no separator
            long_token_key + "=",  # long secret key, empty unquoted value
            "https://" + "u" * 100 + "@h.test/",  # long username, no password
            "https://" + "u" * 100 + ":8080/path",  # long host:port, no @
            long_token_key + ": expected a move action",  # colon narrative
            long_token_key + ": abc",
            "x" * 70 + "_tokens=" + "1" * 100,  # long token-count numeric
            "a" * 70 + "=1",  # long benign key
            f'"{long_token_key}": ""',  # empty quoted value
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            for text, secret_value in forms:
                with self.subTest(text=text):
                    cleaned = sanitize(text)
                    self.assertNotIn(secret_value, cleaned)
                    self.assertIn("[REDACTED]", cleaned)
                    self.assertEqual(sanitize(cleaned), cleaned)
            for text in preserved:
                with self.subTest(text=text):
                    self.assertEqual(sanitize(text), text)

    def test_sanitize_overlong_probes_are_linear(self):
        # Issue #133 timing: dropping the username bound and rescuing long
        # keys must not reintroduce quadratic scans. Each case is far past
        # the old 64-char bounds yet must finish well under a second.
        planted = "planted-value-12345"
        long_token_key = "token" + "a" * 60
        cases = [
            "https://" + "u" * 100000,  # no-colon username run, preserved
            "https://user:" + "p" * 100000,  # no-@ password run, preserved
            (f"{long_token_key}={planted} ") * 1000,
            "a" * 100000 + f" token={planted}",
            ("https://" + "u" * 64 + "%40corp.example.com:"
             + planted + "@h.test/p ") * 500,
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": SECRET}, clear=True):
            cleaned_cases = []
            for index, text in enumerate(cases):
                with self.subTest(case=index, length=len(text)):
                    start = time.perf_counter()
                    cleaned = sanitize(text)
                    elapsed = time.perf_counter() - start
                    self.assertLess(elapsed, 1.0)
                    self.assertNotIn(planted, cleaned)
                    cleaned_cases.append(cleaned)
            self.assertEqual(cleaned_cases[0], cases[0])
            self.assertEqual(cleaned_cases[1], cases[1])
            self.assertEqual(
                cleaned_cases[2],
                (f"{long_token_key}=[REDACTED] ") * 1000)

    def test_sanitize_derives_key_env_name_from_settings(self):
        # Issue #117: env-name-derived scrubbing follows
        # settings.API_KEY_ENV at use time, even when the renamed value's
        # env name contains no credential hint substring.
        planted = "hintless-provider-value-777"
        with patch.object(settings, "API_KEY_ENV", "MY_PROVIDER_KEY"), \
                patch.dict(os.environ, {"MY_PROVIDER_KEY": planted}, clear=True):
            self.assertEqual(
                sanitize(f"leaked {planted} end"), "leaked [REDACTED] end")
            dumped = json.dumps(
                sanitize({"raw_response": f"leaked {planted} end"}))
            self.assertNotIn(planted, dumped)
            self.assertIn("[REDACTED]", dumped)

    def test_sanitize_preserves_usage_detail_breakdowns(self):
        # Issue #33 (T1): triage probe dict — breakdowns now preserved
        # verbatim instead of wholesale "[REDACTED]".
        usage_in = {
            "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 80, "audio_tokens": 0},
            "completion_tokens_details": {
                "reasoning_tokens": 20, "accepted_prediction_tokens": 5},
            "opencode": {
                "allowance": 0.25,
                "tokens": {"input": 100, "output": 50, "reasoning": 20,
                           "cache": {"read": 80}}},
        }
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            self.assertEqual(sanitize({"usage": usage_in}), {"usage": usage_in})

    def test_sanitize_usage_detail_leaf_rules(self):
        # Issue #33 (T2): inside a detail subtree only numeric/None leaves
        # survive; strings and bools redact whole (bool is an int subclass
        # but never a count).
        redacted = "[REDACTED]"
        usage_in = {"opencode": {"tokens": {
            "cache": {"read": 80, "write": 5},
            "score": 80.5, "zero": 0, "missing": None,
            "empty_dict": {}, "empty_list": [],
            "audio_tokens": "80", "note": "hello", "flag": True,
            "samples": [1, "x", None, True, 2.5],
            "np_scalar": np.int64(7), "np_array": np.array([1, 2]),
            "blob": b"bytes-secret", "obj": object()}}}
        usage_out = {"opencode": {"tokens": {
            "cache": {"read": 80, "write": 5},
            "score": 80.5, "zero": 0, "missing": None,
            "empty_dict": {}, "empty_list": [],
            "audio_tokens": redacted, "note": redacted, "flag": redacted,
            "samples": [1, redacted, None, redacted, 2.5],
            "np_scalar": 7, "np_array": [1, 2],
            "blob": redacted, "obj": redacted}}}
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            self.assertEqual(sanitize(usage_in), usage_out)

    def test_sanitize_redacts_secret_keys_inside_usage_details(self):
        # Issue #33 (T3): secret-shaped keys inside a detail dict redact
        # whole (even numeric/dict values); siblings survive.
        redacted = "[REDACTED]"
        planted_values = [
            "planted-api-key-value", "planted-x-api-value",
            "planted-headers-session-value", "planted-key-value",
            "planted-session-value", "planted-auth-token-value",
        ]
        details_in = {
            "api_key": planted_values[0],
            "x-api-key": planted_values[1],
            "headers": {"x-opencode-session": planted_values[2]},
            "key": planted_values[3],
            "session_id": planted_values[4],
            "auth_token": planted_values[5],
            "cached_tokens": 80,
        }
        details_out = {
            "api_key": redacted, "x-api-key": redacted, "headers": redacted,
            "key": redacted, "session_id": redacted, "auth_token": redacted,
            "cached_tokens": 80,
        }
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            cleaned = sanitize({"prompt_tokens_details": details_in})
            self.assertEqual(cleaned, {"prompt_tokens_details": details_out})
            dumped = json.dumps(cleaned)
            for planted in planted_values:
                self.assertNotIn(planted, dumped)
            self.assertEqual(
                sanitize({"prompt_tokens_details": {"api_key": 999, "cached_tokens": 80}}),
                {"prompt_tokens_details": {"api_key": redacted, "cached_tokens": 80}})

    def test_sanitize_wholesale_redacts_unknown_token_dicts(self):
        # Issue #33 (T4): unknown token-shaped dicts stay wholesale-
        # redacted (fail-safe); only *_tokens_details/tokens mappings
        # recurse counts-only.
        redacted = "[REDACTED]"
        cases = [
            ({"auth_tokens": {"a": 1}}, {"auth_tokens": redacted}),
            ({"session_tokens": {"a": 1}}, {"session_tokens": redacted}),
            ({"access_token": {"a": 1}}, {"access_token": redacted}),
            ({"reasoning_tokens": {"a": 1}}, {"reasoning_tokens": redacted}),
            ({"token_count": {"a": 1}}, {"token_count": redacted}),
            ({"max_tokens": {"a": 1}}, {"max_tokens": redacted}),
            ({"tokens": [1, 2]}, {"tokens": redacted}),
            ({"tokens": "42"}, {"tokens": redacted}),
            ({"prompt_tokens": "42"}, {"prompt_tokens": redacted}),
            ({"total_tokens": True}, {"total_tokens": redacted}),
            ({"total_tokens": 42, "tokens": 123}, {"total_tokens": 42, "tokens": 123}),
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for given, expected in cases:
                with self.subTest(given=given):
                    self.assertEqual(sanitize(given), expected)

    def test_sanitize_usage_detail_root_edges(self):
        # Issue #33 (T5): non-mapping detail values are not roots; None
        # detail fields stay None (extends the #89 clause); bare and
        # normalized detail names recurse; detail-in-detail recurses.
        redacted = "[REDACTED]"
        cases = [
            ({"prompt_tokens_details": 5}, {"prompt_tokens_details": redacted}),
            ({"prompt_tokens_details": "x"}, {"prompt_tokens_details": redacted}),
            ({"prompt_tokens_details": [1]}, {"prompt_tokens_details": redacted}),
            ({"prompt_tokens_details": None}, {"prompt_tokens_details": None}),
            ({"prompt_tokens_details": {}, "tokens": {}},
             {"prompt_tokens_details": {}, "tokens": {}}),
            ({"tokens_details": {"cached_tokens": 1}},
             {"tokens_details": {"cached_tokens": 1}}),
            ({"Prompt-Tokens-Details": {"cached_tokens": 1}},
             {"Prompt-Tokens-Details": {"cached_tokens": 1}}),
            ({"prompt_tokens_details": {"completion_tokens_details": {"reasoning_tokens": 3}}},
             {"prompt_tokens_details": {"completion_tokens_details": {"reasoning_tokens": 3}}}),
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for given, expected in cases:
                with self.subTest(given=given):
                    cleaned = sanitize(given)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)

    def test_sanitize_usage_details_are_idempotent(self):
        # Issue #33 (T7): detail-mode outputs are fixed points under the
        # double-sanitize writer paths.
        usage_in = {
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 80, "note": "hello"},
            "opencode": {"allowance": 0.25,
                         "tokens": {"input": 100, "cache": {"read": "80"}}},
        }
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            once = sanitize({"usage": usage_in})
            self.assertEqual(sanitize(once), once)

    def test_sanitize_non_finite_floats_become_strict_json_markers(self):
        # Issue #153: non-finite floats preserved as floats made the
        # recorder emit non-strict JSON (NaN/Infinity tokens). Both the
        # usage-detail recursion and the pre-existing generic numeric
        # keep now map them to the intent._strict_json_safe markers.
        cases = [
            (
                {"prompt_tokens_details": {
                    "x": float("nan"), "y": float("inf"), "z": float("-inf"),
                    "ok": 1.5, "missing": None,
                    "samples": [float("nan"), float("-inf"), 3],
                    "nested": {"deep": float("inf")},
                    "np_scalar": np.float64(float("inf")),
                    "np_array": np.array([float("-inf"), 1.0]),
                }},
                {"prompt_tokens_details": {
                    "x": "NaN", "y": "Infinity", "z": "-Infinity",
                    "ok": 1.5, "missing": None,
                    "samples": ["NaN", "-Infinity", 3],
                    "nested": {"deep": "Infinity"},
                    "np_scalar": "Infinity",
                    "np_array": ["-Infinity", 1.0],
                }},
            ),
            # Top-level token-count keep (#89 None preservation intact).
            (
                {"prompt_tokens": float("nan"), "total_tokens": float("inf"),
                 "completion_tokens": None, "max_tokens": float("-inf"),
                 "finite": 2.5},
                {"prompt_tokens": "NaN", "total_tokens": "Infinity",
                 "completion_tokens": None, "max_tokens": "-Infinity",
                 "finite": 2.5},
            ),
            # Generic nested/list keeps get the same guard.
            (
                {"usage": {"score": float("-inf"), "flag": True,
                           "nested": [float("nan"), 2]}},
                {"usage": {"score": "-Infinity", "flag": True,
                           "nested": ["NaN", 2]}},
            ),
            (float("nan"), "NaN"),
            (float("-inf"), "-Infinity"),
        ]
        def reject_constant(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for given, expected in cases:
                with self.subTest(given=repr(given)):
                    cleaned = sanitize(given)
                    self.assertEqual(cleaned, expected)
                    dumped = json.dumps(cleaned, allow_nan=False)
                    self.assertEqual(json.loads(dumped, parse_constant=reject_constant),
                                     expected)
                    # Markers are fixed points, incl. under *_tokens keys.
                    self.assertEqual(sanitize(cleaned), cleaned)

    def test_json_default_branches_map_non_finite_floats(self):
        # Issue #192: json_default's ndarray/as_dict/dataclass branches
        # returned raw non-finite floats, so a direct strict dump
        # (allow_nan=False, default=json_default) failed and recorder-
        # style dumps emitted NaN/Infinity tokens. Every branch now
        # applies the #153 marker mapping. (A bare np.float64 still
        # bypasses json_default -- the encoder natively encodes float
        # subclasses -- so it is not asserted here; sanitize() is the
        # path that converts those.)
        def reject_constant(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        @dataclass
        class Inner:
            score: float = float("-inf")

        @dataclass
        class Outer:
            value: float = float("nan")
            samples: object = None
            array: object = None
            inner: object = None
            count: object = None

        class AsDictValue:
            def as_dict(self):
                return {
                    "x": float("inf"), "arr": np.array([float("nan"), 1.0]),
                    "deep": {"y": float("-inf")}, "scalar": np.float32(float("nan")),
                    "count": np.int64(7), "inner": Inner(), "ok": 2.5,
                }

        outer = Outer(
            samples=[float("inf"), 2], array=np.array([[float("nan")], [3.0]]),
            inner=Inner(), count=np.int64(4))
        cases = [
            (np.array([float("nan"), float("inf"), float("-inf"), 1.5]),
             ["NaN", "Infinity", "-Infinity", 1.5]),
            (outer,
             {"value": "NaN", "samples": ["Infinity", 2], "array": [["NaN"], [3.0]],
              "inner": {"score": "-Infinity"}, "count": 4}),
            (AsDictValue(),
             {"x": "Infinity", "arr": ["NaN", 1.0], "deep": {"y": "-Infinity"},
              "scalar": "NaN", "count": 7, "inner": {"score": "-Infinity"},
              "ok": 2.5}),
            (np.float32(float("nan")), "NaN"),
            (np.array([1.0, 2.0]), [1.0, 2.0]),
        ]
        for given, expected in cases:
            with self.subTest(given=repr(given)[:60]):
                mapped = json_default(given)
                self.assertEqual(mapped, expected)
                dumped = json.dumps({"v": given}, allow_nan=False,
                                    default=json_default)
                self.assertEqual(
                    json.loads(dumped, parse_constant=reject_constant),
                    {"v": expected})

    def test_json_default_issue212_containers_keys_cycles(self):
        # Issue #212 item 2: beyond #192's branches, plain containers
        # and mapping keys nested inside a json_default result are
        # marker-walked (sets/frozensets serialize as lists,
        # non-finite and numpy-scalar keys become valid JSON keys),
        # and cyclic dataclass / as_dict() / plain-container values
        # collapse to "[REDACTED]" at the repeat point instead of
        # RecursionError (#154 parity: ancestor-only seen set, so
        # shared siblings still walk normally; depth past the cap
        # collapses the same way). PINNED accepted bound: plain
        # list/tuple/dict structures passed straight to json.dumps
        # never reach json_default (the encoder handles them
        # natively; allow_nan=False raises), exactly like a bare
        # np.float64 -- sanitize() is the path that converts those.
        def reject_constant(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        @dataclass
        class Holder:
            value: object = None
            keymap: object = None

        class AsDictValue:
            def __init__(self, result):
                self._result = result

            def as_dict(self):
                return self._result

        class SelfReferential:
            def as_dict(self):
                return self

        @dataclass
        class Cyclic:
            me: object = None
            score: float = float("nan")

        cyclic = Cyclic()
        cyclic.me = cyclic
        cyclic_dict = {"x": float("inf")}
        cyclic_dict["self"] = cyclic_dict
        cyclic_list = []
        cyclic_list.append(cyclic_list)
        shared = [float("inf")]
        deep = float("inf")
        for _ in range(600):
            deep = [deep]

        cases = [
            (Holder(value=(float("nan"),), keymap=None),
             {"value": ["NaN"], "keymap": None}),
            (Holder(value={float("-inf")}, keymap=None),
             {"value": ["-Infinity"], "keymap": None}),
            (Holder(value=[shared, shared], keymap=None),
             {"value": [["Infinity"], ["Infinity"]], "keymap": None}),
            (Holder(value=None,
                    keymap={float("inf"): 1, np.int64(5): 2,
                            np.float32(float("nan")): 3}),
             {"value": None, "keymap": {"Infinity": 1, 5: 2, "NaN": 3}}),
            (AsDictValue({float("inf"): 1, "ok": (float("nan"),)}),
             {"Infinity": 1, "ok": ["NaN"]}),
            (AsDictValue(cyclic_dict),
             {"x": "Infinity", "self": "[REDACTED]"}),
            (Holder(value=cyclic_list, keymap=None),
             {"value": ["[REDACTED]"], "keymap": None}),
            (cyclic, {"me": "[REDACTED]", "score": "NaN"}),
            (SelfReferential(), "[REDACTED]"),
        ]
        for given, expected in cases:
            with self.subTest(given=repr(given)[:60]):
                mapped = json_default(given)
                self.assertEqual(mapped, expected)
                dumped = json.dumps({"v": given}, allow_nan=False,
                                    default=json_default)
                # Parsed form: JSON object keys are strings (int key
                # 5 above parses back as "5").
                parsed_expected = json.loads(
                    json.dumps(expected, allow_nan=False),
                    parse_constant=reject_constant)
                self.assertEqual(
                    json.loads(dumped, parse_constant=reject_constant),
                    {"v": parsed_expected})
        # Deep (acyclic) nesting past the depth cap collapses instead
        # of raising, and the dump still strict-parses.
        dumped = json.dumps({"v": Holder(value=deep)}, allow_nan=False,
                            default=json_default)
        parsed = json.loads(dumped, parse_constant=reject_constant)
        self.assertIn("[REDACTED]", dumped)
        self.assertEqual(parsed["v"]["keymap"], None)
        # Direct set/frozenset values reach json_default (not native).
        self.assertEqual(json_default({float("inf")}), ["Infinity"])
        self.assertEqual(json_default(frozenset({1})), [1])
        # Accepted bound: encoder-native plain containers bypass
        # json_default entirely, so a direct strict dump still raises.
        with self.assertRaises(ValueError):
            json.dumps({"v": (float("nan"),)}, allow_nan=False,
                       default=json_default)
        with self.assertRaises(ValueError):
            json.dumps({"v": [float("nan")]}, allow_nan=False,
                       default=json_default)
    def test_sanitize_numpy_scalar_token_counts_are_kept(self):
        # Issue #193 item 3: np.int64/np.float32 token counts redacted
        # under *_tokens keys (isinstance gate saw only int/float)
        # while detail/generic positions unwrapped them. They now keep
        # the carve-out: finite values kept (unwrapped), non-finite
        # marker-mapped, idempotently.
        nan = float("nan")
        cases = [
            ({"prompt_tokens": np.int64(5)}, {"prompt_tokens": 5}),
            ({"total_tokens": np.float32(2.5)}, {"total_tokens": 2.5}),
            ({"completion_tokens": np.float32(nan)},
             {"completion_tokens": "NaN"}),
            ({"max_tokens": np.float64(float("inf"))},
             {"max_tokens": "Infinity"}),
            ({"token_count": np.int32(7)}, {"token_count": 7}),
            ({"tokens": np.float32(float("-inf"))}, {"tokens": "-Infinity"}),
            # Bool-shaped numpy scalars are never counts.
            ({"prompt_tokens": np.bool_(True)}, {"prompt_tokens": "[REDACTED]"}),
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for given, expected in cases:
                with self.subTest(given=repr(given)):
                    cleaned = sanitize(given)
                    self.assertEqual(cleaned, expected)
                    json.dumps(cleaned, allow_nan=False)
                    self.assertEqual(sanitize(cleaned), cleaned)

    def test_non_finite_usage_details_strict_artifacts_and_cost_totals(self):
        # Issue #153 end-to-end: events/chat artifacts strict-parse and
        # carry markers, while cost totals (rolled up from the raw trace
        # in log_model_call, before sanitize) are unchanged.
        def reject_constant(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        usage_in = {
            "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": float("nan"), "audio_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": float("inf")},
            "opencode": {"allowance": 0.25,
                         "tokens": {"input": float("-inf"),
                                    "cache": {"read": 80}}},
        }
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue",
                                       model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(make_observation(1)))
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1,
                "retry_count": 0, "raw_response": "{}", "parsed_actions": [],
                "error": None, "usage": usage_in,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": []}})
            logger.finish(success=True, outcome_kind="verified_success",
                          wall_seconds=0.1)

            summary_text = (directory / "summary.json").read_text()
            summary = json.loads(summary_text, parse_constant=reject_constant)
            self.assertEqual(summary["cost"]["prompt_tokens"], 100)
            self.assertEqual(summary["cost"]["completion_tokens"], 50)
            self.assertEqual(summary["cost"]["total_tokens"], 150)
            self.assertEqual(summary["cost"]["allowance"], 0.25)

            events = [json.loads(line, parse_constant=reject_constant)
                      for line in (directory / "events.jsonl").read_text().splitlines()
                      if line]
            model_events = [e for e in events if e["kind"] == "model_request"]
            self.assertEqual(len(model_events), 1)
            usage_out = model_events[0]["usage"]
            self.assertEqual(usage_out["prompt_tokens_details"],
                             {"cached_tokens": "NaN", "audio_tokens": 0})
            self.assertEqual(usage_out["completion_tokens_details"],
                             {"reasoning_tokens": "Infinity"})
            self.assertEqual(usage_out["opencode"]["tokens"]["input"], "-Infinity")
            self.assertEqual(usage_out["opencode"]["tokens"]["cache"], {"read": 80})

            chat = json.loads((directory / model_events[0]["chat_file"]).read_text(),
                              parse_constant=reject_constant)
            self.assertEqual(chat["usage"]["prompt_tokens_details"]["cached_tokens"],
                             "NaN")

    def test_run_logger_skips_non_finite_attempts_and_cost_values(self):
        # Issue #193 items 1-2: attempts=±inf raised OverflowError out
        # of log_model_call (event never appended), and one NaN/inf
        # usage value poisoned every later cost accumulator. Infinite
        # attempt counts now degrade to 0 like NaN, and non-finite
        # usage/backoff/allowance/latency values are skipped like
        # redacted/missing sub-fields, so later finite calls still sum.
        from roboarm.run_logging.session import _safe_int

        self.assertEqual(_safe_int(float("inf")), 0)
        self.assertEqual(_safe_int(float("-inf")), 0)
        self.assertEqual(_safe_int(float("nan")), 0)
        self.assertEqual(_safe_int(None), 0)
        self.assertEqual(_safe_int(2.9), 2)

        def reject_constant(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        base_trace = {
            "model": "muse-ember-1.1", "frame_id": 1, "raw_response": "{}",
            "parsed_actions": [], "error": None,
            "response_message": {"role": "assistant", "content": "{}"},
            "sensor_summary": {"recent_turns": []}}
        poisoned = {
            **base_trace, "attempts": float("inf"), "retry_count": float("inf"),
            "latency_seconds": float("nan"), "backoff_s_after": float("inf"),
            "usage": {
                "prompt_tokens": float("nan"), "completion_tokens": float("inf"),
                "total_tokens": float("-inf"), "opencode": {"allowance": float("inf")}}}
        finite = {
            **base_trace, "attempts": 2, "retry_count": 1,
            "latency_seconds": 0.5,
            "attempt_records": [
                {"outcome": "ok", "backoff_s_after": 0.25},
                {"outcome": "http_error", "backoff_s_after": 0.25}],
            "usage": {
                "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
                "opencode": {"allowance": 0.25}}}
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue",
                                       model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(make_observation(1)))
            logger.log_model_call(1, poisoned)
            logger.log_model_call(1, finite)
            summary = logger.finish(success=True, outcome_kind="verified_success",
                                    wall_seconds=0.1)
            self.assertEqual(summary["counts"]["model_requests"], 2)
            self.assertEqual(summary["counts"]["request_attempts"], 2)
            self.assertEqual(summary["counts"]["request_retries"], 1)
            self.assertEqual(summary["timings"]["total_model_latency_s"], 0.5)
            cost = summary["cost"]
            self.assertEqual(cost["prompt_tokens"], 100)
            self.assertEqual(cost["completion_tokens"], 50)
            self.assertEqual(cost["total_tokens"], 150)
            self.assertEqual(cost["allowance"], 0.25)
            self.assertEqual(cost["attempts_total"], 2)
            self.assertEqual(cost["backoff_total_s"], 0.5)
            self.assertEqual(cost["backoff_source"], "attempt_records")
            # Both model_request events were appended (no raise), and
            # every artifact strict-parses.
            parsed_summary = json.loads(
                (directory / "summary.json").read_text(),
                parse_constant=reject_constant)
            self.assertEqual(parsed_summary["cost"]["prompt_tokens"], 100)
            events = [json.loads(line, parse_constant=reject_constant)
                      for line in (directory / "events.jsonl").read_text().splitlines()
                      if line]
            self.assertEqual(
                len([e for e in events if e["kind"] == "model_request"]), 2)

    def test_run_logger_skips_huge_int_float_conversions(self):
        # Issue #212 item 4 (cost side): huge ints pass _numeric by
        # design (#193) but overflow float(); backoff/allowance
        # conversion sites now skip them via _finite_float instead
        # of raising out of _record_cost (previously caught by the
        # log_model_call wrapper, silently dropping the call's usage
        # rollup that followed the backoff loop).
        def reject_constant(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        base_trace = {
            "model": "muse-ember-1.1", "frame_id": 1, "raw_response": "{}",
            "parsed_actions": [], "error": None,
            "response_message": {"role": "assistant", "content": "{}"},
            "sensor_summary": {"recent_turns": []}}
        huge = {
            **base_trace, "attempts": 2, "retry_count": 1,
            "latency_seconds": 10**400,
            "attempt_records": [
                {"outcome": "ok", "backoff_s_after": 10**400},
                {"outcome": "ok", "backoff_s_after": 0.5}],
            "usage": {
                "prompt_tokens": 100, "completion_tokens": 50,
                "total_tokens": 150,
                "opencode": {"allowance": 10**400}}}
        finite = {
            **base_trace, "attempts": 2, "retry_count": 1,
            "latency_seconds": 0.5,
            "usage": {
                "prompt_tokens": 50, "completion_tokens": 25,
                "total_tokens": 75, "opencode": {"allowance": 0.25}}}
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue",
                                       model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(make_observation(1)))
            logger.log_model_call(1, huge)
            logger.log_model_call(1, finite)
            summary = logger.finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1,
                timings={"diagnostic_captures_s": [10**400, 0.002]})
            self.assertEqual(summary["counts"]["model_requests"], 2)
            self.assertEqual(summary["timings"]["total_model_latency_s"], 0.5)
            self.assertEqual(summary["timings"]["diagnostic_captures_s"], [0.002])
            self.assertEqual(summary["timings"]["diagnostic_s"], 0.002)
            cost = summary["cost"]
            # Huge backoff record skipped, finite sibling counted;
            # both calls' usage rolled up; huge allowance skipped.
            self.assertEqual(cost["backoff_total_s"], 0.5)
            self.assertEqual(cost["prompt_tokens"], 150)
            self.assertEqual(cost["completion_tokens"], 75)
            self.assertEqual(cost["total_tokens"], 225)
            self.assertEqual(cost["allowance"], 0.25)
            json.loads((directory / "summary.json").read_text(),
                       parse_constant=reject_constant)
    def test_sanitize_cyclic_structures_collapse_to_redacted(self):
        # Issue #154(a): ancestor cycles collapse to "[REDACTED]" in both
        # plain and usage-detail recursion instead of raising
        # RecursionError; the marker is a fixed point (idempotent).
        redacted = "[REDACTED]"
        cyclic_dict = {"n": 1}
        cyclic_dict["self"] = cyclic_dict
        cyclic_list = []
        cyclic_list.append(cyclic_list)
        cyclic_tuple = ([],)
        cyclic_tuple[0].append(cyclic_tuple)
        cyclic_detail = {"cached_tokens": 1}
        cyclic_detail["loop"] = cyclic_detail
        # A detail subtree looping back to its plain ancestor also
        # collapses (the ancestor set crosses the detail transition).
        outer = {"n": 2}
        outer["prompt_tokens_details"] = {"loop": outer}
        shared = {"x": 1}
        cases = [
            (cyclic_dict, {"n": 1, "self": redacted}),
            ({"items": cyclic_list}, {"items": [redacted]}),
            (cyclic_tuple, [[redacted]]),
            ({"prompt_tokens_details": cyclic_detail},
             {"prompt_tokens_details": {"cached_tokens": 1, "loop": redacted}}),
            (outer, {"n": 2, "prompt_tokens_details": {"loop": redacted}}),
            # Shared (DAG) sibling substructures are not ancestors and
            # sanitize normally at each occurrence.
            ({"a": shared, "b": shared}, {"a": {"x": 1}, "b": {"x": 1}}),
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for given, expected in cases:
                with self.subTest(given=repr(expected)):
                    cleaned = sanitize(given)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)

        @dataclass
        class Node:
            name: str = "root"
            child: object = None
            api_key: str = "planted-plain-secret-value"

        node = Node()
        node.child = node
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            # Self-referential dataclass collapses at the cycle; the
            # secret-named field keeps its wholesale gate via the
            # mapping branch.
            self.assertEqual(
                sanitize(node),
                {"name": "root", "child": redacted, "api_key": redacted})

    def test_sanitize_deep_nesting_truncates_without_recursion_error(self):
        # Issue #154(a): nesting beyond the depth cap collapses the tail
        # to "[REDACTED]" instead of raising RecursionError, in both plain
        # and usage-detail recursion; ordinary deep structures are kept.
        redacted = "[REDACTED]"

        def nested(depth, key="a"):
            value = 1
            for _ in range(depth):
                value = {key: value}
            return value

        def walk(node, key):
            depth = 0
            while isinstance(node, dict):
                node = node[key]
                depth += 1
            return depth, node

        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            depth, leaf = walk(sanitize(nested(100)), "a")
            self.assertEqual((depth, leaf), (100, 1))
            depth, leaf = walk(sanitize(nested(600)), "a")
            self.assertEqual(leaf, redacted)
            self.assertGreater(depth, 100)
            self.assertLessEqual(depth, 501)
            detail_in = {"prompt_tokens_details": nested(600, "cached_tokens")}
            depth, leaf = walk(sanitize(detail_in)["prompt_tokens_details"], "cached_tokens")
            self.assertEqual(leaf, redacted)
            self.assertGreater(depth, 100)
            json.dumps(sanitize(nested(600)))

    def test_sanitize_usage_detail_root_breadth_is_name_keyed(self):
        # Issue #154(b) (accepted-by-design breadth, pinned): any
        # *_tokens_details prefix and any bare ``tokens`` mapping at any
        # depth is a counts-only root, and COUNT-named keys inside a
        # detail subtree escape the secret gate -- while the same dicts
        # at top level stay wholesale-[REDACTED]. No string leaks below
        # a root: only non-secret names, None, and non-bool numbers.
        redacted = "[REDACTED]"
        planted = "planted-secret-string-value"
        cases = [
            ({"auth_tokens_details": {"cached_tokens": 80, "note": planted, "api_key": planted}},
             {"auth_tokens_details": {"cached_tokens": 80, "note": redacted, "api_key": redacted}}),
            ({"secret_tokens_details": {"cached_tokens": 1, "k": planted}},
             {"secret_tokens_details": {"cached_tokens": 1, "k": redacted}}),
            ({"choices": [{"usage": {"tokens": {"input": 10, "note": planted}}}]},
             {"choices": [{"usage": {"tokens": {"input": 10, "note": redacted}}}]}),
            ({"prompt_tokens_details": {
                "auth_tokens": {"cached_tokens": 5, "note": planted},
                "password_tokens": 42,
                "reasoning_tokens": {"total": 3}}},
             {"prompt_tokens_details": {
                "auth_tokens": {"cached_tokens": 5, "note": redacted},
                "password_tokens": 42,
                "reasoning_tokens": {"total": 3}}}),
            ({"password_tokens": {"a": 1}}, {"password_tokens": redacted}),
        ]
        with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET}, clear=True):
            for given, expected in cases:
                with self.subTest(given=repr(given)[:80]):
                    cleaned = sanitize(given)
                    self.assertEqual(cleaned, expected)
                    self.assertEqual(sanitize(cleaned), cleaned)
                    self.assertNotIn(planted, json.dumps(cleaned))

    def test_sanitize_free_text_secrets_never_reach_any_artifact(self):
        # Issue #32 end-to-end sweep: secrets planted in free-text trace
        # fields (and the task prompt / finish error) must appear in no
        # written artifact file.
        planted = {
            "task": "planted-task-secret-111",
            "error": "planted-error-secret-222",
            "raw": "planted-raw-secret-333",
            "reasoning": "planted-reasoning-secret-444",
            "http": "planted-http-secret-555",
            "finish": "planted-finish-secret-666",
        }
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(
                directory, task=f"pick blue token={planted['task']}",
                model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(make_observation(1)))
            trace = {
                "model": "muse-ember-1.1", "frame_id": 1,
                "raw_response": json.dumps({"api_key": planted["raw"]}),
                "parsed_actions": [],
                "error": f"provider failed api_key={planted['error']}",
                "attempt_records": [{
                    "attempt": 1, "latency_s": 0.1, "outcome": "http_error",
                    "status_code": 401, "error": None,
                    "http_error_body": f"401 Authorization: Basic {planted['http']}",
                }],
                "response_message": {
                    "role": "assistant", "content": "{}",
                    "reasoning_content": f"thinking password={planted['reasoning']}"},
                "sensor_summary": {"recent_turns": []},
                "usage": {"total_tokens": 9},
            }
            logger.log_model_call(1, trace)
            logger.finish(
                success=False, outcome_kind="model_error",
                error=RuntimeError(f"token={planted['finish']}"),
                wall_seconds=0.1)
            blobs = ""
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}:
                    text = path.read_text(errors="ignore")
                    blobs += text
                    for value in planted.values():
                        self.assertNotIn(value, text, path)
            self.assertIn("[REDACTED]", blobs)

    def test_default_run_dir_encodes_timestamp_and_task_slug(self):
        path = default_run_dir("pick up the BLUE block!! and place it center", base=Path("some/root"))
        self.assertEqual(path.parent, Path("some/root"))
        self.assertRegex(path.name, r"^\d{8}T\d{6}Z-pick-up-the-blue-block-and-place-it-center-[0-9a-f]{6}$")

    def test_recorder_writes_manifest_images_chat_events_and_summary(self):
        sim = FakeSim()
        observation = make_observation(1)
        action = Action("move", 20, 20, 10)
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(
                directory, task="pick up the blue block", model_id="muse-ember-1.1",
                image_enabled=True, structured_output=True, scenario="two_object_sort",
                seed=3, variation_cm=1.0, max_turns=4, prompt_version="v-test",
                target_id="blue-cube", goal_xy_cm=(54.0, 8.0))
            payload = _observation_payload(observation)
            logger.log_observation(
                1, payload, diagnostic=capture_diagnostic_ground_truth(sim, action))
            trace = {
                "model": "muse-ember-1.1", "frame_id": 1, "prompt_version": "v-test",
                "input_mode": "rgb_multi_view_plus_sensor_summary", "view_count": 2,
                "structured_output": True, "attempts": 2, "retry_count": 1,
                "attempt_errors": ["TimeoutError: slow"],
                "attempt_records": [{"attempt": 1, "latency_s": 0.4, "outcome": "timeout",
                                     "status_code": None, "error": "TimeoutError: slow"},
                                    {"attempt": 2, "latency_s": 0.1, "outcome": "ok",
                                     "status_code": 200, "error": None}],
                "latency_seconds": 0.5, "status_code": 200, "usage": {"total_tokens": 9},
                "error": None,
                "system_prompt": "SYS-PROMPT", "user_text": "USER-TEXT-JSON",
                "sensor_summary": {"task": "pick blue", "recent_turns": ["earlier turn"],
                                   "image_order": ["workspace_camera", "auxiliary_camera_0"],
                                   "objects_from_rgbd_segmentation": [{"id": "body-5"}]},
                "recent_turns": ["earlier turn"],
                "chat_request": {
                    "model": "muse-ember-1.1", "structured_output": True,
                    "input_mode": "rgb_multi_view_plus_sensor_summary", "view_count": 2,
                    "image_order": ["workspace_camera", "auxiliary_camera_0"],
                    "recent_turns": ["earlier turn"],
                    "messages": [
                        {"role": "system", "content": "SYS-PROMPT"},
                        {"role": "user", "content": [
                            {"type": "text", "text": "USER-TEXT-JSON"},
                            _image_ref("workspace_camera", observation.frame),
                            _image_ref("auxiliary_camera_0", observation.frame.auxiliary_frames[0]),
                        ]},
                    ],
                },
                "response_message": {"role": "assistant", "content": "{}",
                                     "reasoning_content": "thinking text",
                                     "tool_calls": [{"id": "c1", "type": "function"}]},
                "raw_response": "{}", "parsed_actions": [asdict(action)], "error": None,
            }
            logger.log_model_call(1, trace)
            logger.log_action_result(
                1, action, ActionResult(True, "reached"), batch_index=1, batch_size=1,
                diagnostic=capture_diagnostic_ground_truth(sim, action))
            logger.log_rejection(
                1, action, "example rejection", feedback="turn 1: example feedback",
                diagnostic=capture_diagnostic_ground_truth(sim, action))
            logger.finish(
                success=True, outcome_kind="verified_success",
                verification=PlacementVerification(True, True, True, True, True, 1.25, "placement verified"),
                wall_seconds=2.5, timings={"perception_s": 0.1})

            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["task_prompt"], "pick up the blue block")
            self.assertEqual(manifest["model_id"], "muse-ember-1.1")
            self.assertEqual(manifest["model_modalities"], ["image", "text"])
            self.assertTrue(manifest["structured_output"])
            self.assertIn("git_revision", manifest)
            self.assertEqual(manifest["settings"]["provider_key_env_name"], "OPENAI_API_KEY")

            images = sorted((directory / "images").glob("*.png"))
            self.assertEqual(len(images), 2)
            for image in images:
                self.assertEqual(png_size(image), (3, 2))
            self.assertIn("primary_workspace", images[0].name + images[1].name)
            self.assertIn("wrist_auxiliary_0", images[0].name + images[1].name)

            with np.load(next((directory / "sensors").glob("*.npz"))) as arrays:
                self.assertEqual(arrays["rgb"].shape, (2, 3, 3))
                self.assertEqual(arrays["depth_m"].shape, (2, 3))
                self.assertEqual(arrays["auxiliary_0_rgb"].shape, (2, 3, 3))

            events = load_events(directory)
            self.assertEqual(
                [e["kind"] for e in events],
                ["episode_start", "observation", "model_request", "action_result", "rejection", "episode_end"])
            observation_event = events[1]
            self.assertEqual(observation_event["objects"][0]["object_id"], "body-5")
            self.assertEqual(len(observation_event["images"]), 2)
            for image_entry in observation_event["images"]:
                saved = directory / image_entry["path"]
                self.assertEqual(hashlib.sha256(saved.read_bytes()).hexdigest(), image_entry["sha256"])
            self.assertIsNone(observation_event["sensor_error"])
            self.assertEqual(len(observation_event["auxiliary_cameras"]), 1)
            gt = observation_event["diagnostic_ground_truth"]
            self.assertTrue(gt["not_model_visible"])
            self.assertEqual(gt["end_effector"]["workspace_cm"], [20.0, 20.0])
            self.assertEqual(gt["end_effector"]["z_above_table_cm"], 8.0)
            self.assertEqual(gt["end_effector"]["position_error_vs_commanded_cm"], 0.0)
            self.assertEqual(gt["finger_joint_origins"][0]["z_above_table_cm"], 5.0)
            self.assertEqual(gt["fingertips"][0]["tip_z_above_table_cm"], 0.0)
            self.assertEqual(gt["fingertips"][0]["z_above_table_cm"], 0.0)
            self.assertEqual(gt["fingertips"][0]["joint_origin_z_above_table_cm"], 5.0)
            self.assertEqual(gt["fingertips"][0]["tip_clearance_cm"], -5.0)
            self.assertEqual(gt["fingertips"][0]["nearest_object_id"], "blue-cube")
            true_blue = next(o for o in gt["objects"] if o["body_id"] == 5)
            self.assertEqual(true_blue["workspace_cm"], [20.0, 20.0])
            self.assertEqual(true_blue["top_z_above_table_cm"], 5.0)
            self.assertEqual(true_blue["size_cm"], [5.0, 5.0, 5.0])

            model_event = events[2]
            self.assertTrue(model_event["chat_file"])
            self.assertTrue(model_event["reasoning_present"])
            chat = json.loads((directory / model_event["chat_file"]).read_text())
            self.assertEqual(chat["request_messages"][0]["content"], "SYS-PROMPT")
            self.assertEqual(chat["request_messages"][1]["content"][0]["text"], "USER-TEXT-JSON")
            self.assertEqual(chat["recent_turns"], ["earlier turn"])
            self.assertEqual(chat["perceived_object_ids"], ["body-5"])
            self.assertEqual(chat["response_message"]["reasoning_content"], "thinking text")
            self.assertEqual(chat["response_message"]["tool_calls"], [{"id": "c1", "type": "function"}])
            self.assertTrue(chat["reasoning_present"])
            self.assertEqual([r["outcome"] for r in chat["attempt_records"]], ["timeout", "ok"])
            self.assertEqual([r["status_code"] for r in chat["attempt_records"]], [None, 200])
            policy = manifest["settings"]["model_request_policy"]
            self.assertTrue(policy["available"])
            self.assertEqual(policy["timeout_seconds"], 29.202)
            self.assertEqual(policy["attempt_timeouts_seconds"], [29.202, 44.651, 87.441])
            self.assertEqual(policy["attempt_timeout_basis"]["sample_count"], 160)
            self.assertEqual(policy["attempt_timeout_basis"]["p75_seconds"], 19.468)
            self.assertEqual(policy["max_attempts"], 3)
            self.assertAlmostEqual(policy["worst_case_seconds"], 164.294, places=6)
            for field in ("timeout_seconds", "attempt_timeouts_seconds", "max_attempts",
                          "backoff_base_seconds", "backoff_max_seconds"):
                self.assertEqual(policy[f"{field}_source"], "default", field)
            image_parts = [p for p in chat["request_messages"][1]["content"] if p["type"] == "image_url"]
            self.assertEqual(len(image_parts), 2)
            for part in image_parts:
                self.assertEqual(part["png_sha256"],
                                 hashlib.sha256((directory / part["saved_path"]).read_bytes()).hexdigest())
            self.assertNotIn("data:image", (directory / model_event["chat_file"]).read_text())

            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "verified_success")
            self.assertEqual(summary["final_distance_cm"], 1.25)
            self.assertEqual(summary["counts"]["model_requests"], 1)
            self.assertEqual(summary["counts"]["request_retries"], 1)
            self.assertEqual(summary["counts"]["rejected_decisions"], 1)
            self.assertEqual(summary["chat_dir"], "chat")
            markdown = (directory / "summary.md").read_text()
            self.assertIn("pick up the blue block", markdown)
            self.assertIn("verified_success", markdown)
            self.assertIn("not_model_visible", markdown)
            self.assertIn("diagnostics_schema_version", markdown)
            self.assertIn("finger_joint_origins", markdown)
            self.assertIn("chat/", markdown)

    def test_absent_reasoning_records_reasoning_present_false(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(
                directory, task="pick blue", model_id="muse-ember-1.1", image_enabled=True)
            logger.log_observation(1, _observation_payload(make_observation(1)))
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "system_prompt": "S", "user_text": "U", "sensor_summary": {"recent_turns": []}})
            logger.finish(success=False, outcome_kind="terminal_error",
                          error=RuntimeError("boom"), wall_seconds=0.1)
            chat = json.loads(next((directory / "chat").glob("*.json")).read_text())
            self.assertFalse(chat["reasoning_present"])
            self.assertEqual(chat["response_message"], {"content": "{}"})
            self.assertEqual(chat["response_message_source"], "raw_response_fallback")

    def test_reasoning_details_counts_as_reasoning_present(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(make_observation(1)))
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}",
                                     "reasoning_details": [{"type": "reasoning.text", "text": "hmm"}]},
                "sensor_summary": {"recent_turns": []}})
            logger.finish(success=False, outcome_kind="terminal_error",
                          error=RuntimeError("boom"), wall_seconds=0.1)
            chat = json.loads(next((directory / "chat").glob("*.json")).read_text())
            self.assertTrue(chat["reasoning_present"])

    def test_manifest_policy_reflects_env_override(self):
        with tempfile.TemporaryDirectory() as tempdir, patch.dict(
                "os.environ", {"ROBOARM_MODEL_TIMEOUT_SECONDS": "5"}):
            directory = Path(tempdir) / "run"
            create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1").finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1)
            manifest = json.loads((directory / "manifest.json").read_text())
            policy = manifest["settings"]["model_request_policy"]
            self.assertEqual(policy["timeout_seconds"], 5.0)
            self.assertEqual(policy["attempt_timeouts_seconds"], [5.0, 5.0, 5.0])
            self.assertEqual(policy["worst_case_seconds"], 18.0)
            self.assertEqual(policy["timeout_seconds_source"], "env")
            self.assertEqual(policy["attempt_timeouts_seconds_source"], "default")
            self.assertEqual(policy["max_attempts_source"], "default")
            self.assertEqual(policy["backoff_base_seconds_source"], "default")
            self.assertEqual(policy["backoff_max_seconds_source"], "default")

    def test_manifest_policy_sources_distinguish_explicit_equal_to_default(self):
        # The triage probe regression (#40): explicit values equal to the
        # defaults are byte-identical in value but must differ in source.
        env = {"ROBOARM_MODEL_TIMEOUT_SECONDS": "60",
               "ROBOARM_MODEL_MAX_ATTEMPTS": "3"}
        with tempfile.TemporaryDirectory() as tempdir, patch.dict("os.environ", env):
            directory = Path(tempdir) / "run"
            create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1").finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1)
            policy = json.loads((directory / "manifest.json").read_text())[
                "settings"]["model_request_policy"]
            self.assertEqual(policy["timeout_seconds"], 60.0)
            self.assertEqual(policy["attempt_timeouts_seconds"], [60.0, 60.0, 60.0])
            self.assertEqual(policy["timeout_seconds_source"], "env")
            self.assertEqual(policy["max_attempts_source"], "env")
            self.assertEqual(policy["backoff_base_seconds_source"], "default")
            self.assertEqual(policy["backoff_max_seconds_source"], "default")

    def test_manifest_policy_sources_count_dotenv_as_env(self):
        policy_vars = (
            settings.MODEL_REQUEST_TIMEOUT_ENV,
            settings.MODEL_REQUEST_MAX_ATTEMPTS_ENV,
            settings.MODEL_REQUEST_BACKOFF_BASE_ENV,
            settings.MODEL_REQUEST_BACKOFF_MAX_ENV,
        )

        def manifest_policy(file_text, shell_env):
            with tempfile.TemporaryDirectory() as tempdir:
                Path(tempdir, ".env").write_text(file_text, encoding="utf-8")
                directory = Path(tempdir) / "run"
                previous = os.getcwd()
                os.chdir(tempdir)
                try:
                    with patch.dict(os.environ, {}):
                        # Remove (not ""-set) so ./.env setdefault can fill.
                        for name in policy_vars:
                            os.environ.pop(name, None)
                        os.environ.update(shell_env)
                        create_run_logger(
                            directory, task="pick blue",
                            model_id="muse-ember-1.1").finish(
                            success=True, outcome_kind="verified_success", wall_seconds=0.1)
                finally:
                    os.chdir(previous)
                return json.loads((directory / "manifest.json").read_text())[
                    "settings"]["model_request_policy"]

        cases = [
            (".env value counts as env", "ROBOARM_MODEL_TIMEOUT_SECONDS=7\n", {},
             7.0, "env"),
            ("shell wins over .env file", "ROBOARM_MODEL_TIMEOUT_SECONDS=7\n",
             {"ROBOARM_MODEL_TIMEOUT_SECONDS": "9"}, 9.0, "env"),
            (".env empty entry is default", "ROBOARM_MODEL_TIMEOUT_SECONDS=\n", {},
             29.202, "default"),
        ]
        for name, file_text, shell_env, expected_value, expected_source in cases:
            with self.subTest(name=name):
                policy = manifest_policy(file_text, shell_env)
                self.assertEqual(policy["timeout_seconds"], expected_value)
                self.assertEqual(policy["timeout_seconds_source"], expected_source)

    def test_manifest_policy_invalid_env_shape_unchanged(self):
        with tempfile.TemporaryDirectory() as tempdir, patch.dict(
                "os.environ", {"ROBOARM_MODEL_TIMEOUT_SECONDS": "soon-not-a-number"}):
            directory = Path(tempdir) / "run"
            create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1").finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1)
            manifest_text = (directory / "manifest.json").read_text()
            policy = json.loads(manifest_text)["settings"]["model_request_policy"]
            self.assertEqual(policy, {"available": False, "error_type": "ValueError"})
            self.assertNotIn("soon-not-a-number", manifest_text)

    def test_manifest_policy_snapshot_non_dict_sources_never_raises(self):
        # #149: a non-mapping model_request_policy_sources() return must
        # normalize to all-default sources, not raise AttributeError
        # out of create_run_logger.
        for bogus in (None, "bogus", 42):
            with self.subTest(sources=bogus), tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                with patch.object(settings, "model_request_policy_sources",
                                  return_value=bogus):
                    logger = create_run_logger(
                        directory, task="pick blue", model_id="muse-ember-1.1")
                logger.finish(success=True, outcome_kind="verified_success",
                              wall_seconds=0.1)
                manifest = json.loads((directory / "manifest.json").read_text())
                policy = manifest["settings"]["model_request_policy"]
                self.assertTrue(policy["available"])
                for field in ("timeout_seconds", "attempt_timeouts_seconds", "max_attempts",
                              "backoff_base_seconds", "backoff_max_seconds"):
                    self.assertEqual(policy[f"{field}_source"], "default", field)

    def test_manifest_settings_derive_from_settings_module_at_use_time(self):
        with tempfile.TemporaryDirectory() as tempdir, \
                patch.object(settings, "MODEL", "patched-model"), \
                patch.object(settings, "API_KEY_ENV", "PATCHED_PROVIDER_KEY"), \
                patch.object(settings, "BASE_URL", "https://patched.example/v1"):
            directory = Path(tempdir) / "run"
            create_run_logger(directory, task="pick blue", model_id="patched-model").finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1)
            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["settings"]["default_model"], "patched-model")
            self.assertEqual(manifest["settings"]["provider_key_env_name"], "PATCHED_PROVIDER_KEY")
            self.assertEqual(manifest["settings"]["endpoint_host"], "patched.example")
            self.assertEqual(manifest["endpoint_host"], "patched.example")
            self.assertEqual(manifest["model_modalities"], sorted(settings.MODEL_INPUT_MODALITIES))

    def test_observation_and_chat_filenames_sanitize_path_components(self):
        from roboarm.run_logging.session import _safe_path_component

        self.assertEqual(_safe_path_component(".."), "unnamed")
        self.assertEqual(_safe_path_component("."), "unnamed")
        self.assertEqual(_safe_path_component(""), "unnamed")
        self.assertEqual(_safe_path_component("primary_workspace"), "primary_workspace")
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            payload = _observation_payload(make_observation(1))
            payload["frame_id"] = "../../escape2"
            payload["views"][0]["view"] = "../../escape1"
            payload["views"][0]["frame_id"] = "../../escape2"
            logger.log_observation(1, payload)
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": "../../x", "attempts": 1,
                "retry_count": 0, "raw_response": "{}", "parsed_actions": [], "error": None,
                "system_prompt": "S", "user_text": "U", "sensor_summary": {"recent_turns": []}})
            logger.finish(success=False, outcome_kind="terminal_error",
                          error=RuntimeError("boom"), wall_seconds=0.1)

            run_root = directory.resolve()
            for written in directory.rglob("*"):
                if written.is_file():
                    self.assertTrue(written.resolve().is_relative_to(run_root), written)
            # Nothing escaped into the temp parent beside the run directory.
            self.assertEqual([p.name for p in Path(tempdir).iterdir()], ["run"])
            images = list((directory / "images").glob("*.png"))
            self.assertTrue(images)
            for image in images:
                self.assertTrue(image.resolve().is_relative_to((directory / "images").resolve()))
            events = load_events(directory)
            observation_event = next(e for e in events if e["kind"] == "observation")
            # Filenames are sanitized; the audit trail keeps the raw values.
            self.assertEqual(observation_event["images"][0]["view"], "../../escape1")
            self.assertEqual(observation_event["frame_id"], "../../escape2")
            model_event = next(e for e in events if e["kind"] == "model_request")
            self.assertTrue((directory / model_event["chat_file"]).resolve().is_relative_to(run_root))

    def test_malformed_json_body_records_invalid_response_attempt_in_chat(self):
        response_obj = Mock()
        response_obj.__enter__ = Mock(return_value=response_obj)
        response_obj.__exit__ = Mock(return_value=False)
        response_obj.read.return_value = b"not-json{{"
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), \
                    patch.object(harness.TableSim, "from_scenario", return_value=FakeSim()), \
                    patch.object(harness, "perceive", return_value=make_observation(3)), \
                    patch.object(intent.urllib.request, "urlopen", return_value=response_obj), \
                    redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, "did not complete within 1"):
                harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            events = load_events(directory)
            model_event = next(e for e in events if e["kind"] == "model_request")
            self.assertEqual(len(model_event["attempt_records"]), 1)
            record = model_event["attempt_records"][0]
            self.assertEqual(record["outcome"], "invalid_response")
            self.assertEqual(record["status_code"], 200)
            self.assertIn("JSONDecodeError", record["error"])
            chat = json.loads((directory / model_event["chat_file"]).read_text())
            self.assertEqual(chat["attempt_records"], model_event["attempt_records"])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "max_turns_exhausted")

    def test_npz_failure_is_recorded_in_observation_event(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            with patch.object(np, "savez_compressed", side_effect=RuntimeError("npz boom")):
                result = logger.log_observation(1, _observation_payload(make_observation(1)))
            self.assertIn("npz boom", result["sensor_error"])
            self.assertIsNone(result["sensor_file"])
            self.assertEqual(len(result["images"]), 2)
            logger.finish(success=False, outcome_kind="terminal_error",
                          error=RuntimeError("done"), wall_seconds=0.1)
            event = load_events(directory)[1]
            self.assertIn("npz boom", event["sensor_error"])

    def test_nonempty_run_dir_is_refused(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            with self.assertRaisesRegex(FileExistsError, "not empty|already exists"):
                create_run_logger(directory, task="again", model_id="muse-ember-1.1")

    def test_harness_episode_records_full_timeline_and_gt_stays_out_of_model_history(self):
        plans = [
            (Action("move", 20, 20, 10), Action("gripper", state="closed")),
            DONE,
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans) as fake:
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode(
                        "pick up the blue block and place it at x=54 cm, y=8 cm",
                        max_turns=2, artifact_dir=directory)
            self.assertTrue(result.success)
            self.assertIn(f"run_artifacts={directory}", out.getvalue())
            self.assertTrue(fake.sim.closed)

            events = load_events(directory)
            self.assertEqual(
                [e["kind"] for e in events],
                ["episode_start", "observation", "model_request", "action_result", "action_result",
                 "action_image", "observation", "model_request", "verification", "episode_end"])
            self.assertEqual([e["batch_index"] for e in events if e["kind"] == "action_result"], [1, 2])
            action_image = next(e for e in events if e["kind"] == "action_image")
            self.assertEqual(action_image["batch_index"], 2)
            self.assertEqual(action_image["stage"], "post_action")
            self.assertEqual([i["view"] for i in action_image["images"]],
                             ["primary_workspace", "wrist_auxiliary_0"])
            for entry in action_image["images"]:
                self.assertTrue((directory / entry["path"]).is_file())
                self.assertIn("batch2-post_action", entry["path"])
            close_event = [e for e in events if e["kind"] == "action_result"][1]
            close_gt = close_event["diagnostic_ground_truth"]
            self.assertEqual(close_gt["held_object_id"], "blue-cube")
            self.assertEqual(close_gt["contacting_object_ids"], [5])
            self.assertEqual([j["link"] for j in close_gt["gripper"]["joint_positions"]], [9, 10])
            self.assertEqual(close_gt["gripper"]["joint_positions"][0]["position_rad"], 0.0)
            self.assertEqual(close_gt["held_offset"]["object_id"], "blue-cube")
            self.assertEqual(close_gt["contact_points"][0]["object_body_id"], 5)
            self.assertEqual(close_gt["contact_points"][0]["contact_position_world_m"],
                             [0.35, -0.1, 0.66])
            self.assertEqual(close_gt["finger_joint_origins"][0]["z_above_table_cm"], 5.0)
            self.assertEqual(close_gt["fingertips"][0]["tip_z_above_table_cm"], 0.0)
            self.assertTrue(all(
                e["diagnostic_ground_truth"]["not_model_visible"]
                for e in events if "diagnostic_ground_truth" in e))
            for event in events:
                if event["kind"] == "model_request":
                    self.assertTrue(event["chat_file"])
                    self.assertTrue((directory / event["chat_file"]).is_file())
                    self.assertFalse(event["reasoning_present"])

            histories = json.dumps([c.history for c in fake.calls])
            self.assertNotIn("diagnostic_ground_truth", histories)
            self.assertNotIn("not_model_visible", histories)
            self.assertNotIn("world_m", histories)

            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "verified_success")
            self.assertIn("diagnostic_s", summary["timings"])
            self.assertIn("recording_s", summary["timings"])
            self.assertEqual(summary["task_prompt"], "pick up the blue block and place it at x=54 cm, y=8 cm")
            self.assertEqual(summary["counts"]["turns"], 2)
            self.assertEqual(summary["counts"]["accepted_actions"], 2)
            self.assertEqual(len(list((directory / "images").glob("turn-001-*.png"))), 4)
            self.assertEqual(len(list((directory / "images").glob("turn-002-*.png"))), 2)
            self.assertEqual(
                sorted(p.name for p in (directory / "images").glob("*post_action*")),
                ["turn-001-batch2-post_action-primary_workspace.png",
                 "turn-001-batch2-post_action-wrist_auxiliary_0.png"])
            self.assertEqual(len(list((directory / "chat").glob("*.json"))), 2)

    def test_real_intent_path_chat_artifact_matches_sent_payload_and_saved_pngs(self):
        done_json = json.dumps({"kind": "done", "object_id": "body-5", "goal_xy_cm": [54, 8]})
        body = {
            "id": "resp-1",
            "system_fingerprint": "fp_123",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "logprobs": {"content": [{"text": "x", "logprob": -0.1}]},
                "extra_field": {"a": 1},
                "message": {
                    "role": "assistant",
                    "content": done_json,
                    "reasoning_content": "I see the blue cube; placing it now.",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "done"}}],
                },
            }],
            "usage": {"total_tokens": 42, "prompt_tokens": 10},
        }
        response_obj = Mock()
        response_obj.__enter__ = Mock(return_value=response_obj)
        response_obj.__exit__ = Mock(return_value=False)
        response_obj.read.return_value = json.dumps(body).encode()

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            sim = FakeSim()
            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), \
                    patch.object(harness.TableSim, "from_scenario", return_value=sim), \
                    patch.object(harness, "perceive", return_value=make_observation(7)), \
                    patch.object(harness, "verify_placement",
                                 return_value=PlacementVerification(
                                     True, True, True, True, True, 0.0, "placement verified")), \
                    patch.object(intent.urllib.request, "urlopen", return_value=response_obj) as urlopen, \
                    redirect_stdout(io.StringIO()):
                result = harness.run_episode(
                    "pick up the blue block", max_turns=1, artifact_dir=directory)
            self.assertTrue(result.success)

            sent = json.loads(urlopen.call_args.args[0].data)
            events = load_events(directory)
            model_event = next(e for e in events if e["kind"] == "model_request")
            chat = json.loads((directory / model_event["chat_file"]).read_text())

            # Exact system/user text as sent on the wire.
            self.assertEqual(chat["request_messages"][0]["content"],
                             sent["messages"][0]["content"])
            self.assertEqual(chat["request_messages"][1]["content"][0]["text"],
                             sent["messages"][1]["content"][0]["text"])
            self.assertEqual(chat["request_messages"][1]["content"][0]["type"], "text")

            # Image refs hash-match both the wire payload and the saved PNGs.
            sent_images = sent["messages"][1]["content"][1:]
            chat_images = [p for p in chat["request_messages"][1]["content"]
                           if p["type"] == "image_url"]
            self.assertEqual(len(chat_images), len(sent_images))
            for sent_part, chat_part in zip(sent_images, chat_images):
                wire_bytes = base64.b64decode(sent_part["image_url"]["url"].split(",", 1)[1])
                self.assertEqual(chat_part["png_sha256"], hashlib.sha256(wire_bytes).hexdigest())
                self.assertEqual(chat_part["png_byte_length"], len(wire_bytes))
                saved = directory / chat_part["saved_path"]
                self.assertEqual(chat_part["png_sha256"],
                                 hashlib.sha256(saved.read_bytes()).hexdigest())
            self.assertNotIn("data:image", (directory / model_event["chat_file"]).read_text())

            # Full provider message preserved verbatim (incl. reasoning + tool_calls).
            self.assertEqual(chat["response_message"]["reasoning_content"],
                             "I see the blue cube; placing it now.")
            self.assertEqual(chat["response_message"]["tool_calls"],
                             body["choices"][0]["message"]["tool_calls"])
            self.assertEqual(chat["response_message"]["content"], done_json)
            self.assertTrue(chat["reasoning_present"])
            self.assertEqual(chat["finish_reason"], "stop")
            self.assertEqual(chat["usage"], {"total_tokens": 42, "prompt_tokens": 10})
            self.assertEqual(chat["parsed_actions"][0]["kind"], "done")

            # #15: choice fields promoted verbatim into chat, in parity
            # with the events row; both fingerprint aliases equal.
            self.assertEqual(chat["response_system_fingerprint"], "fp_123")
            self.assertEqual(chat["system_fingerprint"], "fp_123")
            self.assertEqual(chat["response_choice_fields"], {
                "index": 0,
                "logprobs": {"content": [{"text": "x", "logprob": -0.1}]},
                "extra_field": {"a": 1},
            })
            self.assertEqual(chat["response_choice_fields"],
                             model_event["response_choice_fields"])
            self.assertEqual(chat["response_system_fingerprint"],
                             model_event["response_system_fingerprint"])
            self.assertFalse(chat["synthesized_by_harness"])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["synthesized_model_events"], 0)
            self.assertNotIn("Synthesized model events",
                             (directory / "summary.md").read_text())

            # Correlation: perceived ids agree across observation, summary, chat.
            observation_event = next(e for e in events if e["kind"] == "observation")
            self.assertEqual(chat["perceived_object_ids"], ["body-5"])
            self.assertEqual([o["object_id"] for o in observation_event["objects"]], ["body-5"])
            self.assertEqual(
                [o["id"] for o in chat["sensor_summary"]["objects_from_rgbd_segmentation"]],
                ["body-5"])

    def test_chat_artifact_fingerprint_aliases_direct(self):
        from roboarm.run_logging.chat_history import build_chat_artifact

        cases = [
            ("only alias supplied", {"system_fingerprint": "fp-only"}, "fp-only"),
            ("primary empty retained, no fallback",
             {"response_system_fingerprint": "", "system_fingerprint": "fp-choice"}, ""),
            ("neither supplied", {}, None),
        ]
        for name, extra, expected in cases:
            with self.subTest(name=name):
                trace = {"system_prompt": "S", "user_text": "U", **extra}
                chat = build_chat_artifact(trace, turn=1, call_id="turn-001-call-1")
                self.assertEqual(chat["response_system_fingerprint"], expected)
                self.assertEqual(chat["system_fingerprint"], expected)
                self.assertIsNone(chat["response_choice_fields"])
                self.assertFalse(chat["synthesized_by_harness"])

    def test_real_intent_oversized_choice_field_ref_is_copied_to_chat(self):
        done_json = json.dumps({"kind": "done", "object_id": "body-5", "goal_xy_cm": [54, 8]})
        oversized = {"content": [{"token": "t" * 3000}]}
        body = {"id": "resp-big", "choices": [{
            "index": 0, "finish_reason": "stop", "logprobs": oversized,
            "message": {"role": "assistant", "content": done_json}}]}
        response_obj = Mock()
        response_obj.__enter__ = Mock(return_value=response_obj)
        response_obj.__exit__ = Mock(return_value=False)
        response_obj.read.return_value = json.dumps(body).encode()
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), \
                    patch.object(harness.TableSim, "from_scenario", return_value=FakeSim()), \
                    patch.object(harness, "perceive", return_value=make_observation(7)), \
                    patch.object(harness, "verify_placement",
                                 return_value=PlacementVerification(
                                     True, True, True, True, True, 0.0, "placement verified")), \
                    patch.object(intent.urllib.request, "urlopen", return_value=response_obj), \
                    redirect_stdout(io.StringIO()):
                result = harness.run_episode(
                    "pick up the blue block", max_turns=1, artifact_dir=directory)
            self.assertTrue(result.success)
            model_event = next(e for e in load_events(directory)
                               if e["kind"] == "model_request")
            chat_text = (directory / model_event["chat_file"]).read_text()
            chat = json.loads(chat_text)
            ref = chat["response_choice_fields"]["logprobs"]
            self.assertEqual(ref, model_event["response_choice_fields"]["logprobs"])
            self.assertEqual(sorted(ref), ["keys", "length", "sha256"])
            self.assertNotIn("t" * 100, chat_text)

    def test_synthesized_bypass_episode_is_flagged_in_chat_and_summary(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE], bypass_turns={1}):
                with redirect_stdout(io.StringIO()):
                    result = harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            self.assertTrue(result.success)
            model_event = next(e for e in load_events(directory)
                               if e["kind"] == "model_request")
            self.assertIsNone(model_event["system_prompt"])
            self.assertTrue(model_event["synthesized_by_harness"])
            chat = json.loads((directory / model_event["chat_file"]).read_text())
            self.assertIsNone(chat["request_messages"][0]["content"])
            self.assertTrue(chat["synthesized_by_harness"])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["synthesized_model_events"], 1)
            self.assertIn(
                "- Synthesized model events (no intent trace; system_prompt null by design): 1",
                (directory / "summary.md").read_text())

    def test_synthesized_error_turn_then_real_turn_recovers(self):
        plans = [RuntimeError("model returned an invalid action: bogus"), DONE]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans, bypass_turns={1}):
                with redirect_stdout(io.StringIO()):
                    result = harness.run_episode("pick blue", max_turns=2, artifact_dir=directory)
            self.assertTrue(result.success)
            model_events = [e for e in load_events(directory) if e["kind"] == "model_request"]
            self.assertEqual(len(model_events), 2)
            first_chat = json.loads((directory / model_events[0]["chat_file"]).read_text())
            second_chat = json.loads((directory / model_events[1]["chat_file"]).read_text())
            self.assertTrue(first_chat["synthesized_by_harness"])
            self.assertIn("invalid action", first_chat["error"])
            self.assertFalse(second_chat["synthesized_by_harness"])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["synthesized_model_events"], 1)

    def test_events_fsync_per_event_and_close(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with patch("os.fsync") as mock_fsync:
                logger = create_run_logger(
                    directory, task="pick blue", model_id="muse-ember-1.1")
                logger.log_model_call(1, {
                    "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1,
                    "retry_count": 0, "raw_response": "{}", "parsed_actions": [],
                    "error": None, "system_prompt": "S", "user_text": "U",
                    "sensor_summary": {"recent_turns": []}})
                logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            events = load_events(directory)
            # One fsync per _append (episode_start, model_request,
            # episode_end) plus one from close().
            self.assertEqual(mock_fsync.call_count, len(events) + 1)

    def test_events_fsync_failure_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with patch("os.fsync", side_effect=OSError("disk boom")):
                logger = create_run_logger(
                    directory, task="pick blue", model_id="muse-ember-1.1")
                logger.log_model_call(1, {
                    "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1,
                    "retry_count": 0, "raw_response": "{}", "parsed_actions": [],
                    "error": None, "system_prompt": "S", "user_text": "U",
                    "sensor_summary": {"recent_turns": []}})
                summary = logger.finish(
                    success=True, outcome_kind="verified_success", wall_seconds=0.1)
            self.assertTrue(summary["success"])
            self.assertTrue(logger._events_sync_degraded)
            self.assertEqual(len(load_events(directory)), 3)
            self.assertTrue((directory / "summary.json").is_file())

    def test_rejection_feedback_is_logged_verbatim_and_fed_back(self):
        plans = [(Action("gripper", state="closed"),), DONE]
        results = [ActionResult(False, "grasp failed: gripper closed without contacting a scene object")]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans, execute_results=results) as fake:
                with redirect_stdout(io.StringIO()):
                    result = harness.run_episode("pick blue", max_turns=2, artifact_dir=directory)
            self.assertTrue(result.success)
            events = load_events(directory)
            rejection = next(e for e in events if e["kind"] == "rejection")
            self.assertIn("grasp failed", rejection["reason"])
            self.assertEqual(rejection["feedback_to_model"], fake.calls[1].history[-1])
            self.assertTrue(rejection["diagnostic_ground_truth"]["not_model_visible"])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["rejected_decisions"], 1)
            self.assertEqual(summary["counts"]["accepted_actions"], 0)

    def test_no_gt_capture_without_recorder(self):
        calls = []
        original = harness.capture_diagnostic_ground_truth

        def counting(sim, action=None):
            calls.append(action)
            return original(sim, action)

        with fake_episode([DONE]):
            with patch.object(harness, "capture_diagnostic_ground_truth", side_effect=counting), \
                    redirect_stdout(io.StringIO()):
                result = harness.run_episode("pick blue", max_turns=1)  # no artifact_dir
        self.assertTrue(result.success)
        self.assertEqual(calls, [])

    def test_console_log_teed_and_per_capture_diagnostic_timings(self):
        plans = [
            (Action("move", 20, 20, 10), Action("gripper", state="closed")),
            DONE,
        ]
        original = harness.capture_diagnostic_ground_truth
        calls = []

        def counting(sim, action=None):
            calls.append(action)
            return original(sim, action)

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans):
                out = io.StringIO()
                with patch.object(harness, "capture_diagnostic_ground_truth",
                                  side_effect=counting), redirect_stdout(out):
                    result = harness.run_episode(
                        "pick up the blue block and place it at x=54 cm, y=8 cm",
                        max_turns=2, artifact_dir=directory,
                        on_request=lambda trace: print("callback-marker"))
            self.assertTrue(result.success)
            console = (directory / "console.log").read_text()
            for line in (f"run_artifacts={directory}", "turn=1 frame=",
                         "turn=1 planned_actions=2", "turn=1 batch_action="):
                self.assertIn(line, console)
                self.assertIn(line, out.getvalue())
            self.assertIn("turn=2 ", console)
            self.assertIn("verified=True", console)
            # Callback prints during the episode are teed too (#96 §2.3).
            self.assertIn("callback-marker", console)

            summary = json.loads((directory / "summary.json").read_text())
            captures = summary["timings"]["diagnostic_captures_s"]
            self.assertEqual(len(calls), 5)
            self.assertEqual(len(captures), 5)
            self.assertEqual(summary["timings"]["diagnostic_captures_count"], 5)
            self.assertEqual(summary["timings"]["diagnostic_captures_max_s"], max(captures))
            self.assertEqual(summary["timings"]["diagnostic_s"], round(sum(captures), 6))
            self.assertTrue(all(value >= 0 for value in captures))
            self.assertEqual(summary["console_file"], "console.log")
            markdown = (directory / "summary.md").read_text()
            self.assertIn("console.log", markdown)
            self.assertIn("Diagnostic captures: count=5", markdown)

    def test_no_console_tee_without_logger(self):
        with fake_episode([DONE]):
            out = io.StringIO()
            with redirect_stdout(out):
                result = harness.run_episode("pick blue", max_turns=1)
                self.assertIs(sys.stdout, out)
        self.assertTrue(result.success)
        self.assertIn("turn=1 planned_actions=1", out.getvalue())

    def test_console_tee_restores_stdout_on_episode_failure(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([(Action("move", 20, 20, 10),)]):
                out = io.StringIO()
                with redirect_stdout(out):
                    with self.assertRaisesRegex(RuntimeError, "did not complete within 1"):
                        harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
                    self.assertIs(sys.stdout, out)
            console = (directory / "console.log").read_text()
            self.assertIn("turn=1 planned_actions=1", console)
            self.assertTrue((directory / "summary.json").is_file())

    def test_console_tee_restores_stdout_when_sim_close_raises(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE]) as fake:
                fake.sim.close = Mock(side_effect=RuntimeError("close boom"))
                out = io.StringIO()
                with redirect_stdout(out):
                    with self.assertRaisesRegex(RuntimeError, "close boom"):
                        harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
                    self.assertIs(sys.stdout, out)
            self.assertIn("turn=1 planned_actions=1",
                          (directory / "console.log").read_text())

    def test_console_tee_restored_when_start_print_fails(self):
        # #148: the moved run_artifacts= print sits after tee install;
        # a broken-pipe caller stdout there must not leak the _Tee.
        class BrokenStdout:
            encoding = "utf-8"

            def write(self, text):
                raise BrokenPipeError("broken pipe")

            def flush(self):
                raise BrokenPipeError("broken pipe")

            def isatty(self):
                return False

        broken = BrokenStdout()
        real_stdout = sys.stdout
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE]):
                try:
                    # No redirect_stdout wrapper: it would mask a leaked tee.
                    sys.stdout = broken
                    with self.assertRaises(BrokenPipeError):
                        harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
                    self.assertIs(sys.stdout, broken)  # restored, not a _Tee
                finally:
                    sys.stdout = real_stdout
            self.assertIn(f"run_artifacts={directory}",
                          (directory / "console.log").read_text())
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "terminal_error")
            self.assertEqual(summary["error_type"], "BrokenPipeError")

    def test_tee_file_stream_failure_does_not_break_stdout(self):
        class BadStream:
            def write(self, text):
                raise OSError("disk full")

            def flush(self):
                raise OSError("disk full")

        caller = io.StringIO()
        tee = harness._Tee(caller, BadStream())
        self.assertEqual(tee.write("hello\n"), 6)
        self.assertEqual(caller.getvalue(), "hello\n")
        tee.flush()  # must not raise
        self.assertFalse(tee.isatty())

    def test_session_derives_diagnostic_capture_count_and_max(self):
        cases = [
            ("list plus scalar kept",
             {"diagnostic_captures_s": [0.001, 0.004, 0.002], "diagnostic_s": 0.007},
             [0.001, 0.004, 0.002], 3, 0.004, 0.007),
            ("empty list fills scalar zero", {"diagnostic_captures_s": []},
             [], 0, None, 0.0),
            # Issue #212 item 4: huge ints pass _numeric by design
            # (#193) but overflow float(); they are skipped like
            # non-finite captures instead of raising out of finish().
            ("huge-int captures skipped",
             {"diagnostic_captures_s": [10**400, 0.001, 0.004]},
             [0.001, 0.004], 2, 0.004, 0.005),
        ]
        for name, timings, expected_list, expected_count, expected_max, expected_s in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                logger = create_run_logger(
                    directory, task="pick blue", model_id="muse-ember-1.1")
                logger.finish(success=True, outcome_kind="verified_success",
                              wall_seconds=0.1, timings=timings)
                summary = json.loads((directory / "summary.json").read_text())
                self.assertEqual(summary["timings"]["diagnostic_captures_s"], expected_list)
                self.assertEqual(summary["timings"]["diagnostic_captures_count"], expected_count)
                self.assertEqual(summary["timings"]["diagnostic_captures_max_s"], expected_max)
                self.assertEqual(summary["timings"]["diagnostic_s"], expected_s)
                self.assertNotIn("console_file", summary)
                self.assertIn(f"Diagnostic captures: count={expected_count}",
                              (directory / "summary.md").read_text())

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.finish(success=True, outcome_kind="verified_success",
                          wall_seconds=0.1, timings={"perception_s": 0.1})
            summary = json.loads((directory / "summary.json").read_text())
            for key in ("diagnostic_captures_s", "diagnostic_captures_count",
                        "diagnostic_captures_max_s", "console_file"):
                self.assertNotIn(key, summary["timings"])
            self.assertNotIn("console_file", summary)
            self.assertNotIn("Diagnostic captures", (directory / "summary.md").read_text())

    def test_non_list_diagnostic_captures_s_is_dropped(self):
        # #150: a malformed (non-list) value is omitted, not passed
        # verbatim into summary timings; sibling timings are kept.
        for bogus in ("bogus-string", 3.5, {"count": 1}):
            with self.subTest(captures=bogus), tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                logger = create_run_logger(
                    directory, task="pick blue", model_id="muse-ember-1.1")
                logger.finish(success=True, outcome_kind="verified_success",
                              wall_seconds=0.1,
                              timings={"diagnostic_captures_s": bogus,
                                       "perception_s": 0.1})
                summary = json.loads((directory / "summary.json").read_text())
                for key in ("diagnostic_captures_s", "diagnostic_captures_count",
                            "diagnostic_captures_max_s"):
                    self.assertNotIn(key, summary["timings"])
                self.assertEqual(summary["timings"]["perception_s"], 0.1)
                self.assertNotIn("Diagnostic captures",
                                 (directory / "summary.md").read_text())

    def test_console_open_failure_warns_and_episode_continues(self):
        class StubLogger(NullRunLogger):
            is_enabled = True

        with tempfile.TemporaryDirectory() as tempdir:
            file_path = Path(tempdir) / "not-a-directory"
            file_path.write_text("x", encoding="utf-8")
            stub = StubLogger()
            stub.directory = file_path
            with fake_episode([DONE]):
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode(
                        "pick blue", max_turns=1, run_logger=stub)
                    self.assertIs(sys.stdout, out)
            self.assertTrue(result.success)
            self.assertIn("warning: console.log disabled", out.getvalue())

    def test_gt_capture_raising_does_not_crash_episode_with_recorder(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE]):
                with patch.object(harness, "capture_diagnostic_ground_truth",
                                  side_effect=RuntimeError("gt boom")), \
                        redirect_stdout(io.StringIO()):
                    result = harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            self.assertTrue(result.success)
            event = next(e for e in load_events(directory) if e["kind"] == "observation")
            self.assertIn("gt boom", json.dumps(event["diagnostic_ground_truth"]["errors"]))

    def test_cli_model_run_uses_override_dir_and_default_dir(self):
        with tempfile.TemporaryDirectory() as tempdir:
            override = Path(tempdir) / "custom-run"
            with fake_episode([DONE]):
                with redirect_stdout(io.StringIO()):
                    result = cli.run(
                        "pick up the blue block", model=True, artifact_dir=override, max_turns=1)
            self.assertTrue(result.success)
            self.assertEqual(json.loads((override / "manifest.json").read_text())["task_prompt"],
                             "pick up the blue block")

            auto = Path(tempdir) / "auto-run"
            with fake_episode([DONE]), patch.object(cli, "default_run_dir", return_value=auto):
                out = io.StringIO()
                with redirect_stdout(out):
                    cli.run("pick up the blue block", model=True, max_turns=1)
            self.assertTrue((auto / "summary.json").is_file())
            self.assertIn(f"run_artifacts={auto}", out.getvalue())

    def test_cli_disable_flag_skips_artifacts(self):
        with tempfile.TemporaryDirectory() as tempdir:
            target = Path(tempdir) / "should-not-exist"
            with fake_episode([DONE]):
                out = io.StringIO()
                with redirect_stdout(out):
                    cli.run("pick blue", model=True, max_turns=1,
                            artifact_dir=target, disable_run_artifacts=True)
            self.assertFalse(target.exists())
            self.assertNotIn("run_artifacts=", out.getvalue())

    def test_cli_parser_passes_artifact_flags_and_help_documents_semantics(self):
        with tempfile.TemporaryDirectory() as tempdir, patch.object(cli, "run") as run:
            with patch.object(sys, "argv", ["prog", "--model", "--artifact-dir",
                                            str(Path(tempdir) / "x"), "--no-run-logging", "pick blue"]):
                cli.main()
            self.assertEqual(run.call_args.kwargs["artifact_dir"], Path(tempdir) / "x")
            self.assertTrue(run.call_args.kwargs["disable_run_artifacts"])

            with patch.object(sys, "argv", ["prog", "--model", "pick blue"]):
                cli.main()
            self.assertIsNone(run.call_args.kwargs["artifact_dir"])
            self.assertFalse(run.call_args.kwargs["disable_run_artifacts"])

        out = io.StringIO()
        with patch.object(sys, "argv", ["prog", "--help"]), redirect_stdout(out), \
                self.assertRaises(SystemExit) as raised:
            cli.main()
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("<rand6>", out.getvalue())
        self.assertIn("new or empty", out.getvalue())

    def test_evaluate_catalog_warns_artifact_dir_ignored(self):
        out = io.StringIO()
        with patch.object(cli, "run_catalog", return_value=[]), \
                patch.object(sys, "argv", ["prog", "--evaluate-catalog",
                                           "--artifact-dir", "/tmp/ignored", "task"]), \
                redirect_stdout(out):
            cli.main()
        self.assertIn("--artifact-dir is ignored", out.getvalue())

    def test_terminal_transport_failure_flushes_artifacts_with_error(self):
        def break_trace(trace, call):
            trace.update({"attempts": 3, "retry_count": 2, "raw_response": None,
                          "error": "timed out", "status_code": None})

        plans = [RuntimeError("OpenCode vision action request failed after 3 attempts: timed out")]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans, trace_mutator=break_trace):
                with redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(RuntimeError, "after 3 attempts") as raised:
                    harness.run_episode("pick blue", max_turns=3, artifact_dir=directory)
            self.assertIs(raised.exception, plans[0])
            self.assertEqual(raised.exception.outcome_kind, "terminal_error")
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "terminal_error")
            self.assertEqual(summary["error_type"], "RuntimeError")
            self.assertIn("after 3 attempts", summary["error_message"])
            self.assertEqual(summary["counts"]["request_retries"], 2)
            events = load_events(directory)
            self.assertEqual([e["kind"] for e in events],
                             ["episode_start", "observation", "model_request", "episode_end"])
            self.assertIn("after 3 attempts", events[-1]["error"])

    def test_finish_failure_does_not_mask_terminal_error(self):
        plans = [RuntimeError("OpenCode vision action request failed after 3 attempts: timed out")]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans):
                out = io.StringIO()
                with redirect_stdout(out), \
                        patch.object(RunLogger, "finish", side_effect=RuntimeError("finish boom")), \
                        self.assertRaises(RuntimeError) as raised:
                    harness.run_episode("pick blue", max_turns=3, artifact_dir=directory)
            self.assertIn("after 3 attempts", str(raised.exception))
            self.assertNotIn("finish boom", str(raised.exception))
            self.assertIn("warning: run artifact logging failed", out.getvalue())

    def test_harness_preserves_intent_outcome_kind_annotation(self):
        annotated = RuntimeError(
            "OpenCode Go vision request failed (HTTP 503) after 3 attempts "
            "(per-attempt timeouts 29.202s, 44.651s, 87.441s, nominal worst-case turn budget 164.294s; "
            "per-attempt socket timeouts, not a total deadline)")
        annotated.outcome_kind = "http_error"
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([annotated]):
                with redirect_stdout(io.StringIO()), \
                        self.assertRaises(RuntimeError) as raised:
                    harness.run_episode("pick blue", max_turns=3, artifact_dir=directory)
            self.assertIs(raised.exception, annotated)
            self.assertEqual(raised.exception.outcome_kind, "http_error")
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "terminal_error")

    def test_max_turns_exhaustion_is_recorded(self):
        plans = [(Action("gripper", state="closed"),)] * 2
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans):
                with redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(RuntimeError, "did not complete within 2") as raised:
                    harness.run_episode("pick blue", max_turns=2, artifact_dir=directory)
            self.assertEqual(raised.exception.outcome_kind, "max_turns_exhausted")
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "max_turns_exhausted")
            self.assertEqual(summary["counts"]["turns"], 2)
            self.assertEqual(summary["counts"]["actions_executed"], 2)

    def test_secret_never_appears_in_any_artifact_file(self):
        planted = {
            "x-api-key": "planted-x-api-value",
            "X-Api-Key": "planted-X-Api-value",
            "client_secret": "planted-client-secret-value",
            "auth_token": "planted-auth-token-value",
            "link": "https://example.test/r?key=planted-url-key&a=1",
        }

        def leak(trace, call):
            trace["raw_response"] = f'{{"leaked": "{SECRET}"}}'
            trace["attempt_errors"] = [f"Bearer {SECRET}"]
            trace.update(planted)

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with patch.dict("os.environ", {"OPENAI_API_KEY": SECRET, "OPENCODE_SESSION_ID": "sess-secret-1"}):
                with fake_episode([DONE], trace_mutator=leak):
                    with redirect_stdout(io.StringIO()):
                        harness.run_episode(
                            f"pick blue {SECRET}", max_turns=1, artifact_dir=directory)
            blobs = ""
            for path in directory.rglob("*"):
                if path.is_file():
                    text = path.read_bytes().decode("utf-8", errors="ignore")
                    blobs += text
                    self.assertNotIn(SECRET, text, path)
                    self.assertNotIn("sess-secret-1", text, path)
                    for value in planted.values():
                        self.assertNotIn(value.split("?key=")[-1].split("&")[0], text, path)
            self.assertIn("[REDACTED]", (directory / "events.jsonl").read_text())
            self.assertIn("a=1", blobs)

    def test_logging_failure_does_not_crash_episode(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE]):
                out = io.StringIO()
                with redirect_stdout(out), patch.object(
                        RunLogger, "log_observation",
                        side_effect=RuntimeError("disk full")):
                    result = harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            self.assertTrue(result.success)
            self.assertIn("warning: run artifact logging failed", out.getvalue())

    def test_raising_user_on_request_does_not_crash_success_episode(self):
        def raising(trace):
            raise ValueError(CREDENTIAL_ERROR)

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE]):
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode(
                        "pick blue", max_turns=1, artifact_dir=directory, on_request=raising)
            self.assertTrue(result.success)
            self.assertEqual(
                out.getvalue().count(
                    f"warning: on_request callback failed on turn 1: ValueError: {CREDENTIAL_ERROR}"), 1)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "verified_success")
            events = load_events(directory)
            model_event = next(e for e in events if e["kind"] == "model_request")
            self.assertEqual(model_event["callback_error"], f"ValueError: {CREDENTIAL_ERROR}")

    def test_raising_user_on_request_preserves_invalid_then_done_recovery(self):
        def raising(trace):
            raise BOOM

        plans = [RuntimeError("model returned an invalid action: unsupported action"), DONE]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans):
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode(
                        "pick blue", max_turns=2, artifact_dir=directory, on_request=raising)
            self.assertTrue(result.success)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "verified_success")
            events = load_events(directory)
            model_events = [e for e in events if e["kind"] == "model_request"]
            self.assertEqual(model_events[0]["callback_error"], "CallbackBoom: caller callback exploded")
            self.assertEqual(model_events[1]["callback_error"], "CallbackBoom: caller callback exploded")

    def test_raising_user_on_request_preserves_transport_terminal_error(self):
        def raising(trace):
            raise BOOM

        def break_trace(trace, call):
            trace.update({"attempts": 3, "retry_count": 2, "raw_response": None,
                          "error": "timed out", "status_code": None})

        transport = RuntimeError("OpenCode vision action request timed out after 3 attempts: slow")
        plans = [transport]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans, trace_mutator=break_trace):
                out = io.StringIO()
                with redirect_stdout(out), self.assertRaises(RuntimeError) as raised:
                    harness.run_episode(
                        "pick blue", max_turns=3, artifact_dir=directory, on_request=raising)
            self.assertIs(raised.exception, transport)
            self.assertIsNot(raised.exception, BOOM)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "terminal_error")
            self.assertIn("timed out after 3 attempts", summary["error_message"])
            events = load_events(directory)
            model_event = next(e for e in events if e["kind"] == "model_request")
            self.assertEqual(model_event["error"], "timed out")
            self.assertEqual(model_event["callback_error"], "CallbackBoom: caller callback exploded")

    def test_invalid_action_turn_counts_toward_summary_inference_s(self):
        plans = [RuntimeError("model returned an invalid action: unsupported action"), DONE]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans, call_delay_s=0.06):
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode(
                        "pick blue", max_turns=2, artifact_dir=directory)
            self.assertTrue(result.success)
            summary = json.loads((directory / "summary.json").read_text())
            timings = summary["timings"]
            self.assertGreaterEqual(timings["inference_s"], 0.11)
            self.assertLess(timings["inference_s"], timings["wall_seconds"])
            self.assertEqual(summary["counts"]["model_requests"], 2)
            self.assertEqual(timings["total_model_latency_s"], 0.02)
            self.assertIn(
                "decision_rejected=model returned an invalid action: unsupported action",
                out.getvalue())

    def test_invalid_action_turn_counts_toward_exhausted_summary_inference_s(self):
        plans = [RuntimeError("model returned an invalid action: unsupported action")]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans, call_delay_s=0.06):
                with redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(RuntimeError, "did not complete within 1"):
                    harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "max_turns_exhausted")
            self.assertGreaterEqual(summary["timings"]["inference_s"], 0.05)

    def test_unwritable_artifact_dir_warns_and_episode_succeeds(self):
        with fake_episode([DONE]):
            out = io.StringIO()
            with redirect_stdout(out):
                result = harness.run_episode(
                    "pick blue", max_turns=1, artifact_dir=Path("/proc/roboarm-nope/run"))
        self.assertTrue(result.success)
        self.assertIn("warning: run artifact logging disabled", out.getvalue())

    def test_second_run_same_explicit_dir_is_refused_and_first_run_intact(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode([DONE]):
                with redirect_stdout(io.StringIO()):
                    harness.run_episode("pick blue", max_turns=1, artifact_dir=directory)
            summary_before = (directory / "summary.json").read_text()
            events_before = (directory / "events.jsonl").read_text()
            with fake_episode([DONE]):
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode("pick blue again", max_turns=1, artifact_dir=directory)
            self.assertTrue(result.success)
            self.assertIn("warning: run artifact logging disabled", out.getvalue())
            self.assertEqual((directory / "summary.json").read_text(), summary_before)
            self.assertEqual((directory / "events.jsonl").read_text(), events_before)

    def test_events_are_readable_mid_episode_before_close(self):
        snapshots = []
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"

            def on_observation(turn, observation):
                text = (directory / "events.jsonl").read_text()
                snapshots.append([json.loads(line)["kind"] for line in text.splitlines() if line])

            with fake_episode([DONE]):
                with redirect_stdout(io.StringIO()):
                    harness.run_episode("pick blue", max_turns=1, artifact_dir=directory,
                                        on_observation=on_observation)
            self.assertEqual(snapshots[0], ["episode_start", "observation"])

    def test_real_sim_diagnostic_reports_true_tip_below_cube_top_at_close(self):
        from roboarm.sim import TableSim

        sim = TableSim([("blue-cube", "blue", 28, 18, 5), ("red-cube", "red", 42, 42, 8)])
        try:
            moved = sim.execute(Action("move", 28, 18, 5))
            self.assertTrue(moved.accepted, moved.detail)
            closed = sim.execute(Action("gripper", state="closed"))
            self.assertTrue(closed.accepted, closed.detail)
            gt = capture_diagnostic_ground_truth(sim, Action("gripper", state="closed"))
        finally:
            sim.close()
        self.assertTrue(gt["not_model_visible"])
        self.assertTrue(gt["available"], gt.get("errors"))
        blue_body = next(o["body_id"] for o in gt["objects"] if o["object_id"] == "blue-cube")
        blue = next(o for o in gt["objects"] if o["body_id"] == blue_body)
        self.assertAlmostEqual(blue["top_z_above_table_cm"], 5.0, delta=0.1)
        self.assertAlmostEqual(blue["size_cm"][2], 5.0, delta=0.1)
        self.assertAlmostEqual(blue["aabb"]["min_z_above_table_cm"], 0.0, delta=0.1)
        self.assertEqual(len(gt["fingertips"]), 2)
        for tip, origin in zip(gt["fingertips"], gt["finger_joint_origins"]):
            # True tip (AABB low) at z=5 command sits ~1.9 cm above the
            # table, well below the 5 cm cube top; the joint origin sits
            # ~7.7 cm above the table and must not be read as the tip.
            self.assertAlmostEqual(tip["tip_z_above_table_cm"], 1.9, delta=0.6)
            self.assertAlmostEqual(tip["z_above_table_cm"], tip["tip_z_above_table_cm"], delta=0.001)
            self.assertAlmostEqual(origin["z_above_table_cm"], 7.7, delta=0.6)
            self.assertAlmostEqual(tip["joint_origin_z_above_table_cm"], 7.7, delta=0.6)
            self.assertLess(tip["tip_clearance_vs_objects_cm"]["blue-cube"], -2.5)
            self.assertAlmostEqual(tip["tip_clearance_cm"],
                                   tip["tip_clearance_vs_objects_cm"]["blue-cube"], delta=0.001)
            self.assertEqual(tip["nearest_object_id"], "blue-cube")
        self.assertEqual(gt["held_object_id"], "blue-cube")
        self.assertEqual([j["link"] for j in gt["gripper"]["joint_positions"]], [9, 10])
        for joint in gt["gripper"]["joint_positions"]:
            self.assertGreaterEqual(joint["position_rad"], 0.0)
            self.assertLessEqual(joint["position_rad"], 0.04)
        self.assertEqual(gt["held_offset"]["object_id"], "blue-cube")
        self.assertEqual(gt["held_offset"]["body_id"], blue_body)
        self.assertIn("centre_delta_vs_end_effector_cm", gt["held_offset"])
        self.assertIn(blue_body, [c["object_body_id"] for c in gt["contact_points"]])

    def test_tip_clearance_headline_null_over_empty_table(self):
        from roboarm.sim import TableSim

        sim = TableSim()  # blue-cube (35,16,h5), red-cube (42,42,h8)
        try:
            moved = sim.execute(Action("move", 10, 10, 10))
            self.assertTrue(moved.accepted, moved.detail)
            gt = capture_diagnostic_ground_truth(sim, Action("move", 10, 10, 10))
        finally:
            sim.close()
        self.assertEqual(len(gt["fingertips"]), 2)
        for tip in gt["fingertips"]:
            self.assertIsNone(tip["tip_clearance_cm"])
            self.assertIsNone(tip["nearest_object_id"])
            self.assertIsNone(tip["nearest_object_top_z_above_table_cm"])
            self.assertIn("no object footprint", tip["tip_clearance_note"])
        # The per-object dict stays ungated arithmetic (link 9 pinned).
        link9_dict = gt["fingertips"][0]["tip_clearance_vs_objects_cm"]
        self.assertAlmostEqual(link9_dict["blue-cube"], 2.623, delta=0.5)
        self.assertAlmostEqual(link9_dict["red-cube"], -0.377, delta=0.5)

    def test_tip_clearance_headline_null_between_objects(self):
        from roboarm.sim import TableSim

        sim = TableSim([("blue", "blue", 22, 20, 5), ("red", "red", 38, 20, 8)])
        try:
            moved = sim.execute(Action("move", 30, 20, 10))
            self.assertTrue(moved.accepted, moved.detail)
            gt = capture_diagnostic_ground_truth(sim, Action("move", 30, 20, 10))
        finally:
            sim.close()
        self.assertEqual(len(gt["fingertips"]), 2)
        for tip in gt["fingertips"]:
            self.assertIsNone(tip["tip_clearance_cm"])
            self.assertIsNone(tip["nearest_object_id"])
            self.assertIsNone(tip["nearest_object_top_z_above_table_cm"])
            self.assertIn("no object footprint", tip["tip_clearance_note"])
            self.assertAlmostEqual(tip["tip_clearance_vs_objects_cm"]["blue"], 1.91, delta=0.3)
            self.assertAlmostEqual(tip["tip_clearance_vs_objects_cm"]["red"], -1.09, delta=0.3)

    def test_tip_clearance_headline_selects_footprint_object_over_taller_neighbour(self):
        from roboarm.sim import TableSim

        sim = TableSim([("blue", "blue", 28, 20, 5), ("red", "red", 34, 20, 8)])
        try:
            moved = sim.execute(Action("move", 28, 20, 10))
            self.assertTrue(moved.accepted, moved.detail)
            gt = capture_diagnostic_ground_truth(sim, Action("move", 28, 20, 10))
        finally:
            sim.close()
        link9, link10 = gt["fingertips"]
        # South finger's corner is 4.55 cm from blue's footprint (> one
        # finger-AABB width in y): gated out, never the taller neighbour.
        self.assertIsNone(link9["tip_clearance_cm"])
        self.assertIsNone(link9["nearest_object_id"])
        self.assertIsNone(link9["nearest_object_top_z_above_table_cm"])
        self.assertIn("no object footprint", link9["tip_clearance_note"])
        # North finger is within one finger width of blue (rect-dist 1.07)
        # and far from red by footprint (5.06): headline is blue's top.
        self.assertEqual(link10["nearest_object_id"], "blue")
        self.assertAlmostEqual(link10["tip_clearance_cm"], 1.904, delta=0.3)
        self.assertAlmostEqual(link10["tip_clearance_cm"],
                               link10["tip_clearance_vs_objects_cm"]["blue"], delta=0.001)
        self.assertAlmostEqual(link10["tip_clearance_vs_objects_cm"]["red"], -1.096, delta=0.3)
        self.assertNotIn("tip_clearance_note", link10)

    def test_tip_clearance_headline_strict_containment_beats_expanded_neighbour(self):
        from roboarm.sim import TableSim

        sim = TableSim([("blue", "blue", 28, 20, 8), ("red", "red", 28, 26, 5)])
        try:
            moved = sim.execute(Action("move", 28, 20, 10))
            self.assertTrue(moved.accepted, moved.detail)
            gt = capture_diagnostic_ground_truth(sim, Action("move", 28, 20, 10))
        finally:
            sim.close()
        link9, link10 = gt["fingertips"]
        self.assertIsNone(link9["tip_clearance_cm"])
        self.assertIsNone(link9["nearest_object_id"])
        self.assertIsNone(link9["nearest_object_top_z_above_table_cm"])
        self.assertIn("no object footprint", link9["tip_clearance_note"])
        # Link 10's corner is strictly inside red's footprint ([23.501,
        # 28.501] in y) while only near blue's expanded footprint: strict
        # containment wins, so the headline is red, not the taller blue.
        self.assertEqual(link10["nearest_object_id"], "red")
        self.assertAlmostEqual(link10["tip_clearance_cm"], 1.904, delta=0.3)
        self.assertAlmostEqual(link10["tip_clearance_cm"],
                               link10["tip_clearance_vs_objects_cm"]["red"], delta=0.001)
        self.assertAlmostEqual(link10["tip_clearance_vs_objects_cm"]["blue"], -1.096, delta=0.3)
        self.assertNotIn("tip_clearance_note", link10)

    def test_tip_clearance_headline_nearest_centre_among_containing_footprints(self):
        def fake_aabb(self_p, body, link=-1, physicsClientId=None):
            if body == 5:
                # ws footprint [15,25]^2, top 5 cm (centre ws (20,20) below).
                return (0.30, -0.15, 0.625), (0.40, -0.05, 0.675)
            if body == 6:
                # ws footprint [17,27]^2, top 7 cm (centre ws (19,19) below).
                return (0.32, -0.13, 0.625), (0.42, -0.03, 0.695)
            if link == 11:
                return (0.34, -0.11, 0.695), (0.36, -0.09, 0.715)
            # Finger links: corner ws (18,18), tip z 0 above table.
            return (0.33, -0.12, 0.625), (0.37, -0.08, 0.73)

        def fake_base(self_p, body_id, physicsClientId=None):
            positions = {5: (0.35, -0.1, 0.65), 6: (0.34, -0.11, 0.66)}
            return positions[body_id], (0.0, 0.0, 0.0, 1.0)

        with patch.object(FakeP, "getAABB", fake_aabb), \
                patch.object(FakeP, "getBasePositionAndOrientation", fake_base):
            gt = capture_diagnostic_ground_truth(FakeSim())
        self.assertEqual(len(gt["fingertips"]), 2)
        for tip in gt["fingertips"]:
            self.assertEqual(tip["lowest_point"]["workspace_cm"], [18.0, 18.0])
            # Corner (18,18) is strictly inside both footprints, so the
            # strict tier resolves by nearest centre: red (dist 1.41) beats
            # blue (2.83) even though blue is first in sim-object order.
            self.assertEqual(tip["nearest_object_id"], "red-cube")
            self.assertEqual(tip["nearest_object_top_z_above_table_cm"], 7.0)
            self.assertEqual(tip["tip_clearance_cm"], -7.0)
            self.assertEqual(tip["tip_clearance_vs_objects_cm"],
                             {"blue-cube": -5.0, "red-cube": -7.0})
            self.assertNotIn("tip_clearance_note", tip)

    def test_diagnostic_capture_degrades_per_section_without_aabb_or_joint_state(self):
        sim = FakeSim()
        missing = {"getAABB": AttributeError("no aabb"), "getJointState": AttributeError("no joint state")}
        with patch.object(FakeP, "getAABB", side_effect=missing["getAABB"]), \
                patch.object(FakeP, "getJointState", side_effect=missing["getJointState"]):
            gt = capture_diagnostic_ground_truth(sim)
            self.assertTrue(gt["available"], gt.get("errors"))
            self.assertEqual(gt["finger_joint_origins"][0]["z_above_table_cm"], 5.0)
            self.assertIn("no aabb", gt["fingertips"][0]["aabb_error"])
            self.assertIn("no aabb", gt["objects"][0]["aabb_error"])
            self.assertEqual(gt["objects"][0]["workspace_cm"], [20.0, 20.0])
            self.assertIn("no joint state", gt["gripper"]["joint_positions"][0]["error"])
            with tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                with fake_episode([DONE]):
                    with redirect_stdout(io.StringIO()):
                        result = harness.run_episode(
                            "pick blue", max_turns=1, artifact_dir=directory)
                self.assertTrue(result.success)

    def test_diagnostic_capture_degrades_without_get_contact_points(self):
        sim = FakeSim()
        with patch.object(FakeP, "getContactPoints", side_effect=AttributeError("no gcp")):
            gt = capture_diagnostic_ground_truth(sim)
            self.assertTrue(gt["available"], gt.get("errors"))
            self.assertEqual(gt["contact_points"], [])
            self.assertEqual(gt["contacting_body_ids"], [])
            self.assertEqual(gt["contacting_object_ids"], [])
            self.assertEqual(gt["contact_points_cap"], 32)
            self.assertIs(gt["contact_points_truncated"], False)
            self.assertEqual(gt["contacts_error"], "AttributeError: no gcp")
            self.assertIn("contacts: AttributeError: no gcp", gt["errors"])
            # Sibling sections unaffected.
            self.assertEqual(gt["objects"][0]["workspace_cm"], [20.0, 20.0])
            self.assertEqual(gt["fingertips"][0]["tip_z_above_table_cm"], 0.0)
            self.assertIn("end_effector", gt)
            self.assertIsNone(gt["held_offset"])
            # Defaults survive sanitize/label_diagnostic into a real episode.
            with tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                with fake_episode([DONE]):
                    with redirect_stdout(io.StringIO()):
                        result = harness.run_episode(
                            "pick blue", max_turns=1, artifact_dir=directory)
                self.assertTrue(result.success)
                event = next(e for e in load_events(directory) if e["kind"] == "observation")
                egt = event["diagnostic_ground_truth"]
                self.assertEqual(egt["contact_points"], [])
                self.assertIn("no gcp", egt["contacts_error"])

    def test_diagnostic_capture_degrades_without_invert_transform(self):
        sim = FakeSim()
        sim.held = sim.objects[0]  # held_offset EE-frame branch is otherwise unreachable
        with patch.object(FakeP, "invertTransform", side_effect=AttributeError("no invert")):
            gt = capture_diagnostic_ground_truth(sim)
            self.assertTrue(gt["available"], gt.get("errors"))
            self.assertNotIn("errors", gt)  # per-entry degradation only
            held_offset = gt["held_offset"]
            self.assertEqual(held_offset["object_id"], "blue-cube")
            self.assertEqual(held_offset["centre_world_m"], [0.35, -0.1, 0.65])
            self.assertIn("centre_delta_vs_end_effector_cm", held_offset)
            self.assertIn("no invert", held_offset["end_effector_frame_error"])
            self.assertNotIn("centre_in_end_effector_frame_cm", held_offset)
            self.assertEqual(gt["gripper"]["held_offset"]["end_effector_frame_error"],
                             held_offset["end_effector_frame_error"])  # mirrored view
            self.assertEqual(gt["contacting_object_ids"], [5])  # contacts unaffected

    def test_diagnostic_capture_degrades_without_multiply_transforms(self):
        sim = FakeSim()
        sim.held = sim.objects[0]  # held_offset EE-frame branch is otherwise unreachable
        with patch.object(FakeP, "multiplyTransforms", side_effect=AttributeError("no multiply")):
            gt = capture_diagnostic_ground_truth(sim)
            self.assertTrue(gt["available"], gt.get("errors"))
            self.assertNotIn("errors", gt)  # per-entry degradation only
            held_offset = gt["held_offset"]
            self.assertEqual(held_offset["object_id"], "blue-cube")
            self.assertEqual(held_offset["centre_world_m"], [0.35, -0.1, 0.65])
            self.assertIn("centre_delta_vs_end_effector_cm", held_offset)
            self.assertIn("no multiply", held_offset["end_effector_frame_error"])
            self.assertNotIn("centre_in_end_effector_frame_cm", held_offset)
            self.assertEqual(gt["gripper"]["held_offset"]["end_effector_frame_error"],
                             held_offset["end_effector_frame_error"])  # mirrored view
            self.assertEqual(gt["contacting_object_ids"], [5])  # contacts unaffected

    def test_diagnostic_capture_degrades_without_get_link_state(self):
        sim = FakeSim()
        sim.held = sim.objects[0]
        with patch.object(FakeP, "getLinkState", side_effect=AttributeError("no link")):
            gt = capture_diagnostic_ground_truth(sim)
            self.assertIs(gt["available"], False)
            self.assertNotIn("end_effector", gt)
            self.assertIn("end_effector: AttributeError: no link", gt["errors"])
            self.assertEqual(gt["finger_joint_origins"][0]["error"], "AttributeError: no link")
            # Fingertips still derive from the (intact) AABB, minus joint-origin fields.
            self.assertEqual(gt["fingertips"][0]["tip_z_above_table_cm"], 0.0)
            self.assertNotIn("joint_origin_z_above_table_cm", gt["fingertips"][0])
            self.assertEqual(gt["objects"][0]["workspace_cm"], [20.0, 20.0])
            self.assertEqual(gt["gripper"]["joint_positions"][0]["link"], 9)  # getJointState intact
            self.assertNotIn("end_effector_frame_error", gt["held_offset"])  # ee_pos is None
            self.assertEqual(gt["contacting_object_ids"], [5])

    def test_diagnostic_contact_points_cap_truncates_at_32(self):
        contact = (1, 2, 5, 9, -1, (0.35, -0.1, 0.65), (0.35, -0.1, 0.66),
                   (0.0, 0.0, 1.0), 0.0, 10.0) + (0.0,) * 16
        for count, kept, truncated in [(40, 32, True), (30, 30, False)]:
            with self.subTest(count=count), \
                    patch.object(FakeP, "getContactPoints", return_value=[contact] * count):
                gt = capture_diagnostic_ground_truth(FakeSim())
                self.assertEqual(len(gt["contact_points"]), kept)
                self.assertIs(gt["contact_points_truncated"], truncated)
                self.assertEqual(gt["contact_points_cap"], 32)
                # Contacting ids come from the full list, computed before capping.
                self.assertEqual(gt["contacting_object_ids"], [5])
                self.assertEqual(gt["contacting_body_ids"], [5])
                self.assertEqual(gt["contact_points"][0]["object_body_id"], 5)
                self.assertEqual(gt["contact_points"][0]["contact_position_world_m"],
                                 [0.35, -0.1, 0.66])
                self.assertNotIn("errors", gt)

    def test_record_action_image_records_failures_and_null_logger_is_noop(self):
        self.assertEqual(NULL_LOGGER.record_action_image(1, 2, object()), {})
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="post action", model_id="muse-ember-1.1")
            failed = logger.record_action_image(1, 2, object())
            self.assertIn("image_error", failed["images"][0])
            refs = logger.record_action_image(1, 2, make_observation(3).frame)
            self.assertEqual([i["view"] for i in refs["images"]],
                             ["primary_workspace", "wrist_auxiliary_0"])
            for entry in refs["images"]:
                self.assertTrue((directory / entry["path"]).is_file())
                self.assertIn("turn-001-batch2-post_action", entry["path"])
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            kinds = [e["kind"] for e in load_events(directory)]
            self.assertEqual(kinds.count("action_image"), 2)

    def test_post_action_image_not_captured_without_logger(self):
        plans = [(Action("gripper", state="closed"),), DONE]
        captures = []
        original_capture = FakeSim.capture

        def counting(self):
            captures.append(1)
            return original_capture(self)

        with fake_episode(plans):
            with patch.object(FakeSim, "capture", counting), redirect_stdout(io.StringIO()):
                result = harness.run_episode("pick blue", max_turns=2)  # no artifact_dir
        self.assertTrue(result.success)
        # One pre-action capture per turn; no post-action capture logged.
        self.assertEqual(len(captures), 2)

    def test_raising_record_action_image_does_not_crash_episode(self):
        plans = [(Action("gripper", state="closed"),), DONE]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans) as fake:
                out = io.StringIO()
                with redirect_stdout(out), patch.object(
                        RunLogger, "record_action_image",
                        side_effect=RuntimeError("record boom")):
                    result = harness.run_episode("pick blue", max_turns=2, artifact_dir=directory)
            self.assertTrue(result.success)
            self.assertTrue(fake.sim.closed)
            self.assertIn("warning: post-action image capture failed: record boom", out.getvalue())
            events = load_events(directory)
            kinds = [e["kind"] for e in events]
            self.assertIn("action_result", kinds)
            self.assertIn("episode_end", kinds)
            self.assertNotIn("action_image", kinds)  # mock replaced the method: no event appended
            # #166: the failure is persisted, not stdout-only.
            failures = [e for e in events if e["kind"] == "post_action_image_failed"]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["turn"], 1)
            self.assertEqual(failures[0]["batch_index"], 1)
            self.assertEqual(failures[0]["error_type"], "RuntimeError")
            self.assertIn("record boom", failures[0]["error"])
            self.assertEqual(list((directory / "images").glob("*post_action*")), [])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "verified_success")  # successful close still reported
            self.assertEqual(summary["counts"]["post_action_images"], 0)
            self.assertEqual(summary["counts"]["post_action_image_failures"], 1)
            self.assertIn("Post-action image failures",
                          (directory / "summary.md").read_text())

    def test_raising_post_action_capture_does_not_crash_episode(self):
        plans = [(Action("gripper", state="closed"),), DONE]
        original_capture = FakeSim.capture
        calls = []

        def flaky(self):
            calls.append(1)
            if len(calls) == 2:  # 1st = turn-1 pre-action capture (unguarded);
                raise RuntimeError("capture boom")  # 2nd = post-action capture (guarded)
            return original_capture(self)

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with fake_episode(plans) as fake, patch.object(FakeSim, "capture", flaky):
                out = io.StringIO()
                with redirect_stdout(out):
                    result = harness.run_episode("pick blue", max_turns=2, artifact_dir=directory)
            self.assertTrue(result.success)
            self.assertTrue(fake.sim.closed)
            self.assertIn("warning: post-action image capture failed: capture boom", out.getvalue())
            events = load_events(directory)
            kinds = [e["kind"] for e in events]
            self.assertIn("action_result", kinds)
            self.assertIn("episode_end", kinds)
            self.assertNotIn("action_image", kinds)
            # #166: capture-side failures persist the same way.
            failures = [e for e in events if e["kind"] == "post_action_image_failed"]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["error_type"], "RuntimeError")
            self.assertIn("capture boom", failures[0]["error"])
            self.assertEqual(list((directory / "images").glob("*post_action*")), [])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["outcome"], "verified_success")
            self.assertEqual(summary["counts"]["post_action_images"], 0)
            self.assertEqual(summary["counts"]["post_action_image_failures"], 1)
            # Turn-1 pre-action, failed post-action attempt, turn-2 pre-action.
            self.assertEqual(len(calls), 3)

    def test_record_post_action_image_failure_persists_event_and_count(self):
        # #166 direct logger pin: event + summary count, null no-op,
        # and a finished logger records/counts nothing further.
        self.assertEqual(
            NULL_LOGGER.record_post_action_image_failure(1, 1, RuntimeError("x")), {})
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            refs = logger.record_post_action_image_failure(2, 3, RuntimeError("boom"))
            self.assertEqual(refs["error_type"], "RuntimeError")
            self.assertEqual(refs["error"], "boom")
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            self.assertEqual(
                logger.record_post_action_image_failure(2, 3, RuntimeError("late")), {})
            events = load_events(directory)
            failures = [e for e in events if e["kind"] == "post_action_image_failed"]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["turn"], 2)
            self.assertEqual(failures[0]["batch_index"], 3)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["post_action_image_failures"], 1)
            self.assertEqual(summary["counts"]["post_action_images"], 0)

    def test_reasoning_blob_deduped_in_events_with_hash_ref_matching_chat(self):
        blob = "x" * 60000 + f" {SECRET}"
        with tempfile.TemporaryDirectory() as tempdir, patch.dict(
                "os.environ", {"OPENAI_API_KEY": SECRET}):
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(make_observation(1)))
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}",
                                     "reasoning_details": [
                                         {"type": "reasoning.encrypted", "data": blob}]},
                "sensor_summary": {"recent_turns": []}})
            logger.log_model_call(2, {
                "model": "muse-ember-1.1", "frame_id": 2, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}",
                                     "reasoning_content": "I see the blue cube"},
                "sensor_summary": {"recent_turns": []}})
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)

            events_text = (directory / "events.jsonl").read_text()
            self.assertNotIn("x" * 1000, events_text)
            self.assertLess(len(events_text), 30000)
            self.assertNotIn(SECRET, events_text)
            events = load_events(directory)
            model_events = [e for e in events if e["kind"] == "model_request"]
            self.assertEqual(len(model_events), 2)

            first = model_events[0]
            self.assertEqual(first["reasoning_format"], "reasoning_details")
            self.assertFalse(first["reasoning_readable"])
            ref = first["response_message"]["reasoning_details"]
            self.assertEqual(ref["format"], "reasoning_details")
            self.assertFalse(ref["readable"])
            self.assertEqual(ref["stored_in"], first["chat_file"])
            chat_text = (directory / first["chat_file"]).read_text()
            self.assertNotIn(SECRET, chat_text)
            chat = json.loads(chat_text)
            self.assertEqual(chat["reasoning_format"], "reasoning_details")
            self.assertFalse(chat["reasoning_readable"])
            stored_blob = chat["response_message"]["reasoning_details"]
            self.assertIn("x" * 1000, json.dumps(stored_blob))  # verbatim in chat file
            self.assertIn("[REDACTED]", json.dumps(stored_blob))
            serialized = json.dumps(stored_blob, sort_keys=True).encode("utf-8")
            self.assertEqual(ref["sha256"], hashlib.sha256(serialized).hexdigest())
            self.assertEqual(ref["length"], len(serialized))

            second = model_events[1]
            self.assertEqual(second["reasoning_format"], "reasoning_content")
            self.assertTrue(second["reasoning_readable"])
            self.assertTrue(second["response_message"]["reasoning_content"]["readable"])
            self.assertNotIn("I see the blue cube", events_text)
            second_chat = json.loads((directory / second["chat_file"]).read_text())
            self.assertTrue(second_chat["reasoning_readable"])
            self.assertEqual(second_chat["response_message"]["reasoning_content"],
                             "I see the blue cube")

            summary = json.loads((directory / "summary.json").read_text())
            self.assertNotIn("backoff_total_s", summary["cost"])  # absent, not zero

    def test_cost_aggregation_in_summary_with_redacted_and_missing_usage(self):
        def record(attempt, outcome, **extra):
            return {"attempt": attempt, "latency_s": 0.1, "outcome": outcome,
                    "status_code": 200 if outcome == "ok" else None,
                    "error": None, **extra}

        traces = [
            {"attempts": 2, "retry_count": 1,
             "attempt_records": [record(1, "timeout"), record(2, "ok")],
             "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
                       "prompt_tokens_details": {"cached_tokens": 80},
                       "completion_tokens_details": {"reasoning_tokens": 20},
                       "opencode": {"allowance": 0.25,
                                     "tokens": {"input": 100, "output": 50, "reasoning": 20,
                                                "cache": {"read": 80}}}}},
            {"attempts": 3, "retry_count": 2,
             "attempt_records": [record(1, "timeout"), record(2, "transport_error"),
                                 record(3, "http_error")],
             "usage": None},
            {"attempts": 1, "retry_count": 0,
             "attempt_records": [record(1, "ok", backoff_s=1.5)],
             "usage": {"total_tokens": 7, "prompt_tokens": "[REDACTED]"}},
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            for index, extra in enumerate(traces, start=1):
                logger.log_observation(index, _observation_payload(make_observation(index)))
                trace = {"model": "muse-ember-1.1", "frame_id": index,
                         "raw_response": "{}", "parsed_actions": [], "error": None,
                         "response_message": {"role": "assistant", "content": "{}"},
                         "sensor_summary": {"recent_turns": []}, **extra}
                logger.log_model_call(index, trace)
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)

            summary = json.loads((directory / "summary.json").read_text())
            cost = summary["cost"]
            self.assertEqual(cost["model_requests"], 3)
            self.assertEqual(cost["attempts_total"], 6)
            self.assertEqual(cost["attempts_by_outcome"], {
                "ok": 2, "http_error": 1, "timeout": 2,
                "transport_error": 1, "invalid_response": 0})
            self.assertEqual(cost["attempts_ok"], 2)
            self.assertEqual(cost["attempts_http_error"], 1)
            self.assertEqual(cost["attempts_timeout"], 2)
            self.assertEqual(cost["attempts_transport_error"], 1)
            self.assertEqual(cost["attempts_invalid_response"], 0)
            self.assertEqual(cost["attempts_without_usage"], 3)
            self.assertEqual(cost["prompt_tokens"], 100)
            self.assertEqual(cost["completion_tokens"], 50)
            self.assertEqual(cost["total_tokens"], 157)
            self.assertEqual(cost["allowance"], 0.25)
            self.assertEqual(cost["backoff_total_s"], 1.5)  # consumed when present
            self.assertIn("logger-redacted, not provider", cost["usage_redaction_note"])

            markdown = (directory / "summary.md").read_text()
            self.assertIn("## Cost and usage", markdown)
            self.assertIn("Attempts without usage: 3", markdown)
            self.assertIn("Allowance", markdown)
            self.assertIn("[REDACTED] = logger-redacted, not provider-redacted", markdown)
            self.assertIn("Backoff total s (from attempt_records): 1.5", markdown)

            # Issue #33 (T6): cost totals above are unchanged (they roll up
            # from the raw trace), while the preserved breakdowns now read
            # back verbatim from both the event line and the chat artifact.
            expected_usage = {
                "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 80},
                "completion_tokens_details": {"reasoning_tokens": 20},
                "opencode": {"allowance": 0.25,
                             "tokens": {"input": 100, "output": 50, "reasoning": 20,
                                        "cache": {"read": 80}}}}
            events = load_events(directory)
            model_event = next(e for e in events if e["kind"] == "model_request")
            self.assertEqual(model_event["usage"], expected_usage)
            chat = json.loads((directory / model_event["chat_file"]).read_text())
            self.assertEqual(chat["usage"], expected_usage)

    def test_manifest_records_python_pybullet_versions_and_timeout_source(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1").finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1)
            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["python_version"], platform.python_version())
            try:
                from importlib import metadata
                expected_pybullet = metadata.version("pybullet")
            except Exception:
                expected_pybullet = None
            self.assertEqual(manifest["pybullet_version"], expected_pybullet)
            self.assertIn("resolved_at_start", manifest["timeout_policy_snapshot_source"])
            self.assertIn("per_turn_trace", manifest["timeout_policy_snapshot_source"])

    def test_manifest_records_diagnostics_schema_version(self):
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1").finish(
                success=True, outcome_kind="verified_success", wall_seconds=0.1)
            manifest = json.loads((directory / "manifest.json").read_text())
            # Literal 1 on purpose: bumping the schema version is a deliberate
            # change that must come back and update this assertion (see the
            # bump rule in diagnostics.py).
            self.assertEqual(manifest["diagnostics_schema_version"], 1)
            self.assertEqual(manifest["diagnostics_schema_version"], DIAGNOSTICS_SCHEMA_VERSION)

    def test_model_request_event_chat_request_parts_join_saved_images(self):
        observation = make_observation(1)
        trace = {
            "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
            "raw_response": "{}", "parsed_actions": [], "error": None,
            "response_message": {"role": "assistant", "content": "{}"},
            "sensor_summary": {"recent_turns": []},
            "chat_request": {
                "model": "muse-ember-1.1",
                "image_order": ["workspace_camera", "auxiliary_camera_0"],
                "messages": [
                    {"role": "system", "content": "S"},
                    {"role": "user", "content": [
                        {"type": "text", "text": "U"},
                        _image_ref("workspace_camera", observation.frame),
                        _image_ref("auxiliary_camera_0", observation.frame.auxiliary_frames[0]),
                    ]},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(observation))
            logger.log_model_call(1, trace)
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            event = next(e for e in load_events(directory) if e["kind"] == "model_request")
            parts = [p for p in event["chat_request"]["messages"][1]["content"]
                     if p["type"] == "image_url"]
            self.assertEqual(len(parts), 2)
            self.assertEqual({p["view"] for p in parts},
                             {"primary_workspace", "wrist_auxiliary_0"})
            for part in parts:
                saved = directory / part["saved_path"]
                self.assertTrue(saved.is_file(), part["saved_path"])
                self.assertEqual(part["png_sha256"],
                                 hashlib.sha256(saved.read_bytes()).hexdigest())

            # No saved observation -> join fields omitted, never fabricated.
            bare_dir = Path(tempdir) / "bare"
            bare = create_run_logger(bare_dir, task="pick blue", model_id="muse-ember-1.1")
            bare.log_model_call(1, trace)
            bare.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            bare_event = next(e for e in load_events(bare_dir) if e["kind"] == "model_request")
            bare_parts = [p for p in bare_event["chat_request"]["messages"][1]["content"]
                          if p["type"] == "image_url"]
            self.assertEqual(len(bare_parts), 2)
            for part in bare_parts:
                self.assertNotIn("saved_path", part)
                self.assertNotIn("view", part)

    def test_record_action_image_writes_post_action_pngs_and_null_logger_noop(self):
        # Reconciled contract (issue #81): PR #73 semantics (always-appended
        # action_image event, refs payload, per-view image_error, finished
        # guard) with PR #76 naming (primary_workspace/wrist_auxiliary_i)
        # and the post_action_images count.
        frame = SimpleNamespace(
            frame_id=7,
            rgb=np.full((2, 3, 3), 128, dtype=np.uint8),
            auxiliary_frames=(SimpleNamespace(
                frame_id=8, rgb=np.full((2, 3, 3), 64, dtype=np.uint8)),),
        )
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            refs = logger.record_action_image(1, 2, frame)
            self.assertEqual(refs["turn"], 1)
            self.assertEqual(refs["batch_index"], 2)
            self.assertEqual(refs["stage"], "post_action")
            self.assertEqual(refs["frame_id"], 7)
            images = refs["images"]
            self.assertEqual([i["view"] for i in images],
                             ["primary_workspace", "wrist_auxiliary_0"])
            self.assertEqual([i["frame_id"] for i in images], [7, 8])
            self.assertEqual(images[0]["path"],
                             "images/turn-001-batch2-post_action-primary_workspace.png")
            self.assertEqual(images[1]["path"],
                             "images/turn-001-batch2-post_action-wrist_auxiliary_0.png")
            for entry in images:
                saved = directory / entry["path"]
                self.assertEqual(png_size(saved), (3, 2))
                self.assertEqual(entry["sha256"],
                                 hashlib.sha256(saved.read_bytes()).hexdigest())

            # Bare RGB array: primary view only.
            bare_refs = logger.record_action_image(
                2, 1, np.full((2, 3, 3), 7, dtype=np.uint8))
            self.assertEqual([i["view"] for i in bare_refs["images"]], ["primary_workspace"])

            # Failure: per-view image_error entries, never raises; the
            # action_image event is still appended (PR #73 semantics).
            failed = logger.record_action_image(
                1, 3, SimpleNamespace(rgb=None, auxiliary_frames=()))
            self.assertIn("image_error", failed["images"][0])
            self.assertNotIn("path", failed["images"][0])
            self.assertNotIn("sensor_error", failed)
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            events = load_events(directory)
            action_events = [e for e in events if e["kind"] == "action_image"]
            self.assertEqual(len(action_events), 3)
            self.assertEqual(action_events[-1]["batch_index"], 3)
            self.assertIn("image_error", action_events[-1]["images"][0])

            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["post_action_images"], 3)

            # Finished guard (PR #73): no files, no events, {} returned.
            files_before = sorted(p.name for p in (directory / "images").glob("*"))
            self.assertEqual(logger.record_action_image(1, 9, frame), {})
            self.assertEqual(sorted(p.name for p in (directory / "images").glob("*")),
                             files_before)

        self.assertEqual(NullRunLogger().record_action_image(1, 1, frame), {})
        self.assertEqual(NULL_LOGGER.record_action_image(1, 1, frame), {})

    def test_per_object_visibility_fields_surface_in_events_and_sensor_summary(self):
        object_payload = {
            "object_id": "body-5", "color": "blue", "visible_px": 208,
            "source_frame": 1, "bbox_px": [0, 0, 3, 2], "occluded_fraction": 0.25,
        }
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(1, {
                "frame_id": 1, "captured_at": 1.0, "objects": [object_payload],
                "camera": {}, "auxiliary_cameras": [], "views": []})
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {
                    "recent_turns": [],
                    "objects_from_rgbd_segmentation": [
                        {"id": "body-5", "visible_px": 208, "source_frame": 1}]}})
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)

            events = load_events(directory)
            observation_event = next(e for e in events if e["kind"] == "observation")
            self.assertEqual(observation_event["objects"][0]["visible_px"], 208)
            self.assertEqual(observation_event["objects"][0]["source_frame"], 1)
            model_event = next(e for e in events if e["kind"] == "model_request")
            summary_object = model_event["sensor_summary"][
                "objects_from_rgbd_segmentation"][0]
            self.assertEqual(summary_object["visible_px"], 208)
            self.assertEqual(summary_object["source_frame"], 1)
            chat = json.loads((directory / model_event["chat_file"]).read_text())
            self.assertEqual(
                chat["sensor_summary"]["objects_from_rgbd_segmentation"][0]["visible_px"], 208)

    def test_cost_never_seen_token_totals_are_null_not_redacted(self):
        # Issue #89: sanitizer must keep None for never-seen *_tokens totals
        # instead of rendering them "[REDACTED]" in summary.json/md.
        self.assertIsNone(sanitize({"prompt_tokens": None})["prompt_tokens"])
        self.assertIsNone(sanitize({"usage": {"total_tokens": None}})["usage"]["total_tokens"])
        with tempfile.TemporaryDirectory() as tempdir:
            # No model calls at all: every total null, honest in markdown.
            directory = Path(tempdir) / "empty"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            summary = json.loads((directory / "summary.json").read_text())
            cost = summary["cost"]
            self.assertIsNone(cost["prompt_tokens"])
            self.assertIsNone(cost["completion_tokens"])
            self.assertIsNone(cost["total_tokens"])
            self.assertIsNone(cost["allowance"])
            self.assertEqual(cost["attempts_without_usage"], 0)
            self.assertEqual(cost["attempts_total"], 0)
            markdown = (directory / "summary.md").read_text()
            self.assertIn("Tokens prompt/completion/total: None / None / None", markdown)
            self.assertIn("Allowance (sum of opencode.allowance where present): None",
                          markdown)

            # Partial usage: seen total numeric, unseen totals still null.
            partial_dir = Path(tempdir) / "partial"
            partial = create_run_logger(
                partial_dir, task="pick blue", model_id="muse-ember-1.1")
            partial.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "attempt_records": [{"attempt": 1, "latency_s": 0.1, "outcome": "ok",
                                     "status_code": 200, "error": None}],
                "usage": {"prompt_tokens": 10},
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": []}})
            partial.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            pcost = json.loads((partial_dir / "summary.json").read_text())["cost"]
            self.assertEqual(pcost["prompt_tokens"], 10)
            self.assertIsNone(pcost["completion_tokens"])
            self.assertIsNone(pcost["total_tokens"])
            self.assertIsNone(pcost["allowance"])
            self.assertEqual(pcost["attempts_without_usage"], 0)
            self.assertIn("Tokens prompt/completion/total: 10 / None / None",
                          (partial_dir / "summary.md").read_text())

    def test_reasoning_metadata_edges_chat_failure_and_any_key_readable(self):
        # Issue #90 (2): top-level readable is over ALL present keys, while
        # reasoning_format names the first and per-key refs stay per-key.
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {
                    "role": "assistant", "content": "{}",
                    "reasoning_content": {"data": "opaque-blob"},
                    "reasoning_details": [{"type": "reasoning.text", "text": "readable details"}]},
                "sensor_summary": {"recent_turns": []}})
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            event = next(e for e in load_events(directory) if e["kind"] == "model_request")
            self.assertEqual(event["reasoning_format"], "reasoning_content")
            self.assertTrue(event["reasoning_readable"])
            self.assertFalse(event["response_message"]["reasoning_content"]["readable"])
            self.assertTrue(event["response_message"]["reasoning_details"]["readable"])
            chat = json.loads((directory / event["chat_file"]).read_text())
            self.assertTrue(chat["reasoning_readable"])
            self.assertEqual(chat["reasoning_format"], "reasoning_content")

        # Issue #90 (1): chat-build failure -> event keeps payload verbatim
        # and reasoning_present must still be true.
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            blob = "y" * 5000
            trace = {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}",
                                     "reasoning_details": [
                                         {"type": "reasoning.encrypted", "data": blob}]},
                "sensor_summary": {"recent_turns": []}}
            with patch("roboarm.run_logging.session.build_chat_artifact",
                       side_effect=RuntimeError("chat boom")):
                logger.log_model_call(1, trace)
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            event = next(e for e in load_events(directory) if e["kind"] == "model_request")
            self.assertIsNone(event["chat_file"])
            self.assertTrue(event["reasoning_present"])
            self.assertEqual(event["reasoning_format"], "reasoning_details")
            self.assertFalse(event["reasoning_readable"])
            stored = event["response_message"]["reasoning_details"]
            self.assertIsInstance(stored, list)  # verbatim, not a ref
            self.assertIn("y" * 1000, json.dumps(stored))

    def test_backoff_source_labels_and_backoff_s_after_precedence(self):
        # Issue #91: source labels follow the data actually consumed;
        # backoff_s_after (intent-trace PR #71 spelling) beats backoff_s.
        def record(attempt, outcome, **extra):
            return {"attempt": attempt, "latency_s": 0.1, "outcome": outcome,
                    "status_code": 200 if outcome == "ok" else None, "error": None, **extra}

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            # Call 1: both spellings on the record -> backoff_s_after wins.
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 2, "retry_count": 1,
                "attempt_records": [record(1, "timeout", backoff_s_after=2.0, backoff_s=9.0),
                                    record(2, "ok")],
                "usage": {"total_tokens": 3},
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": []}})
            # Call 2: records carry no backoff -> trace-level fallback.
            logger.log_model_call(2, {
                "model": "muse-ember-1.1", "frame_id": 2, "attempts": 2, "retry_count": 1,
                "attempt_records": [record(1, "timeout"), record(2, "ok")],
                "backoff_s": 3.25,
                "usage": {"total_tokens": 3},
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": []}})
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["cost"]["backoff_total_s"], 5.25)
            self.assertEqual(summary["cost"]["backoff_source"], "mixed")
            markdown = (directory / "summary.md").read_text()
            self.assertIn("Backoff total s (from attempt_records and trace): 5.25", markdown)
            self.assertNotIn("(from attempt_records):", markdown)

            # Trace-only run labels "trace" (reviewer probe from #91).
            trace_dir = Path(tempdir) / "trace-only"
            trace_logger = create_run_logger(
                trace_dir, task="pick blue", model_id="muse-ember-1.1")
            trace_logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 2, "retry_count": 1,
                "attempt_records": [record(1, "timeout"), record(2, "ok")],
                "backoff_s": 3.25, "usage": {"total_tokens": 3},
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": []}})
            trace_logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            tcost = json.loads((trace_dir / "summary.json").read_text())["cost"]
            self.assertEqual(tcost["backoff_total_s"], 3.25)
            self.assertEqual(tcost["backoff_source"], "trace")
            self.assertIn("Backoff total s (from trace): 3.25",
                          (trace_dir / "summary.md").read_text())

    def test_chat_request_join_sha_miss_multicall_and_failed_view(self):
        # Issue #92: sha present but unmatched -> no positional guess;
        # failed-save refs never write null join fields; multi-call same
        # turn joins by sha (reversed part order still attributes right).
        observation = make_observation(1)
        primary_ref = _image_ref("workspace_camera", observation.frame)
        wrist_ref = _image_ref("auxiliary_camera_0", observation.frame.auxiliary_frames[0])

        def trace_with(parts, frame_id=1):
            return {
                "model": "muse-ember-1.1", "frame_id": frame_id, "attempts": 1,
                "retry_count": 0, "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": []},
                "chat_request": {"model": "muse-ember-1.1", "messages": [
                    {"role": "system", "content": "S"},
                    {"role": "user", "content": [{"type": "text", "text": "U"}, *parts]},
                ]},
            }

        def image_parts(event):
            return [p for p in event["chat_request"]["messages"][1]["content"]
                    if p["type"] == "image_url"]

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(1, _observation_payload(observation))
            # Call 1 (turn 1): parts reversed, correct shas -> sha join wins.
            logger.log_model_call(1, trace_with([dict(wrist_ref), dict(primary_ref)]))
            # Call 2 (same turn/frame): synthetic unmatched shas -> omitted.
            miss_a = dict(primary_ref, png_sha256="0" * 64)
            miss_b = dict(wrist_ref, png_sha256="1" * 64)
            logger.log_model_call(1, trace_with([miss_a, miss_b]))
            logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            events = [e for e in load_events(directory) if e["kind"] == "model_request"]
            self.assertEqual(len(events), 2)
            first_parts = image_parts(events[0])
            self.assertEqual([p["view"] for p in first_parts],
                             ["wrist_auxiliary_0", "primary_workspace"])
            for part in first_parts:
                self.assertTrue((directory / part["saved_path"]).is_file())
            for part in image_parts(events[1]):
                self.assertNotIn("saved_path", part)
                self.assertNotIn("view", part)

            # Failed wrist save + legacy sha-less parts: positional only for
            # sha-less parts; failed view writes no null saved_path.
            failed_dir = Path(tempdir) / "failed"
            failed_logger = create_run_logger(
                failed_dir, task="pick blue", model_id="muse-ember-1.1")
            payload = _observation_payload(make_observation(1))
            payload["views"][1]["rgb"] = None
            failed_logger.log_observation(1, payload)
            legacy = [{"type": "image_url", "image_order": "workspace_camera"},
                      {"type": "image_url", "image_order": "auxiliary_camera_0"}]
            failed_logger.log_model_call(1, trace_with(legacy))
            failed_logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
            event = next(e for e in load_events(failed_dir) if e["kind"] == "model_request")
            parts = image_parts(event)
            self.assertIn("primary_workspace", parts[0].get("saved_path", ""))
            self.assertNotIn("saved_path", parts[1])
            for part in parts:
                for field in ("saved_path", "view", "width_px", "height_px",
                              "png_byte_length"):
                    if field in part:
                        self.assertIsNotNone(part[field], (field, part))

    def test_provenance_tags_measured_commanded_and_inferred_fields(self):
        # XR-Harness delta #1: every tagged container carries one
        # `provenance` mapping (dotted path -> measured/commanded/
        # inferred) plus provenance_schema_version; per-field classes:
        # perceived estimates + computed grasp_z = inferred, GT +
        # oracle/execution outcomes = measured, actions = commanded.
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(
                1, _observation_payload(make_observation(1)),
                diagnostic={"commanded": {"action": {"kind": "move", "x_cm": 1.0},
                                          "move_target": {"workspace_cm": [1.0, 2.0]}},
                            "objects": [{"object_id": "blue-cube"}],
                            "held_offset": None,
                            "fingertips": [{"link": 9, "tip_z_above_table_cm": 1.0}]})
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [asdict(Action("move", 1, 2, 3))],
                "error": None, "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": [], "camera": {"width_px": 3},
                                   "objects_from_rgbd_segmentation": [{
                    "id": "body-5", "x_cm": 20.0, "height_cm": 5.0, "grasp_z_cm": 5.6,
                    "width_cm": 5.0, "confidence": 0.9, "source_frame": "primary"}]}})
            logger.log_action_result(1, Action("move", 1, 2, 3), ActionResult(True, "accepted"))
            ver = PlacementVerification(True, True, True, True, True, 0.5, "placement verified")
            logger.log_verification(2, Action("done", object_id="body-5", goal_xy_cm=(54, 8)), ver)
            logger.finish(success=True, outcome_kind="verified_success",
                          verification=ver, wall_seconds=0.1)

            events = load_events(directory)
            for event in events:  # strict JSON survives the new fields
                json.dumps(event, allow_nan=False)
            observation = next(e for e in events if e["kind"] == "observation")
            self.assertEqual(observation["provenance_schema_version"], 1)
            self.assertEqual(observation["provenance"]["objects[].height_cm"], "inferred")
            self.assertEqual(observation["provenance"]["objects[].x_cm"], "inferred")
            self.assertEqual(observation["provenance"]["camera"], "measured")
            # Per-section dotted GT paths (#247): the GT `commanded`
            # section (issued-action copy) is commanded, never measured;
            # the None-valued held_offset section carries no tag (#249).
            self.assertEqual(
                observation["provenance"]["diagnostic_ground_truth.commanded"], "commanded")
            self.assertEqual(
                observation["provenance"]["diagnostic_ground_truth.objects"], "measured")
            gt = observation["diagnostic_ground_truth"]
            self.assertTrue(gt["not_model_visible"])
            self.assertEqual(gt["provenance"]["commanded"], "commanded")
            self.assertEqual(gt["provenance"]["objects"], "measured")
            self.assertEqual(gt["provenance"]["fingertips"], "measured")
            self.assertNotIn("held_offset", gt["provenance"])
            self.assertEqual(gt["provenance_schema_version"], 1)

            model_event = next(e for e in events if e["kind"] == "model_request")
            chat = json.loads((directory / model_event["chat_file"]).read_text())
            json.dumps(chat, allow_nan=False)
            prefix = "sensor_summary.objects_from_rgbd_segmentation[]"
            self.assertEqual(chat["provenance"][f"{prefix}.height_cm"], "inferred")
            # grasp_z_cm is computed from the inferred height: inferred,
            # never a measured top.
            self.assertEqual(chat["provenance"][f"{prefix}.grasp_z_cm"], "inferred")
            self.assertEqual(chat["provenance"]["parsed_actions"], "commanded")
            self.assertEqual(chat["provenance"]["sensor_summary.camera"], "measured")
            self.assertEqual(chat["provenance_schema_version"], 1)
            self.assertEqual(model_event["provenance"]["parsed_actions"], "commanded")

            action_event = next(e for e in events if e["kind"] == "action_result")
            self.assertEqual(action_event["provenance"]["action"], "commanded")
            self.assertEqual(action_event["provenance"]["accepted"], "measured")
            verification_event = next(e for e in events if e["kind"] == "verification")
            self.assertEqual(verification_event["provenance"]["action"], "commanded")
            self.assertEqual(verification_event["provenance"]["verification"], "measured")
            self.assertEqual(verification_event["provenance"]["distance_cm"], "measured")

            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["provenance_schema_version"], 1)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["provenance"]["verification"], "measured")
            self.assertEqual(summary["provenance"]["final_distance_cm"], "measured")
            markdown = (directory / "summary.md").read_text()
            self.assertIn("measured", markdown)
            self.assertIn("commanded", markdown)
            self.assertIn("inferred", markdown)
            self.assertIn("estimate_as_fact", markdown)

            # A non-finite perceived value still strict-JSON dumps (the
            # sanitizer marker path) with the provenance tag intact.
            nan_dir = Path(tempdir) / "nan"
            nan_logger = create_run_logger(nan_dir, task="pick blue", model_id="muse-ember-1.1")
            nan_logger.log_observation(1, {
                "frame_id": 1, "captured_at": 1.0, "camera": {}, "views": [],
                "objects": [{"object_id": "body-5", "height_cm": float("nan"),
                             "confidence": 0.5, "source_frame": "primary"}]})
            nan_logger.finish(success=False, outcome_kind="terminal_error", wall_seconds=0.1)
            for line in (nan_dir / "events.jsonl").read_text().splitlines():
                json.dumps(json.loads(line), allow_nan=False)

    def test_estimate_as_fact_done_claim_contradicted_by_oracle(self):
        # A `done` claim the physics oracle contradicts is the narrow
        # fact-claiming case: claimed goal stays commanded, verdict
        # measured, exactly one warning per turn (verification +
        # rejection of the same claim dedupe).
        done = Action("done", object_id="body-5", goal_xy_cm=(54, 8))
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_verification(1, done, PlacementVerification(
                False, False, False, True, True, 12.5, "placement failed: at target"))
            logger.log_rejection(1, done, "completion claim rejected: placement failed: at target")
            logger.finish(success=False, outcome_kind="max_turns_exhausted", wall_seconds=0.1)
            events = load_events(directory)
            warnings = [e for e in events if e["kind"] == "estimate_as_fact"]
            self.assertEqual(len(warnings), 1)
            warning = warnings[0]
            self.assertEqual(warning["check"], "done_claim_contradicted")
            self.assertEqual(warning["claimed_object_id"], "body-5")
            self.assertEqual(list(warning["claimed_goal_xy_cm"]), [54, 8])
            self.assertEqual(warning["verification_distance_cm"], 12.5)
            self.assertFalse(warning["verification_success"])
            self.assertEqual(warning["provenance"]["claimed_goal_xy_cm"], "commanded")
            self.assertEqual(warning["provenance"]["verification_distance_cm"], "measured")
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["counts"]["estimate_as_fact_events"], 1)
            self.assertIn("Estimate-as-fact warnings",
                          (directory / "summary.md").read_text())

            # Rejection-only contradiction (wrong goal, rejected before
            # verification) fires the same single warning; a confirmed
            # done claim and a rejected move never fire.
            other = Path(tempdir) / "rejected"
            other_logger = create_run_logger(other, task="pick blue", model_id="muse-ember-1.1")
            other_logger.log_rejection(1, done, "completion claim named a goal outside tolerance")
            other_logger.log_rejection(2, Action("move", 0, 0, 0), "move rejected by guard")
            other_logger.log_verification(3, done, PlacementVerification(
                True, True, True, True, True, 0.0, "placement verified"))
            other_logger.finish(success=False, outcome_kind="max_turns_exhausted", wall_seconds=0.1)
            other_warnings = [e for e in load_events(other) if e["kind"] == "estimate_as_fact"]
            self.assertEqual(len(other_warnings), 1)
            self.assertEqual(other_warnings[0]["check"], "done_claim_contradicted")
            self.assertIn("outside tolerance", other_warnings[0]["reason"])

            # #248: the dedupe guard is order-independent -- rejection
            # before verification, and repeated verifications in one
            # turn, each still fire exactly one warning for that turn.
            reverse = Path(tempdir) / "reverse"
            reverse_logger = create_run_logger(reverse, task="pick blue", model_id="muse-ember-1.1")
            failed = PlacementVerification(
                False, False, False, True, True, 9.0, "placement failed: at target")
            reverse_logger.log_rejection(1, done, "completion claim rejected: placement failed")
            reverse_logger.log_verification(1, done, failed)
            reverse_logger.log_verification(2, done, failed)
            reverse_logger.log_verification(2, done, failed)
            reverse_logger.log_rejection(2, done, "completion claim rejected: placement failed")
            reverse_logger.finish(success=False, outcome_kind="max_turns_exhausted", wall_seconds=0.1)
            reverse_warnings = [e for e in load_events(reverse) if e["kind"] == "estimate_as_fact"]
            self.assertEqual([e["turn"] for e in reverse_warnings], [1, 2])

    def test_estimate_as_fact_unattributed_height_width_only(self):
        # Perceived height/width with neither confidence nor a source
        # locator fires once per object; the attributed intent-summary
        # shape (confidence + source_frame, incl. grasp_z_cm) never does.
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.log_observation(1, {
                "frame_id": 1, "captured_at": 1.0, "camera": {}, "views": [],
                "objects": [{"object_id": "body-5", "height_cm": 5.0, "width_cm": 4.0}]})
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": [], "objects_from_rgbd_segmentation": [{
                    "id": "body-5", "height_cm": 5.0, "grasp_z_cm": 5.6,
                    "confidence": 0.9, "source_frame": "primary"}]}})
            logger.finish(success=False, outcome_kind="terminal_error", wall_seconds=0.1)
            warnings = [e for e in load_events(directory) if e["kind"] == "estimate_as_fact"]
            self.assertEqual(len(warnings), 1)
            self.assertEqual(warnings[0]["check"], "unattributed_estimate")
            self.assertEqual(warnings[0]["context"], "observation.objects")
            self.assertEqual(warnings[0]["object_id"], "body-5")
            self.assertEqual(warnings[0]["fields"], ["height_cm", "width_cm"])
            self.assertEqual(warnings[0]["missing"],
                             ["confidence", "source_frame/detector/source"])
            self.assertEqual(warnings[0]["provenance"]["fields"], "inferred")

    def test_provenance_presence_semantics_and_writer_owned_mapping(self):
        # #249: EVERY event kind carries both keys (empty mapping when
        # nothing is taggable); None/empty-valued fields are not tagged;
        # manifest carries the version stamp only. #250: caller-supplied
        # provenance is replaced (writer-owned), never merged, and an
        # empty-string source_frame attributes nothing.
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            logger = create_run_logger(directory, task="pick blue", model_id="muse-ember-1.1")
            logger.record_post_action_image_failure(1, 1, RuntimeError("capture broke"))
            logger.log_observation(1, {
                "frame_id": 1, "captured_at": 1.0, "camera": {}, "views": [],
                "objects": [{"object_id": "body-5", "height_cm": 5.0,
                             "source_frame": "", "confidence": None}]})
            logger.log_model_call(1, {
                "model": "muse-ember-1.1", "frame_id": 1, "attempts": 1, "retry_count": 0,
                "raw_response": "{}", "parsed_actions": [], "error": None,
                "provenance": {"parsed_actions": "measured", "bogus": "measured"},
                "response_message": {"role": "assistant", "content": "{}"},
                "sensor_summary": {"recent_turns": [], "objects_from_rgbd_segmentation": [{
                    "id": "body-5", "height_cm": 5.0, "confidence": 0.9,
                    "source_frame": "primary"}]}})
            logger.log_action_result(1, Action("move", 1, 2, 3), ActionResult(True, ""))
            logger.finish(success=False, outcome_kind="terminal_error",
                          error=RuntimeError("boom"), wall_seconds=0.1)

            events = load_events(directory)
            for event in events:  # presence on every kind, incl. untaggable
                self.assertIn("provenance", event, event["kind"])
                self.assertEqual(event["provenance_schema_version"], 1, event["kind"])
            start = next(e for e in events if e["kind"] == "episode_start")
            self.assertEqual(start["provenance"], {})
            failure = next(e for e in events if e["kind"] == "post_action_image_failed")
            self.assertEqual(failure["provenance"], {})
            # Empty-list parsed_actions is not tagged commanded, and the
            # caller-supplied bogus/measured mapping did not survive.
            model_event = next(e for e in events if e["kind"] == "model_request")
            self.assertNotIn("parsed_actions", model_event["provenance"])
            self.assertNotIn("bogus", model_event["provenance"])
            # None/empty execution fields carry no measured tag.
            action_event = next(e for e in events if e["kind"] == "action_result")
            self.assertEqual(action_event["provenance"]["action"], "commanded")
            self.assertEqual(action_event["provenance"]["accepted"], "measured")
            self.assertNotIn("detail", action_event["provenance"])
            self.assertNotIn("simulation_s", action_event["provenance"])
            # Terminal-error summary: verification/final_distance are
            # None, so the summary-level mapping is empty (keys stamped).
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["provenance"], {})
            self.assertEqual(summary["provenance_schema_version"], 1)
            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["provenance_schema_version"], 1)
            self.assertNotIn("provenance", manifest)  # version-only stamp
            # Empty-string source_frame + None confidence: unattributed.
            warnings = [e for e in events if e["kind"] == "estimate_as_fact"]
            self.assertEqual(len(warnings), 1)
            self.assertEqual(warnings[0]["check"], "unattributed_estimate")
            self.assertEqual(warnings[0]["context"], "observation.objects")

    def test_legacy_artifacts_without_provenance_still_load(self):
        # Pre-provenance artifacts carry neither key and must load
        # unchanged; parity fixtures (untouched by this change) load too.
        # Structural back-compat only: no in-repo reader consumes
        # `provenance`, so this proves additive-ness, not a reader path.
        legacy_event = {"event_index": 0, "kind": "observation", "turn": 1,
                        "objects": [{"height_cm": 5.0}]}
        legacy_chat = {"turn": 1, "parsed_actions": [], "sensor_summary": None}
        with tempfile.TemporaryDirectory() as tempdir:
            events_path = Path(tempdir) / "events.jsonl"
            events_path.write_text(json.dumps(legacy_event) + "\n", encoding="utf-8")
            loaded = [json.loads(line) for line in events_path.read_text().splitlines()]
            self.assertEqual(loaded, [legacy_event])
            self.assertNotIn("provenance", loaded[0])
            self.assertEqual(json.loads(json.dumps(legacy_chat)), legacy_chat)
        fixtures = sorted((Path(__file__).parent / "fixtures" / "parity").glob("*.json"))
        self.assertGreaterEqual(len(fixtures), 21)
        for fixture in fixtures:
            trace = json.loads(fixture.read_text(encoding="utf-8"))
            self.assertIn("actions", trace)
            self.assertNotIn("provenance", trace)

    def test_real_sim_wrist_and_primary_pngs_are_320x240(self):
        from roboarm.sim import TableSim

        sim = TableSim(gui=False)
        try:
            frame = sim.capture()
            self.assertEqual(frame.rgb.shape, (240, 320, 3))
            self.assertEqual(frame.auxiliary_frames[0].rgb.shape, (240, 320, 3))
            with tempfile.TemporaryDirectory() as tempdir:
                directory = Path(tempdir) / "run"
                logger = create_run_logger(directory, task="real sim", model_id="muse-ember-1.1")
                result = logger.log_observation(1, _observation_payload(Observation(frame, ())))
                self.assertEqual(len(result["images"]), 2)
                for entry in result["images"]:
                    self.assertEqual(png_size(directory / entry["path"]), (320, 240))
                logger.finish(success=True, outcome_kind="verified_success", wall_seconds=0.1)
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
