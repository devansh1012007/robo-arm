"""Wave 3 control-loop hardening regression tests (harness, intent, perception, settings)."""
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.harness import _capture_diagnostic_ground_truth, run_episode
from roboarm.intent import (
    InvalidModelActionError,
    _extract_choice_message,
    _http_error_body_text,
    choose_actions,
)
from roboarm.perception import _estimates_from_frame
from roboarm import settings
from roboarm.settings import load_local_env
from roboarm.types import Action, ActionResult, CameraFrame, CameraInfo, ObjectEstimate, Observation


def _fake_camera(
    width: int = 8,
    height: int = 8,
    *,
    view_matrix=None,
    projection_matrix=None,
    near_m: float = 0.05,
    far_m: float = 2.0,
    segmentation_scheme: str = "coded_handle",
    instance_colors=None,
) -> CameraInfo:
    if view_matrix is None:
        view_matrix = tuple(np.eye(4, dtype=np.float64).flatten(order="F"))
    if projection_matrix is None:
        projection_matrix = tuple(np.eye(4, dtype=np.float64).flatten(order="F"))
    return CameraInfo(
        width=width,
        height=height,
        near_m=near_m,
        far_m=far_m,
        fov_deg=60.0,
        eye_m=(0.0, 0.0, 1.0),
        target_m=(0.0, 0.0, 0.0),
        view_matrix=view_matrix,
        projection_matrix=projection_matrix,
        table_z_m=TABLE_Z_M,
        workspace_origin_m=WORKSPACE_ORIGIN_M,
        segmentation_scheme=segmentation_scheme,
        instance_colors=instance_colors if instance_colors is not None else ((7, "blue"),),
    )


def _fake_observation() -> Observation:
    cam = _fake_camera()
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    depth = np.full((8, 8), 0.5, dtype=np.float32)
    seg = np.full((8, 8), -1, dtype=np.int32)
    frame = CameraFrame(frame_id=1, captured_at=1.0, rgb=rgb, depth_m=depth, segmentation_ids=seg, camera=cam)
    obj = ObjectEstimate(
        object_id="body-7",
        color="blue",
        x_cm=10.0,
        y_cm=10.0,
        height_cm=5.0,
        width_cm=4.0,
        confidence=1.0,
        depth_valid=True,
        segmentation_id=7,
        visible_px=64,
        source_frame="primary",
    )
    return Observation(frame=frame, objects=(obj,))


class _FakeResponse:
    def __init__(self, body_bytes: bytes, status: int = 200):
        self._body = body_bytes
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakePyBullet:
    def getLinkState(self, robot, link, computeForwardKinematics=True, physicsClientId=None):
        # Position in world metres matching custom origin offset.
        return ((0, 0, 0), (0, 0, 0, 1), (0, 0, 0), (0, 0, 0, 1), (1.10, 0.25, TABLE_Z_M + 0.10), (0, 0, 0, 1))

    def getEulerFromQuaternion(self, orn, physicsClientId=None):
        return (0.0, 0.0, 0.0)

    def getAABB(self, body_id, link=-1, physicsClientId=None):
        return ((1.05, 0.20, TABLE_Z_M), (1.15, 0.30, TABLE_Z_M + 0.05))

    def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
        return ((1.10, 0.25, TABLE_Z_M + 0.025), (0.0, 0.0, 0.0, 1.0))

    def getJointState(self, robot, link, physicsClientId=None):
        return (0.04, 0.0, (0,) * 6, 0.0)

    def getContactPoints(self, bodyA=None, physicsClientId=None):
        return ((0, 0, 1, 9, -1, (1.10, 0.25, TABLE_Z_M + 0.05), (1.10, 0.25, TABLE_Z_M + 0.05), (0, 0, 1), 0.0),)


class HarnessHardeningTests(unittest.TestCase):
    def test_diagnostic_ground_truth_uses_sim_workspace_origin(self):
        custom_origin = (1.0, 0.2)
        sim = SimpleNamespace(
            p=_FakePyBullet(),
            robot=0,
            client=0,
            table_z=TABLE_Z_M,
            workspace_origin_m=custom_origin,
            ee_link=11,
            gripper_joints=[9, 10],
            objects=[SimpleNamespace(object_id="cube_blue", color="blue", body_id=1, height_cm=5.0)],
            held=None,
        )
        gt = _capture_diagnostic_ground_truth(sim, Action("move", 10.0, 5.0, 12.0))
        self.assertEqual(gt["commanded"]["move_target"]["ee_target_world_m"], [1.10, 0.25, TABLE_Z_M + 0.10])
        self.assertEqual(gt["end_effector"]["workspace_cm"], [10.0, 5.0])
        self.assertEqual(gt["end_effector"]["position_error_vs_commanded_cm"], 0.0)
        obj_gt = gt["objects"][0]
        self.assertEqual(obj_gt["workspace_cm"], [10.0, 5.0])
        self.assertEqual(obj_gt["aabb"]["min_workspace_cm"], [5.0, 0.0])
        self.assertEqual(obj_gt["aabb"]["max_workspace_cm"], [15.0, 10.0])
        self.assertEqual(gt["fingertips"][0]["lowest_point"]["workspace_cm"], [5.0, 0.0])
        self.assertEqual(gt["contact_points"][0]["workspace_cm"], [10.0, 5.0])

    def test_diagnostic_ground_truth_falls_back_when_origin_is_none(self):
        sim = SimpleNamespace(
            p=_FakePyBullet(),
            robot=0,
            client=0,
            table_z=TABLE_Z_M,
            workspace_origin_m=None,
            ee_link=11,
            gripper_joints=[9],
            objects=[],
            held=None,
        )
        gt = _capture_diagnostic_ground_truth(sim, None)
        expected_x = round((1.10 - WORKSPACE_ORIGIN_M[0]) * 100, 3)
        expected_y = round((0.25 - WORKSPACE_ORIGIN_M[1]) * 100, 3)
        self.assertEqual(gt["end_effector"]["workspace_cm"], [expected_x, expected_y])

    def test_history_feedback_flags_invalid_depth_and_source_frame(self):
        captured_histories = []

        class _FakeSim:
            backend = "pybullet"
            physics_engine = "bullet"
            objects = [SimpleNamespace(object_id="cube_blue", body_id=7)]

            def capture(self):
                return SimpleNamespace(frame_id=1)

            def execute(self, action):
                return ActionResult(False, "blocked")

            def close(self):
                pass

        invalid_obs = Observation(
            frame=SimpleNamespace(frame_id=1),
            objects=(
                ObjectEstimate(
                    object_id="body-7",
                    color="blue",
                    x_cm=0.0,
                    y_cm=0.0,
                    height_cm=0.0,
                    width_cm=0.0,
                    confidence=0.0,
                    depth_valid=False,
                    segmentation_id=7,
                    visible_px=0,
                    source_frame="wrist",
                ),
            ),
        )

        def fake_choose(task, observation, history, **kwargs):
            captured_histories.append(list(history))
            return (Action("move", 10.0, 10.0, 10.0),)

        with patch("roboarm.harness.perceive", return_value=invalid_obs), \
             patch("roboarm.harness.choose_actions", side_effect=fake_choose):
            with self.assertRaises(RuntimeError):
                run_episode(
                    "test task",
                    max_turns=2,
                    sim_factory=lambda scene, gui=False: _FakeSim(),
                )
        self.assertGreaterEqual(len(captured_histories), 2)
        feedback = captured_histories[1][0]
        self.assertIn("depth_valid=false", feedback)
        self.assertIn("src=wrist", feedback)


class IntentHardeningTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # Shield every test from ambient ROBOARM_MODEL_* values (shell env or CWD .env).
        policy_vars = (
            settings.MODEL_REQUEST_TIMEOUT_ENV,
            settings.MODEL_REQUEST_MAX_ATTEMPTS_ENV,
            settings.MODEL_REQUEST_BACKOFF_BASE_ENV,
            settings.MODEL_REQUEST_BACKOFF_MAX_ENV,
        )
        patcher = patch.dict(os.environ, {name: "" for name in policy_vars})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_extract_choice_message_supports_text_block_lists(self):
        body = {
            "choices": [{
                "message": {
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "text", "text": '{"kind":"gripper",'},
                        {"type": "text", "text": '"state":"open"}'},
                    ]
                }
            }]
        }
        _, _, content = _extract_choice_message(body)
        self.assertEqual(content, '{"kind":"gripper","state":"open"}')

    def test_extract_choice_message_rejects_list_without_text_blocks(self):
        for bad_content in (
            [],
            [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
            [{"type": "text", "text": 123}],
        ):
            with self.subTest(content=bad_content):
                with self.assertRaisesRegex(ValueError, "no usable text blocks"):
                    _extract_choice_message({"choices": [{"message": {"content": bad_content}}]})

    def test_nonfinite_envelope_sanitized_and_nonfinite_action_rejected(self):
        obs = _fake_observation()
        raw_env = b'{"choices":[{"message":{"content":"{\\"kind\\":\\"gripper\\",\\"state\\":\\"open\\"}"}}],"usage":{"x":NaN}}'
        traces = []
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret-123456"}, clear=False), \
             patch("roboarm.intent.urllib.request.urlopen", return_value=_FakeResponse(raw_env)):
            actions = choose_actions("test", obs, on_request=traces.append, max_request_attempts=1)
        self.assertEqual(actions[0], Action("gripper", state="open"))
        self.assertEqual(traces[0]["usage"]["x"], "NaN")
        json.dumps(traces[0]["usage"], allow_nan=False)

        raw_action = b'{"choices":[{"message":{"content":"{\\"kind\\":\\"move\\",\\"x_cm\\":NaN,\\"y_cm\\":1,\\"z_cm\\":2}"}}]}'
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret-123456"}, clear=False), \
             patch("roboarm.intent.urllib.request.urlopen", return_value=_FakeResponse(raw_action)):
            with self.assertRaises(InvalidModelActionError) as ctx:
                choose_actions("test", obs, max_request_attempts=1)
        self.assertIn("non-standard JSON constant", str(ctx.exception))

    def test_request_trace_sanitizes_usage_message_and_raw_response(self):
        obs = _fake_observation()
        raw_bytes = (
            b'{"choices":[{"message":{"content":"{\\"kind\\":\\"gripper\\",\\"state\\":\\"open\\"}",'
            b'"score":NaN}}],"usage":{"total_tokens":10,"ratio":Infinity}}'
        )
        traces = []
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret-123456"}, clear=False), \
             patch("roboarm.intent.urllib.request.urlopen", return_value=_FakeResponse(raw_bytes)):
            actions = choose_actions("test", obs, on_request=traces.append, max_request_attempts=1)
        self.assertEqual(actions[0], Action("gripper", state="open"))
        trace = traces[0]
        self.assertEqual(trace["usage"]["ratio"], "Infinity")
        self.assertEqual(trace["response_message"]["score"], "NaN")
        json.dumps(trace["usage"], allow_nan=False)
        json.dumps(trace["response_message"], allow_nan=False)

    def test_http_error_body_and_transport_error_are_redacted(self):
        secret = "sk-supersecretkey987654321"
        err = urllib.error.HTTPError(
            url="https://example.com/v1/chat/completions",
            code=500,
            msg=f"Bearer {secret}",
            hdrs={},
            fp=io.BytesIO(f"Authorization: Bearer {secret}".encode("utf-8")),
        )
        body_text = _http_error_body_text(err)
        self.assertNotIn(secret, body_text)
        self.assertIn("[REDACTED]", body_text)

        obs = _fake_observation()
        traces = []
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}, clear=False), \
             patch("roboarm.intent.urllib.request.urlopen", side_effect=urllib.error.URLError(f"Bearer {secret}")):
            with self.assertRaises(RuntimeError) as ctx:
                choose_actions("test", obs, on_request=traces.append, max_request_attempts=1, sleep=lambda _: None)
        self.assertNotIn(secret, str(ctx.exception))
        self.assertNotIn(secret, traces[0]["error"])
        self.assertIn("[REDACTED]", str(ctx.exception))
        self.assertIn("[REDACTED]", traces[0]["error"])

    def test_http_408_is_retried(self):
        obs = _fake_observation()
        err_408 = urllib.error.HTTPError(
            url="https://example.com/v1/chat/completions",
            code=408,
            msg="Request Timeout",
            hdrs={},
            fp=io.BytesIO(b"timeout"),
        )
        ok_raw = json.dumps({
            "choices": [{"message": {"content": '{"kind":"gripper","state":"open"}'}}]
        }).encode("utf-8")
        sleeps = []
        traces = []
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret-123456"}, clear=False), \
             patch("roboarm.intent.urllib.request.urlopen", side_effect=[err_408, _FakeResponse(ok_raw)]):
            actions = choose_actions(
                "test", obs, on_request=traces.append, max_request_attempts=3, sleep=sleeps.append
            )
        self.assertEqual(actions[0], Action("gripper", state="open"))
        self.assertEqual(traces[0]["attempts"], 2)
        self.assertEqual(traces[0]["retry_count"], 1)
        self.assertEqual(len(sleeps), 1)


class PerceptionHardeningTests(unittest.TestCase):
    def test_non_integer_segmentation_ids_raises_value_error(self):
        cam = _fake_camera()
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.full((8, 8), 0.5, dtype=np.float32)
        seg = np.full((8, 8), np.nan, dtype=np.float32)
        frame = CameraFrame(frame_id=1, captured_at=1.0, rgb=rgb, depth_m=depth, segmentation_ids=seg, camera=cam)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            _estimates_from_frame(frame, "primary")

    def test_singular_projection_view_matrix_raises_value_error(self):
        zeros = (0.0,) * 16
        cam = _fake_camera(view_matrix=zeros, projection_matrix=zeros)
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.full((8, 8), 0.5, dtype=np.float32)
        seg = np.full((8, 8), 7, dtype=np.int32)
        frame = CameraFrame(frame_id=1, captured_at=1.0, rgb=rgb, depth_m=depth, segmentation_ids=seg, camera=cam)
        with self.assertRaisesRegex(ValueError, "singular"):
            _estimates_from_frame(frame, "primary")

    def test_zero_homogeneous_w_is_excluded_from_valid_points(self):
        # Diagonal inverse with w row = 0 produces w == 0 everywhere without raising.
        view = np.eye(4, dtype=np.float64)
        proj = np.eye(4, dtype=np.float64)
        # Swap/set projective row so inv(proj @ view) has 0 in w-output for zbuf planes?
        # Simpler: put an invertible matrix whose bottom row is [0, 0, 0, 1] and
        # check patched np.linalg.inv returning w=0 row produces zero valid_px safely.
        cam = _fake_camera(view_matrix=tuple(view.flatten(order="F")), projection_matrix=tuple(proj.flatten(order="F")))
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.full((8, 8), 0.5, dtype=np.float32)
        seg = np.full((8, 8), 7, dtype=np.int32)
        frame = CameraFrame(frame_id=1, captured_at=1.0, rgb=rgb, depth_m=depth, segmentation_ids=seg, camera=cam)
        zero_w_inv = np.diag([1.0, 1.0, 1.0, 0.0])
        with patch("roboarm.perception.np.linalg.inv", return_value=zero_w_inv):
            estimates = _estimates_from_frame(frame, "primary")
        self.assertIn(7, estimates)
        self.assertFalse(estimates[7].depth_valid)
        self.assertEqual(estimates[7].visible_px, 0)


class SettingsHardeningTests(unittest.TestCase):
    def test_load_local_env_strips_only_matching_outer_quotes_and_reads_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "TEST_MATCH_DQ=\"hello world\"\n"
                "TEST_MATCH_SQ='single'\n"
                "TEST_MISMATCH=\"abc'\n"
                "TEST_SINGLE_QUOTE=\"\n"
                "TEST_UTF8='café'\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                load_local_env(env_file)
                self.assertEqual(os.environ["TEST_MATCH_DQ"], "hello world")
                self.assertEqual(os.environ["TEST_MATCH_SQ"], "single")
                self.assertEqual(os.environ["TEST_MISMATCH"], "\"abc'")
                self.assertEqual(os.environ["TEST_SINGLE_QUOTE"], '"')
                self.assertEqual(os.environ["TEST_UTF8"], "café")


if __name__ == "__main__":
    unittest.main()
