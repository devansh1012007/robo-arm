"""Regression tests for the 2027-01-02 backend engineering audit fixes."""
from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from benchmarks import live_evaluation
from roboarm import intent, parity, perception, scenarios, verification
from roboarm.backends.common import SimObject
from roboarm.backends.coppelia import sim as cs
from roboarm.backends.pybullet import sim as pbs
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.harness import _Tee
from roboarm.run_logging.session import RunLogger
from roboarm.types import Action, CameraFrame, CameraInfo, Observation
from tests.test_coppelia_sim import DEFAULT_SCENE, FakeRemoteClient, _Const

REPO_ROOT = Path(__file__).resolve().parents[2]


def _stub_verification_sim(x_cm=30.0, y_cm=30.0, z_m=None, *, aabb_fn=None):
    obj = SimObject("blue-cube", "blue", 1, x_cm, y_cm, 5.0)
    pos = (
        WORKSPACE_ORIGIN_M[0] + x_cm / 100.0,
        WORKSPACE_ORIGIN_M[1] + y_cm / 100.0,
        (TABLE_Z_M + 0.025) if z_m is None else z_m,
    )

    class _Sim:
        table_z = TABLE_Z_M
        held = None
        grasp_constraint_active = False
        objects = [obj]

        def _step(self, n):
            pass

        def get_body_pose(self, body_id):
            return pos, (0.0, 0.0, 0.0, 1.0)

        def get_body_velocity(self, body_id):
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

        def get_body_aabb(self, body_id):
            if aabb_fn is not None:
                return aabb_fn(body_id)
            return (pos[0] - 0.025, pos[1] - 0.025, pos[2] - 0.025), (
                pos[0] + 0.025,
                pos[1] + 0.025,
                pos[2] + 0.025,
            )

    return _Sim()


class VerificationAndScenarioValidationTests(unittest.TestCase):
    def test_verify_placement_rejects_non_finite_bool_and_negative_tolerances(self):
        sim = _stub_verification_sim()
        for kwargs in (
            {"tolerance_cm": float("inf")},
            {"tolerance_cm": float("nan")},
            {"tolerance_cm": -1.0},
            {"tolerance_cm": True},
            {"height_tolerance_cm": float("inf")},
            {"height_tolerance_cm": float("nan")},
            {"max_linear_speed_m_s": float("inf")},
            {"max_angular_speed_rad_s": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                verification.verify_placement(sim, "blue-cube", (30.0, 30.0), settle_steps=0, **kwargs)

    def test_evaluate_placement_rejects_non_finite_and_bool_tolerance(self):
        sim = _stub_verification_sim()
        for bad in (float("inf"), float("nan"), -0.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scenarios.evaluate_placement(sim, "blue-cube", (30.0, 30.0), tolerance_cm=bad)

    def test_verify_placement_propagates_attribute_error_from_get_body_aabb(self):
        def broken_aabb(_body_id):
            raise AttributeError("internal backend bug")

        sim = _stub_verification_sim(aabb_fn=broken_aabb)
        with self.assertRaisesRegex(AttributeError, "internal backend bug"):
            verification.verify_placement(sim, "blue-cube", (30.0, 30.0), settle_steps=0)


class PyBulletHardeningTests(unittest.TestCase):
    def test_init_failure_disconnects_client(self):
        import pybullet

        disconnected = []

        def fake_connect(*_args, **_kwargs):
            return 77

        def fake_disconnect(physicsClientId=None):
            disconnected.append(physicsClientId)

        with patch.object(pybullet, "connect", side_effect=fake_connect), \
             patch.object(pybullet, "isConnected", return_value=True), \
             patch.object(pybullet, "disconnect", side_effect=fake_disconnect), \
             patch.object(pybullet, "setAdditionalSearchPath", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                pbs.TableSim(DEFAULT_SCENE, gui=False)
        self.assertEqual(disconnected, [77])

    def test_move_fails_closed_when_ik_returns_too_few_joints(self):
        sim = pbs.TableSim(DEFAULT_SCENE, gui=False)
        try:
            with patch.object(sim.p, "calculateInverseKinematics", return_value=(0.0, 0.0)):
                res = sim.execute(Action("move", x_cm=35.0, y_cm=16.0, z_cm=20.0))
            self.assertFalse(res.accepted)
            self.assertIn("IK", res.detail)
        finally:
            sim.close()


class CoppeliaHardeningTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="roboarm-audit-coppelia-")
        self.app_dir = self._tmpdir.name
        model = os.path.join(self.app_dir, cs.PANDA_MODEL_RELATIVE_PATH)
        os.makedirs(os.path.dirname(model), exist_ok=True)
        open(model, "wb").close()
        open(os.path.join(self.app_dir, "coppeliaSim"), "wb").close()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_build_sets_gravity_and_checks_engine_readback(self):
        with tempfile.TemporaryDirectory(prefix="roboarm-gravity-test-") as tmp:
            model = os.path.join(tmp, cs.PANDA_MODEL_RELATIVE_PATH)
            os.makedirs(os.path.dirname(model), exist_ok=True)
            open(model, "wb").close()
            open(os.path.join(tmp, "coppeliaSim"), "wb").close()

            client = FakeRemoteClient(app_dir=tmp)
            gravity_calls = []
            orig_set_array = client.sim.setArrayParam

            def record_gravity(param, val):
                gravity_calls.append((param, list(val)))
                orig_set_array(param, val)

            client.sim.setArrayParam = record_gravity
            sim = cs.CoppeliaTableSim(DEFAULT_SCENE, gui=False, client=client, engine="mujoco")
            try:
                self.assertIn((client.sim.arrayparam_gravity, [0.0, 0.0, -9.81]), gravity_calls)
            finally:
                sim.close()

            bad_client = FakeRemoteClient(app_dir=tmp)
            orig_get_int = bad_client.sim.getInt32Param

            def wrong_engine(param):
                if param == bad_client.sim.intparam_dynamic_engine:
                    return cs.ENGINES["bullet"]
                return orig_get_int(param)

            bad_client.sim.getInt32Param = wrong_engine
            with self.assertRaisesRegex(RuntimeError, "engine"):
                cs.CoppeliaTableSim(DEFAULT_SCENE, gui=False, client=bad_client, engine="mujoco")

    def test_session_close_clears_owned_client(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        session = cs._CoppeliaSession(client=None)
        session.client = client
        session._owns_client = True
        session.close()
        self.assertIsNone(session.client)

    def test_terminate_proc_handles_sigkill_timeout(self):
        def wait_always_times_out(timeout=None):
            raise subprocess.TimeoutExpired(cmd=["coppelia"], timeout=timeout or 1.0)

        proc = SimpleNamespace(pid=999999, poll=lambda: None, wait=wait_always_times_out)
        session = cs._CoppeliaSession(client=None)
        session._proc = proc
        with patch.object(cs.os, "killpg", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "SIGKILL"):
                session._terminate_proc()
        self.assertIs(session._proc, proc)

    def test_ik_setup_erases_environment_on_partial_failure(self):
        erased = []

        class _FailingSimIK:
            def createEnvironment(self):
                return 42

            def createGroup(self, _env):
                raise RuntimeError("group failed")

            def eraseEnvironment(self, env):
                erased.append(env)

        session = cs._CoppeliaSession(client=FakeRemoteClient(app_dir=self.app_dir))
        session.simIK = _FailingSimIK()
        with self.assertRaisesRegex(RuntimeError, "group failed"):
            session.ik_setup(1, 2, 3, [4, 5])
        self.assertEqual(erased, [42])

    def test_panda_model_path_handles_dotted_directory_name(self):
        with tempfile.TemporaryDirectory(prefix="coppelia-4.10.0-") as tmp:
            model = os.path.join(tmp, cs.PANDA_MODEL_RELATIVE_PATH)
            os.makedirs(os.path.dirname(model), exist_ok=True)
            open(model, "wb").close()
            client = FakeRemoteClient(app_dir=tmp)
            client.sim.string_params[_Const.stringparam_application_path] = tmp
            sim = cs.CoppeliaTableSim(DEFAULT_SCENE, gui=False, client=client, engine="mujoco")
            try:
                self.assertEqual(sim._panda_model_path(), model)
            finally:
                sim.close()

    def test_vision_image_and_depth_reject_non_positive_resolution(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        client.sim.getVisionSensorImg = lambda _h: (b"", [0, 0])
        client.sim.getVisionSensorDepth = lambda _h, _f: (b"", [0, 0])
        session = cs._CoppeliaSession(client=client)
        session.connect()
        with self.assertRaises(RuntimeError):
            session.vision_image(1)
        with self.assertRaises(RuntimeError):
            session.vision_depth(1)

    def test_contact_pairs_is_bounded_and_guards_short_tuples(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        client.sim.getContactInfo = lambda _all, _h, _idx: ([1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        session = cs._CoppeliaSession(client=client)
        session.connect()
        with self.assertRaisesRegex(RuntimeError, "malformed contact tuple"):
            session.contact_pairs(1)

        calls = 0

        def runaway_contacts(_all, _h, _idx):
            nonlocal calls
            calls += 1
            return ([1, 2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

        client2 = FakeRemoteClient(app_dir=self.app_dir)
        client2.sim.getContactInfo = runaway_contacts
        session2 = cs._CoppeliaSession(client=client2)
        session2.connect()
        with self.assertRaisesRegex(RuntimeError, "exceeded 10000"):
            session2.contact_pairs(1)
        self.assertEqual(calls, 10000)


class PerceptionHardeningTests(unittest.TestCase):
    def test_perceive_emits_no_runtime_warnings_on_zero_and_non_finite_depth(self):
        h, w = 16, 16
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        depth = np.full((h, w), 1.0, dtype=np.float32)
        depth[0, 0] = 0.0
        depth[0, 1] = float("nan")
        depth[0, 2] = float("inf")
        seg = np.full((h, w), -1, dtype=np.int32)
        info = CameraInfo(
            width=w,
            height=h,
            near_m=0.05,
            far_m=2.0,
            view_matrix=tuple(np.eye(4, dtype=float).ravel()),
            projection_matrix=tuple(np.eye(4, dtype=float).ravel()),
            eye_m=(0.5, 0.0, 1.5),
            target_m=(0.5, 0.0, 0.625),
            fov_deg=60.0,
            table_z_m=TABLE_Z_M,
            workspace_origin_m=WORKSPACE_ORIGIN_M,
        )
        frame = CameraFrame(
            frame_id=1,
            captured_at=0.0,
            rgb=rgb,
            depth_m=depth,
            segmentation_ids=seg,
            camera=info,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            perception.perceive(frame)
        self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])


class IntentAndHarnessHardeningTests(unittest.TestCase):
    def test_parse_action_rejects_bool_strings_extra_keys_duplicate_keys_and_nan(self):
        obs = SimpleNamespace(
            workspace_cm=(60.0, 60.0),
            arm_tip_cm=(30.0, 30.0, 20.0),
            gripper="open",
            holding=None,
            objects=(),
        )
        bad_payloads = [
            '{"kind":"move","x_cm":true,"y_cm":10,"z_cm":10}',
            '{"kind":"move","x_cm":"10","y_cm":10,"z_cm":10}',
            '{"kind":"move","x_cm":10,"y_cm":10,"z_cm":10,"extra":1}',
            '{"kind":"open","kind":"close"}',
            '{"kind":"move","x_cm":NaN,"y_cm":10,"z_cm":10}',
            '{"kind":"move","x_cm":Infinity,"y_cm":10,"z_cm":10}',
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload), self.assertRaises((ValueError, intent.InvalidModelActionError)):
                raw = intent._strict_json_loads(payload)
                intent._parse_action(raw, obs)

    def test_tee_sanitizes_secrets_in_console_log(self):
        stdout_buf = io.StringIO()
        log_buf = io.StringIO()
        tee = _Tee(stdout_buf, log_buf)
        tee.write("Authorization: Bearer sk-secret-token-12345\n")
        self.assertNotIn("sk-secret-token-12345", log_buf.getvalue())


class ParityEvaluationLoggingAndPackagingTests(unittest.TestCase):
    def test_quaternion_angle_handles_zero_norm_non_finite_and_identical(self):
        self.assertEqual(parity._quaternion_angle_deg((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), 180.0)
        self.assertEqual(parity._quaternion_angle_deg((float("nan"), 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), 180.0)
        q = (0.1234567, -0.2345678, 0.3456789, 0.9001234)
        self.assertEqual(parity._quaternion_angle_deg(q, q), 0.0)

    def test_parity_json_text_rejects_nan(self):
        with self.assertRaises(ValueError):
            parity._json_text({"x": float("nan")})

    def test_live_evaluation_termination_category_does_not_misclassify_transport_json(self):
        self.assertEqual(
            live_evaluation._termination_category(
                "provider returned malformed HTTP 200 JSON envelope",
                False,
            ),
            "provider_transport_error",
        )
        self.assertEqual(
            live_evaluation._termination_category(
                "model returned an invalid action: bad json",
                False,
            ),
            "invalid_model_action",
        )

    def test_run_logger_rejects_nan_in_events_and_tracks_observations_logged(self):
        with tempfile.TemporaryDirectory(prefix="roboarm-log-test-") as tmp:
            logger = RunLogger(Path(tmp), {"scenario": "test", "seed": 0, "model": "stub"})
            try:
                self.assertEqual(logger.observations_logged, 0)
                logger.log_observation(1, {"frame_id": 1, "objects": []})
                logger.log_observation(1, {"frame_id": 2, "objects": []}, stage="post_action")
                self.assertEqual(logger.turns_started, 1)
                self.assertEqual(logger.observations_logged, 2)
                logger.log_rejection(1, None, "bad", diagnostic={"x": float("nan")})
            finally:
                logger.close()
            import json
            events_text = (Path(tmp) / "events.jsonl").read_text(encoding="utf-8")
            for line in events_text.splitlines():
                json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    def test_requirements_files_separate_backends(self):
        common = (REPO_ROOT / "requirements-common.txt").read_text(encoding="utf-8")
        pb = (REPO_ROOT / "requirements-pybullet.txt").read_text(encoding="utf-8")
        cop = (REPO_ROOT / "requirements-coppelia.txt").read_text(encoding="utf-8")
        self.assertIn("numpy", common)
        self.assertNotIn("pybullet", common)
        self.assertNotIn("coppelia", common)
        self.assertIn("pybullet", pb)
        self.assertNotIn("coppelia", pb)
        self.assertIn("coppeliasim-zmqremoteapi-client", cop)
        self.assertNotIn("pybullet", cop)


    def test_simulator_metadata_uses_explicit_settings_and_canonical_bullet_label(self):
        import os
        from roboarm.backends import simulator_metadata
        from roboarm.settings import COPPELIA_ENGINE_ENV, CoppeliaSettings

        self.assertEqual(simulator_metadata("pybullet")["physics_engine"], "bullet")
        with patch.dict(os.environ, {COPPELIA_ENGINE_ENV: "invalid-engine"}):
            meta = simulator_metadata("coppeliasim", settings=CoppeliaSettings(engine="bullet"))
        self.assertEqual(meta["physics_engine"], "bullet")

    def test_parity_reader_reports_missing_nested_field_as_descriptive_value_error(self):
        import json

        raw = json.loads((REPO_ROOT / "tests/backend/fixtures/parity/two_object_sort-0.json").read_text(encoding="utf-8"))
        del raw["states"][0]["objects"][0]["color"]
        with self.assertRaises(ValueError) as ctx:
            parity.trace_from_dict(raw)
        self.assertIn("states[0].objects[0]", str(ctx.exception))
        self.assertNotIn("KeyError", str(ctx.exception))

if __name__ == "__main__":
    unittest.main()
