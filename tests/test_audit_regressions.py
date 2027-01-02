import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import live_evaluation, model_catalog
from benchmarks.converted import calvin_agentic, libero_agentic, simpler_agentic
from roboarm.backends.coppelia import sim as cs
from roboarm import harness, intent, scenarios, settings, verification
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.types import CameraFrame, CameraInfo, ObjectEstimate, Observation


def _make_observation(segmentation_scheme) -> Observation:
    cam = CameraInfo(
        width=4,
        height=4,
        near_m=0.05,
        far_m=2.0,
        view_matrix=(1.0,) * 16,
        projection_matrix=(1.0,) * 16,
        eye_m=(0.45, 0.0, 1.45),
        target_m=(0.45, 0.0, 0.625),
        fov_deg=60.0,
        table_z_m=TABLE_Z_M,
        workspace_origin_m=WORKSPACE_ORIGIN_M,
        segmentation_scheme=segmentation_scheme,
    )
    frame = CameraFrame(
        frame_id=1,
        captured_at=0.0,
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        depth_m=np.ones((4, 4), dtype=np.float32),
        segmentation_ids=np.full((4, 4), -1, dtype=np.int32),
        camera=cam,
    )
    obj = ObjectEstimate("body-1", "blue", 30.0, 20.0, 5.0, 5.0, True, 1, 1.0)
    return Observation(frame=frame, objects=(obj,))


class BenchmarkConstantsSingleSourceTests(unittest.TestCase):
    def test_catalog_url_owned_by_settings(self):
        self.assertIs(model_catalog.CATALOG_URL, settings.CATALOG_URL)
        self.assertTrue(settings.CATALOG_URL.startswith("https://"))

    def test_prompt_version_imported_by_live_evaluation(self):
        self.assertIs(live_evaluation.PROMPT_VERSION, intent.PROMPT_VERSION)

    def test_converted_adapters_dynamically_reflect_verifier_tolerance(self):
        tol = verification.STRICT_PLACEMENT_TOLERANCE_CM
        self.assertEqual(libero_agentic.RoboArmGolden().tolerance_cm, tol)
        self.assertEqual(
            simpler_agentic.golden_answer("google_robot_pick_coke_can")["max_goal_distance_cm"],
            tol,
        )
        self.assertIn(
            f"within {tol:g} cm",
            calvin_agentic.harness_gold("lift_blue_block_table")["adapted_success_rule"],
        )

        with patch.object(verification, "STRICT_PLACEMENT_TOLERANCE_CM", 5.5):
            self.assertEqual(libero_agentic.RoboArmGolden().tolerance_cm, 5.5)
            self.assertEqual(
                simpler_agentic.golden_answer("google_robot_pick_coke_can")["max_goal_distance_cm"],
                5.5,
            )
            self.assertIn(
                "within 5.5 cm",
                calvin_agentic.harness_gold("lift_blue_block_table")["adapted_success_rule"],
            )

    def test_live_evaluation_cli_scenario_choices_match_scenario_names(self):
        buf = io.StringIO()
        with patch.object(sys, "argv", ["live_evaluation", "--scenario", "not_a_scenario"]), \
                redirect_stderr(buf):
            with self.assertRaises(SystemExit) as ctx:
                live_evaluation.main()
        self.assertEqual(ctx.exception.code, 2)
        err = buf.getvalue()
        for name in scenarios.scenario_names():
            self.assertIn(name, err)


class BackendNeutralDiagnosticsAndIntentTests(unittest.TestCase):
    def _captured_summary_for_scheme(self, scheme) -> dict:
        captured_payloads: list[dict] = []

        class _FakeResponse:
            status = 200
            headers: dict[str, str] = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": '{"kind":"gripper","state":"open"}'}}]
                }).encode("utf-8")

        def _fake_urlopen(req, timeout=None):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse()

        obs = _make_observation(scheme)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), \
                patch.object(intent.urllib.request, "urlopen", side_effect=_fake_urlopen):
            intent.choose_actions("open gripper", obs, history=())
        self.assertEqual(len(captured_payloads), 1)
        user_content = captured_payloads[0]["messages"][1]["content"]
        text_parts = [part["text"] for part in user_content if part["type"] == "text"]
        return json.loads(text_parts[0])

    def test_intent_segmentation_description_adapts_to_camera_scheme(self):
        pybullet_summary = self._captured_summary_for_scheme("pybullet_body_link")
        self.assertEqual(pybullet_summary["camera"]["segmentation_ids"], "PyBullet body IDs; -1 background")

        none_summary = self._captured_summary_for_scheme(None)
        self.assertEqual(none_summary["camera"]["segmentation_ids"], "PyBullet body IDs; -1 background")

        coppelia_summary = self._captured_summary_for_scheme("coded_handle")
        self.assertEqual(
            coppelia_summary["camera"]["segmentation_ids"],
            "CoppeliaSim coded object handles; 16777215 background",
        )

        custom_summary = self._captured_summary_for_scheme("custom_mask")
        self.assertEqual(custom_summary["camera"]["segmentation_ids"], "custom_mask segmentation IDs")

    def test_harness_diagnostics_prefer_neutral_grasp_constraint_active(self):
        class _MinimalP:
            def getLinkState(self, robot, link, computeForwardKinematics=True, physicsClientId=None):
                return (None, None, None, None, (0.45, 0.0, 0.8), (1.0, 0.0, 0.0, 0.0))

            def getEulerFromQuaternion(self, orn, physicsClientId=None):
                return (3.14159, 0.0, 0.0)

            def getJointState(self, robot, link, physicsClientId=None):
                return (0.04, 0.0, (0.0,) * 6, 0.0)

            def getContactPoints(self, **kwargs):
                return ()

        class _NeutralTrueSim:
            p = _MinimalP()
            robot = 1
            client = 0
            objects: tuple = ()
            held = None
            grasp_constraint_active = True

        self.assertTrue(
            harness._capture_diagnostic_ground_truth(_NeutralTrueSim(), None)["grasp_constraint_active"]
        )

        class _NeutralFalseWinsOverStalePrivateSim:
            p = _MinimalP()
            robot = 1
            client = 0
            objects: tuple = ()
            held = None
            grasp_constraint_active = False
            _grasp_constraint = 7

        self.assertFalse(
            harness._capture_diagnostic_ground_truth(
                _NeutralFalseWinsOverStalePrivateSim(), None
            )["grasp_constraint_active"]
        )

        class _LegacySim:
            p = _MinimalP()
            robot = 1
            client = 0
            objects: tuple = ()
            held = None
            _grasp_constraint = 7

        self.assertTrue(
            harness._capture_diagnostic_ground_truth(_LegacySim(), None)["grasp_constraint_active"]
        )

        class _ExplodingPropertySim:
            p = _MinimalP()
            robot = 1
            client = 0
            objects: tuple = ()
            held = None

            @property
            def grasp_constraint_active(self):
                raise RuntimeError("backend disconnected")

        gt = harness._capture_diagnostic_ground_truth(_ExplodingPropertySim(), None)
        self.assertIsNone(gt["grasp_constraint_active"])
        self.assertTrue(any("grasp_constraint_active: RuntimeError: backend disconnected" in e for e in gt["errors"]))


class CoppeliaSessionConnectTeardownTests(unittest.TestCase):
    def test_connect_closes_owned_client_and_terminates_proc_when_rcvtimeo_raises(self):
        events = {"socket_closed": False, "context_termed": False, "proc_terminated": False}

        class _ExplodingSocket:
            def __setattr__(self, name, value):
                if name == "RCVTIMEO":
                    raise RuntimeError("socket option failed")
                super().__setattr__(name, value)

            def close(self):
                events["socket_closed"] = True

        class _FakeContext:
            def term(self):
                events["context_termed"] = True

        fake_client = SimpleNamespace(socket=_ExplodingSocket(), context=_FakeContext())
        session = cs._CoppeliaSession(host="127.0.0.1", port=23000)
        session._proc = SimpleNamespace(pid=99999)

        def _fake_terminate():
            events["proc_terminated"] = True
            session._proc = None

        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda h, p: fake_client)}), \
                patch.object(cs, "port_open", return_value=True), \
                patch.object(session, "_terminate_proc", side_effect=_fake_terminate):
            with self.assertRaisesRegex(RuntimeError, "socket option failed"):
                session.connect()
        self.assertTrue(events["socket_closed"])
        self.assertTrue(events["context_termed"])
        self.assertTrue(events["proc_terminated"])
        self.assertFalse(session._owns_client)

    def test_connect_preserves_original_error_even_if_teardown_raises(self):
        class _ExplodingTeardownSocket:
            RCVTIMEO = 0

            def close(self):
                raise OSError("socket close boom")

        class _ExplodingTeardownContext:
            def term(self):
                raise OSError("context term boom")

        class _FailingClient:
            def __init__(self):
                self.socket = _ExplodingTeardownSocket()
                self.context = _ExplodingTeardownContext()

            def require(self, name):
                raise RuntimeError(f"missing {name}")

        fake_client = _FailingClient()
        session = cs._CoppeliaSession(host="127.0.0.1", port=23000)
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda h, p: fake_client)}), \
                patch.object(cs, "port_open", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "could not provide the 'sim' namespace"):
                session.connect()
        self.assertFalse(session._owns_client)

    def test_connect_leaves_injected_client_open_when_require_raises(self):
        closed = {"socket": False, "context": False}

        class _FakeSocket:
            RCVTIMEO = 0

            def close(self):
                closed["socket"] = True

        class _FakeContext:
            def term(self):
                closed["context"] = True

        class _FailingInjectedClient:
            def __init__(self):
                self.socket = _FakeSocket()
                self.context = _FakeContext()

            def require(self, name):
                raise RuntimeError(f"missing {name}")

        injected = _FailingInjectedClient()
        session = cs._CoppeliaSession(client=injected)
        with self.assertRaisesRegex(RuntimeError, "could not provide the 'sim' namespace"):
            session.connect()
        self.assertFalse(closed["socket"])
        self.assertFalse(closed["context"])


if __name__ == "__main__":
    unittest.main()
