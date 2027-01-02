"""Wave 2 regression tests for the CoppeliaSim backend hardening fixes."""
from __future__ import annotations

import os
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from roboarm.backends.coppelia import sim as cs
from roboarm.types import Action
from tests.test_coppelia_sim import DEFAULT_SCENE, FakeRemoteClient


def _make_app_dir(tmp: str) -> str:
    model = os.path.join(tmp, cs.PANDA_MODEL_RELATIVE_PATH)
    os.makedirs(os.path.dirname(model), exist_ok=True)
    open(model, "wb").close()
    open(os.path.join(tmp, "coppeliaSim"), "wb").close()
    return tmp


class Wave2CoppeliaRegressionTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="roboarm-wave2-coppelia-")
        self.app_dir = _make_app_dir(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def _build_sim(self, client=None):
        client = FakeRemoteClient(app_dir=self.app_dir) if client is None else client
        sim = cs.CoppeliaTableSim(DEFAULT_SCENE, gui=False, client=client, engine="mujoco")
        self.addCleanup(sim.close)
        return sim, client

    # Fix 2: _move_to fail-closed on None, short, non-finite IK joints and non-finite tip height
    def test_move_to_fails_closed_on_none_short_and_non_finite_ik(self):
        sim, _ = self._build_sim()
        for bad_joints in (
            None,
            [0.0, 0.0],
            [0.0] * (len(sim.arm_joints) - 1) + [float("nan")],
            [float("inf")] + [0.0] * (len(sim.arm_joints) - 1),
        ):
            with self.subTest(bad_joints=bad_joints):
                with patch.object(sim, "_solve_ik", return_value=bad_joints):
                    res = sim.execute(Action("move", x_cm=35.0, y_cm=16.0, z_cm=20.0))
                self.assertFalse(res.accepted)
                self.assertIn("IK", res.detail)

    def test_move_to_fails_closed_on_non_finite_min_tip_cm(self):
        sim, _ = self._build_sim()
        with patch.object(sim, "_predicted_min_tip_z_above_table_cm", return_value=float("nan")):
            res = sim.execute(Action("move", x_cm=35.0, y_cm=16.0, z_cm=20.0))
        self.assertFalse(res.accepted)
        self.assertIn("non-finite", res.detail)

    # Fix 3: set_gravity uses FakeSim arrayparam_gravity, raises when missing or refused
    def test_set_gravity_writes_and_reads_back_gravity(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        session = cs._CoppeliaSession(client=client)
        session.connect()
        session.set_gravity((0.0, 0.0, -3.72))
        self.assertEqual(client.sim.getArrayParam(client.sim.arrayparam_gravity), [0.0, 0.0, -3.72])

    def test_set_gravity_raises_when_api_missing_or_refused(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        session = cs._CoppeliaSession(client=client)
        session.connect()
        session.sim = SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "arrayparam_gravity"):
            session.set_gravity((0.0, 0.0, -9.81))

        bad_client = FakeRemoteClient(app_dir=self.app_dir)
        bad_client.sim.getArrayParam = lambda _p: [0.0, 0.0, 0.0]
        bad_session = cs._CoppeliaSession(client=bad_client)
        bad_session.connect()
        with self.assertRaisesRegex(RuntimeError, "refused gravity"):
            bad_session.set_gravity((0.0, 0.0, -9.81))

    # Fix 4: _terminate_proc keeps _proc until reaped, reaps on ProcessLookupError, _launch_headless doesn't mask
    def test_terminate_proc_reaps_on_process_lookup_error(self):
        waits = []
        polled = [None, 0]

        def fake_poll():
            return polled.pop(0) if polled else 0

        def fake_wait(timeout=None):
            waits.append(timeout)

        proc = SimpleNamespace(pid=123456, poll=fake_poll, wait=fake_wait)
        session = cs._CoppeliaSession(client=None)
        session._proc = proc
        with patch.object(cs.os, "killpg", side_effect=ProcessLookupError):
            session._terminate_proc()
        self.assertEqual(waits, [0])
        self.assertIsNone(session._proc)

    def test_terminate_proc_keeps_proc_on_sigkill_timeout(self):
        def wait_timeout(timeout=None):
            raise subprocess.TimeoutExpired(cmd=["coppelia"], timeout=timeout or 1.0)

        proc = SimpleNamespace(pid=999999, poll=lambda: None, wait=wait_timeout)
        session = cs._CoppeliaSession(client=None)
        session._proc = proc
        with patch.object(cs.os, "killpg", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "SIGKILL"):
                session._terminate_proc()
        self.assertIs(session._proc, proc)

    def test_launch_headless_does_not_mask_keyboard_interrupt(self):
        session = cs._CoppeliaSession(client=None, host="127.0.0.1", port=23000, auto_launch=True)
        fake_proc = SimpleNamespace(pid=42, poll=lambda: None, wait=lambda timeout=None: 0)
        with patch.object(cs, "_resolve_coppelia_binary", return_value="/usr/bin/coppeliaSim"), \
             patch.object(cs.subprocess, "Popen", return_value=fake_proc), \
             patch.object(cs, "port_open", side_effect=KeyboardInterrupt), \
             patch.object(session, "_terminate_proc", side_effect=RuntimeError("terminate boom")):
            with self.assertRaises(KeyboardInterrupt):
                session._launch_headless()

    # Fix 5: _raw_steps verifies simulation_advancing when count > 0
    def test_raw_steps_rejects_stopped_simulation(self):
        sim, client = self._build_sim()
        client.sim.stopSimulation()
        with self.assertRaisesRegex(RuntimeError, "not running"):
            sim._raw_steps(5)
        with self.assertRaisesRegex(RuntimeError, "not running"):
            sim._step(5)
        sim._raw_steps(0)  # zero steps is a no-op

    # Fix 6: _advance avoids per-step simulation_state polling and detects partial stall
    def test_advance_avoids_per_step_simulation_state_polling_and_detects_stall(self):
        sim, client = self._build_sim()
        client.calls.clear()
        steps = sim._advance(0.05)
        self.assertGreater(steps, 1)
        state_calls = len(client.calls_named("getSimulationState"))
        self.assertEqual(state_calls, 1)

        # Partial stall: clock advances once, then stalls while simulation stops
        sim_time = [1.0]
        step_idx = [0]
        stopped = [False]

        def fake_time():
            return sim_time[0]

        def fake_step():
            step_idx[0] += 1
            if step_idx[0] == 1:
                sim_time[0] += cs.TIME_STEP_S
            else:
                stopped[0] = True

        def fake_state():
            return 0 if stopped[0] else client.sim.simulation_advancing

        with patch.object(sim._session, "simulation_time", side_effect=fake_time), \
             patch.object(sim._session, "step", side_effect=fake_step), \
             patch.object(sim._session, "simulation_state", side_effect=fake_state):
            with self.assertRaisesRegex(RuntimeError, "stopped while advancing"):
                sim._advance(0.05)

    # Fix 7: _attach cleans up and untracks force sensor on parenting/pose failure
    def test_attach_removes_and_untracks_sensor_on_error(self):
        sim, _ = self._build_sim()
        obj = sim.objects[0]
        created = []
        removed = []

        orig_create = sim._session.create_force_sensor

        def tracking_create(track=None):
            h = orig_create(track=track)
            created.append(h)
            return h

        def recording_remove(handles):
            removed.extend(handles)
            return handles

        with patch.object(sim._session, "create_force_sensor", side_effect=tracking_create), \
             patch.object(sim._session, "set_object_position", side_effect=RuntimeError("pose boom")), \
             patch.object(sim._session, "remove_objects", side_effect=recording_remove):
            with self.assertRaisesRegex(RuntimeError, "pose boom"):
                sim._attach(obj)
        self.assertEqual(len(created), 1)
        self.assertEqual(removed, created)
        self.assertNotIn(created[0], sim._tracked)

    # Fix 8: LOW checks
    def test_session_port_validation(self):
        for bad_port in (True, False, 0, -1, 65536, "23000", 23000.5):
            with self.subTest(bad_port=bad_port), self.assertRaises(ValueError):
                cs._CoppeliaSession(port=bad_port)
        s = cs._CoppeliaSession(port=23000)
        self.assertEqual(s.port, 23000)

    def test_vision_resolution_length_validation(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        client.sim.getVisionSensorImg = lambda _h: (b"", [10])
        client.sim.getVisionSensorDepth = lambda _h, _f: (b"", [10])
        session = cs._CoppeliaSession(client=client)
        session.connect()
        with self.assertRaisesRegex(RuntimeError, "invalid resolution"):
            session.vision_image(1)
        with self.assertRaisesRegex(RuntimeError, "invalid depth resolution"):
            session.vision_depth(1)

    def test_contact_pairs_validates_second_handle(self):
        client = FakeRemoteClient(app_dir=self.app_dir)
        for bad_coll in ([1, None], [1, -1]):
            with self.subTest(bad_coll=bad_coll):
                client.sim.getContactInfo = lambda _all, _h, _idx, c=bad_coll: (
                    c, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
                )
                session = cs._CoppeliaSession(client=client)
                session.connect()
                with self.assertRaisesRegex(RuntimeError, "malformed contact tuple"):
                    session.contact_pairs(1)

    def test_get_contact_points_handles_body_a_none_and_deduplicates_self_contacts(self):
        sim, _ = self._build_sim()
        obj_id = sim.objects[0].body_id
        with patch.object(sim._session, "contact_pairs", return_value=[(obj_id, obj_id), (obj_id, obj_id)]):
            pts = sim.p.getContactPoints(bodyA=None, bodyB=obj_id)
        self.assertEqual(len(pts), 1)
        self.assertEqual(pts[0][1], obj_id)
        self.assertEqual(pts[0][2], obj_id)

    def test_panda_model_path_strips_env_and_calls_load_local_env(self):
        sim, _ = self._build_sim()
        model = os.path.join(self.app_dir, cs.PANDA_MODEL_RELATIVE_PATH)
        sim._panda_model = None
        with patch.object(cs, "load_local_env") as mock_load, \
             patch.dict(os.environ, {cs.PANDA_MODEL_ENV: f"  {model}  "}):
            self.assertEqual(sim._panda_model_path(), model)
            mock_load.assert_called_once()

    def test_move_to_nan_position_error_reports_position_error_not_orientation(self):
        sim, _ = self._build_sim()
        nan_pose = ((float("nan"), float("nan"), float("nan")), (0.0, 0.0, 0.0, 1.0))
        with patch.object(sim, "_ee_pose", return_value=nan_pose), \
             patch.object(sim, "_predicted_min_tip_z_above_table_cm", return_value=5.0), \
             patch.object(sim, "_advance"):
            res = sim.execute(Action("move", x_cm=35.0, y_cm=16.0, z_cm=20.0))
        self.assertFalse(res.accepted)
        self.assertIn("position error", res.detail)
        self.assertNotIn("orientation error", res.detail)

    def test_attach_untracks_and_reraises_original_error_when_remove_objects_fails(self):
        sim, _ = self._build_sim()
        obj = sim.objects[0]
        created = []
        orig_create = sim._session.create_force_sensor

        def tracking_create(track=None):
            h = orig_create(track=track)
            created.append(h)
            return h

        with patch.object(sim._session, "create_force_sensor", side_effect=tracking_create), \
             patch.object(sim._session, "set_object_position", side_effect=RuntimeError("original pose boom")), \
             patch.object(sim._session, "remove_objects", side_effect=RuntimeError("remove boom")):
            with self.assertRaisesRegex(RuntimeError, "original pose boom"):
                sim._attach(obj)
        self.assertEqual(len(created), 1)
        self.assertNotIn(created[0], sim._tracked)


if __name__ == "__main__":
    unittest.main()
