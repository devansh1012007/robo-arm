"""Ghost-pose rehearsal (deep-research 2027-01-02 delta #2) tests.

Covers the PyBullet ``preview_move`` verdict (side-effect-free, accuracy
against real ``execute`` outcomes), the shadow harness integration
(verdict + ghost overlay in run artifacts, model-visible details and
acceptance unchanged), and the projection helpers. Coppelia preview
coverage lives in ``tests/backend/test_coppelia_sim.py`` (MoveTests), where the
fake IK orientation-bias knob can force a predicted orientation failure
the PyBullet IK never produces on the probe grid.
"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from roboarm import harness
from roboarm.sim import TableSim
from roboarm.types import Action, CameraFrame, CameraInfo


def _joint_state(sim):
    return tuple(
        sim.p.getJointState(sim.robot, j, physicsClientId=sim.client)[:2]
        for j in sim.arm_joints)


class PyBulletPreviewTests(unittest.TestCase):
    def setUp(self):
        self.sim = TableSim()

    def tearDown(self):
        self.sim.close()

    def test_preview_is_side_effect_free_without_grasp(self):
        before_joints = _joint_state(self.sim)
        before_steps = self.sim.step_count
        verdict = self.sim.preview_move(Action("move", 35, 16, 15.6))
        self.assertTrue(verdict["supported"])
        self.assertEqual(_joint_state(self.sim), before_joints)
        self.assertEqual(self.sim.step_count, before_steps)

    def test_preview_is_side_effect_free_while_holding(self):
        self.assertTrue(self.sim.execute(Action("move", 35, 16, 5.6)).accepted)
        self.assertTrue(self.sim.execute(Action("gripper", state="closed")).accepted)
        self.assertIsNotNone(self.sim.held)
        self.assertTrue(self.sim.grasp_constraint_active)
        before_joints = _joint_state(self.sim)
        before_steps = self.sim.step_count
        held_pose = self.sim.get_body_pose(self.sim.held.body_id)
        verdict = self.sim.preview_move(Action("move", 50, 30, 20))
        self.assertEqual(_joint_state(self.sim), before_joints)
        self.assertEqual(self.sim.step_count, before_steps)
        self.assertEqual(self.sim.get_body_pose(self.sim.held.body_id), held_pose)
        self.assertTrue(self.sim.grasp_constraint_active)
        self.assertIsNotNone(self.sim.held)
        # The held cube travels with the gripper: excluded from collision prediction.
        self.assertNotIn(self.sim.held.object_id, verdict["predicted_object_collisions"])

    def test_preview_feasible_for_reachable_move(self):
        verdict = self.sim.preview_move(Action("move", 35, 16, 15.6))
        self.assertTrue(verdict["feasible"])
        self.assertFalse(verdict["would_reject"])
        self.assertTrue(verdict["reachable"])
        self.assertTrue(verdict["workspace_ok"])
        self.assertLess(verdict["predicted_position_error_cm"], 2.0)
        self.assertLess(verdict["predicted_orientation_error_deg"], 10.0)
        self.assertGreaterEqual(verdict["tip_clearance_cm"], self.sim.min_tip_clearance_cm)
        self.assertTrue(verdict["tip_guard_pass"])
        self.assertEqual(verdict["predicted_object_collisions"], [])
        self.assertEqual(verdict["reasons"], [])
        self.assertIsNotNone(verdict["candidate_ee_world_m"])
        self.assertIsNotNone(verdict["candidate_gripper_aabb_world_m"])
        json.dumps(verdict)  # verdict must be JSON-plain for run artifacts

    def test_preview_verdict_matches_execute_on_probe_poses(self):
        # Each probe runs on a fresh simulator: preview first, then the real
        # execute decides. Shadow verdicts must agree on these poses, and
        # execute details must be the pre-existing strings (no suffix).
        probes = [
            # (name, action, predicted feasible, execute detail fragment)
            ("reachable-midair", Action("move", 35, 16, 15.6), True, "Panda arm reached target"),
            ("grasp-descent", Action("move", 35, 16, 5.6), True, "Panda arm reached target"),
            ("low-z-tip-guard", Action("move", 35, 16, 2.0), False,
             "move rejected before execution: predicted fingertip height"),
            ("far-corner", Action("move", 60, 60, 15), False,
             "move failed: end-effector position error"),
        ]
        for name, action, expected_feasible, detail_fragment in probes:
            with self.subTest(name=name):
                sim = TableSim()
                try:
                    verdict = sim.preview_move(action)
                    self.assertEqual(verdict["feasible"], expected_feasible, verdict)
                    result = sim.execute(action)
                    self.assertEqual(result.accepted, expected_feasible, result.detail)
                    self.assertIn(detail_fragment, result.detail)
                finally:
                    sim.close()

    def test_preview_predicts_tip_guard_reject_at_low_z(self):
        verdict = self.sim.preview_move(Action("move", 35, 16, 2.0))
        self.assertFalse(verdict["tip_guard_pass"])
        self.assertLess(verdict["tip_clearance_cm"], self.sim.min_tip_clearance_cm)
        self.assertTrue(verdict["reachable"])  # IK reaches it; the guard rejects it
        self.assertFalse(verdict["feasible"])
        self.assertTrue(verdict["would_reject"])
        self.assertTrue(any("fingertip" in reason for reason in verdict["reasons"]))

    def test_preview_predicts_far_corner_unreachable(self):
        verdict = self.sim.preview_move(Action("move", 60, 60, 15))
        self.assertFalse(verdict["reachable"])
        self.assertGreater(verdict["predicted_position_error_cm"], 10.0)
        self.assertIsNotNone(verdict["predicted_orientation_error_deg"])
        self.assertFalse(verdict["feasible"])
        self.assertTrue(verdict["would_reject"])

    def test_preview_collision_prediction_is_informational_for_grasp(self):
        # A grasp descent straddles the target cube: finger-AABB overlap is
        # predicted, but feasibility (the execute gates) still passes.
        verdict = self.sim.preview_move(Action("move", 35, 16, 5.6))
        self.assertTrue(verdict["feasible"])
        self.assertEqual(verdict["predicted_object_collisions"], ["blue-cube"])

    def test_preview_rejects_malformed_and_out_of_workspace(self):
        missing = self.sim.preview_move(Action("move", 35, 16, None))
        self.assertFalse(missing["workspace_ok"])
        self.assertFalse(missing["feasible"])
        self.assertTrue(missing["would_reject"])
        outside = self.sim.preview_move(Action("move", 90, 10, 10))
        self.assertFalse(outside["workspace_ok"])
        self.assertFalse(outside["feasible"])
        gripper = self.sim.preview_move(Action("gripper", state="open"))
        self.assertTrue(gripper["supported"])
        self.assertIsNone(gripper["feasible"])
        self.assertIn("move actions only", gripper["reasons"][0])


class GhostProjectionTests(unittest.TestCase):
    def _info(self):
        identity = tuple(1.0 if i in (0, 5, 10, 15) else 0.0 for i in range(16))
        return CameraInfo(
            width=8, height=8, near_m=0.01, far_m=10.0,
            view_matrix=identity, projection_matrix=identity,
            eye_m=(0, 0, 0), target_m=(0, 0, -1), fov_deg=60,
            table_z_m=0.625, workspace_origin_m=(0.15, -0.3))

    def test_project_bbox_with_identity_camera(self):
        bbox = harness._project_ghost_bbox(
            self._info(), [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], 8, 8)
        self.assertEqual(bbox, [1, 1, 5, 5])  # ndc +/-0.5 -> px 1.75..5.25 -> int 1..5

    def test_project_bbox_outside_view_is_none(self):
        bbox = harness._project_ghost_bbox(
            self._info(), [[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], 8, 8)
        self.assertIsNone(bbox)

    def test_draw_ghost_rectangle_outlines_bbox(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        drawn = harness._draw_ghost_rectangle(rgb, [1, 1, 6, 6])
        self.assertEqual(tuple(drawn[1, 1]), (255, 0, 255))
        self.assertEqual(tuple(drawn[6, 6]), (255, 0, 255))
        self.assertEqual(tuple(drawn[3, 3]), (0, 0, 0))  # interior untouched
        self.assertEqual(int(rgb.sum()), 0)  # caller's array untouched

    def test_ghost_entries_annotate_both_views(self):
        info = self._info()
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        primary = CameraFrame(1, 0.0, rgb, rgb[:, :, 0], rgb[:, :, 0], info)
        wrist = CameraFrame(2, 0.0, rgb, rgb[:, :, 0], rgb[:, :, 0], info)
        frame = CameraFrame(1, 0.0, rgb, rgb[:, :, 0], rgb[:, :, 0], info,
                            auxiliary_frames=(wrist,))
        entries = harness._ghost_overlay_entries(
            frame, {"candidate_gripper_aabb_world_m": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]})
        self.assertEqual([e["view"] for e in entries],
                         ["primary_workspace", "wrist_auxiliary_0"])
        self.assertEqual(entries[0]["ghost_bbox_px"], [1, 1, 5, 5])
        self.assertIsNotNone(entries[0]["rgb"])
        self.assertEqual(entries[1]["ghost_bbox_px"], [1, 1, 5, 5])


class PreviewVerdictFallbackTests(unittest.TestCase):
    """A simulator without a working preview degrades explicitly, never raises."""

    def test_missing_preview_move_is_unsupported(self):
        class NoPreview:
            pass

        verdict = harness._preview_move_verdict(NoPreview(), Action("move", 1, 2, 3))
        self.assertFalse(verdict["supported"])
        self.assertIn("does not implement", verdict["reasons"][0])

    def test_raising_preview_is_recorded_not_raised(self):
        class Raising:
            def preview_move(self, action):
                raise RuntimeError("boom")

        verdict = harness._preview_move_verdict(Raising(), Action("move", 1, 2, 3))
        self.assertTrue(verdict["would_reject"])
        self.assertIn("RuntimeError", verdict["reasons"][0])

    def test_non_dict_preview_verdict_is_recorded_not_raised(self):
        class Weird:
            def preview_move(self, action):
                return "feasible-ish"

        verdict = harness._preview_move_verdict(Weird(), Action("move", 1, 2, 3))
        self.assertIn("non-dict", verdict["reasons"][0])


class ShadowHarnessLoggingTests(unittest.TestCase):
    """Real-sim episode with a scripted model: shadow verdicts land in the
    artifacts; acceptance and model-visible details are unchanged."""

    def test_shadow_verdict_and_ghost_overlay_in_artifacts(self):
        plans = [
            (Action("move", 35, 16, 15.6),),
            (Action("move", 35, 16, 2.0),),  # tip-guard reject; episode ends by max_turns
        ]
        calls = []

        def fake_choose(task, observation, history, **kwargs):
            calls.append(history)
            return plans[len(calls) - 1]

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir) / "run"
            with patch.object(harness, "choose_actions", side_effect=fake_choose), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    harness.run_episode("pick blue", max_turns=2, artifact_dir=directory)
            events = [json.loads(line) for line in
                      (directory / "events.jsonl").read_text().splitlines() if line]
            action_events = [e for e in events if e.get("kind") == "action_result"]
            self.assertEqual(len(action_events), 2)
            verdicts = [e["rehearsal_verdict"] for e in action_events]
            self.assertEqual([v["mode"] for v in verdicts], ["shadow", "shadow"])
            self.assertEqual([v["feasible"] for v in verdicts], [True, False])
            self.assertFalse(verdicts[1]["tip_guard_pass"])  # low-z move predicted reject
            # Shadow semantics: acceptance/details are execute's, unchanged.
            self.assertTrue(action_events[0]["accepted"])
            self.assertFalse(action_events[1]["accepted"])
            self.assertIn("Panda arm reached target", action_events[0]["detail"])
            self.assertIn("move rejected before execution: predicted fingertip height",
                          action_events[1]["detail"])
            # Ghost overlay events + PNGs were persisted for the previewed moves.
            overlay_events = [e for e in events if e.get("kind") == "rehearsal_overlay"]
            self.assertEqual(len(overlay_events), 2)
            ghosts = sorted((directory / "images").glob("*rehearsal_ghost*.png"))
            self.assertTrue(ghosts, "expected at least one rehearsal ghost PNG")
            for event in overlay_events:
                saved = [img for img in event["images"] if "path" in img]
                self.assertTrue(saved, event)
                for img in saved:
                    self.assertTrue((directory / img["path"]).is_file())
                    self.assertIsNotNone(img["ghost_bbox_px"])


if __name__ == "__main__":
    unittest.main()
