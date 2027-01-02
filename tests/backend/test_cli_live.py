"""Live-loop checks that do not contact the OpenCode endpoint."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from roboarm import cli, harness
from roboarm.scenarios import Scenario
from roboarm.types import Action, ActionResult
from roboarm.verification import STRICT_PLACEMENT_TOLERANCE_CM, PlacementVerification
from roboarm.settings import MODEL


class LiveCliTests(unittest.TestCase):
    def setUp(self):
        self.sim = SimpleNamespace(
            objects=(SimpleNamespace(object_id="blue-cube", body_id=5),),
            capture=Mock(return_value=object()), close=Mock(), execute=Mock(),
        )
        self.observation = SimpleNamespace(
            frame=SimpleNamespace(frame_id=4),
            objects=(SimpleNamespace(color="blue", segmentation_id=5, x_cm=20., y_cm=20., height_cm=5.),),
        )

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_done_uses_body_id_for_target_and_scenario_goal_for_oracle(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.return_value = (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),)
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = cli.run("place blue at drop zone", model=True, disable_run_artifacts=True)

        self.assertTrue(result.success)
        verify_placement.assert_called_once_with(
            self.sim, "blue-cube", (54., 8.), tolerance_cm=STRICT_PLACEMENT_TOLERANCE_CM)
        choose_action.assert_called_once()
        self.assertEqual(choose_action.call_args.kwargs["model_id"], MODEL)
        self.assertTrue(choose_action.call_args.kwargs["include_image"])
        self.sim.close.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_done_cannot_choose_a_false_goal_for_the_oracle(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.return_value = (Action("done", object_id="body-5", goal_xy_cm=(20, 20)),)

        with self.assertRaisesRegex(RuntimeError, "outside the task's 3 cm tolerance"):
            cli.run("place blue at drop zone", model=True, max_turns=2, disable_run_artifacts=True)

        verify_placement.assert_not_called()
        self.assertEqual(choose_action.call_count, 2)
        self.sim.close.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_custom_tolerance_governs_gate_call_and_feedback(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.side_effect = [
            (Action("done", object_id="body-5", goal_xy_cm=(60, 8)),),
            (Action("done", object_id="body-5", goal_xy_cm=(58, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        with patch.object(harness, "STRICT_PLACEMENT_TOLERANCE_CM", 5.0):
            result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn(
            "outside the task's 5 cm tolerance; expected goal (54, 8) cm within 5 cm",
            feedback)
        verify_placement.assert_called_once_with(
            self.sim, "blue-cube", (54., 8.), tolerance_cm=5.0)
        self.assertEqual(harness.STRICT_PLACEMENT_TOLERANCE_CM, STRICT_PLACEMENT_TOLERANCE_CM)

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_rejected_grasp_is_reported_to_model_and_loop_recovers(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        self.sim.execute.return_value = ActionResult(
            False, "grasp failed: gripper closed without contacting a scene object"
        )
        choose_action.side_effect = [
            (Action("gripper", state="closed"),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")
        action_results = []

        result = harness.run_episode(
            "place the blue cube", max_turns=2, on_action_result=lambda turn, action, result: action_results.append(
                (turn, action, result)
            ),
        )

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        self.assertIn("grasp failed", choose_action.call_args_list[1].args[2][-1])
        self.assertEqual(len(action_results), 1)
        self.assertFalse(action_results[0][2].accepted)
        self.assertIn("grasp failed", action_results[0][2].detail)
        verify_placement.assert_called_once()
        self.sim.close.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_ik_rejection_is_feedback_before_replanning(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        self.sim.execute.return_value = ActionResult(
            False, "move failed: end-effector position error 4.4 cm exceeds 2.0 cm"
        )
        choose_action.side_effect = [
            (Action("move", 22, 22, 15),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        self.assertIn("4.4 cm exceeds 2.0 cm", choose_action.call_args_list[1].args[2][-1])
        verify_placement.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_failed_physics_verification_is_feedback_before_replanning(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.side_effect = [
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.side_effect = [
            PlacementVerification(False, False, False, True, True, 12., "placement failed: released, at target"),
            PlacementVerification(True, True, True, True, True, 0., "placement verified"),
        ]

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        self.assertEqual(verify_placement.call_count, 2)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn("placement failed: released, at target", feedback)
        self.assertIn("expected goal (54, 8) cm within 3 cm", feedback)
        self.assertNotIn("\n", feedback)

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_batch_executes_actions_in_order_then_requests_fresh_observation(
        self, from_scenario, perceive, choose_actions, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_actions.side_effect = [
            (Action("move", 20, 20, 15), Action("gripper", state="closed"), Action("move", 20, 20, 5)),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        self.sim.execute.return_value = ActionResult(True, "accepted")
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")
        action_results = []

        result = harness.run_episode(
            "pick and place blue", max_turns=2,
            on_action_result=lambda turn, action, action_result: action_results.append((turn, action)),
        )

        self.assertTrue(result.success)
        self.assertEqual([call.args[0] for call in self.sim.execute.call_args_list], [
            Action("move", 20, 20, 15), Action("gripper", state="closed"), Action("move", 20, 20, 5),
        ])
        self.assertEqual([item[0] for item in action_results], [1, 1, 1])
        self.assertEqual(perceive.call_count, 2)
        self.assertEqual(choose_actions.call_count, 2)
        self.assertFalse(choose_actions.call_args_list[0].kwargs["force_single"])
        self.assertFalse(choose_actions.call_args_list[1].kwargs["force_single"])
        verify_placement.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_batch_stops_after_rejection_then_requires_single_step_recovery(
        self, from_scenario, perceive, choose_actions, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        plans = [
            (Action("move", 20, 20, 15), Action("gripper", state="closed"), Action("move", 54, 8, 15)),
            (Action("gripper", state="open"),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        policy_calls = []

        def choose_plan(task, observation, history, **kwargs):
            policy_calls.append((tuple(history), kwargs["force_single"]))
            return plans[len(policy_calls) - 1]

        choose_actions.side_effect = choose_plan
        self.sim.execute.side_effect = [
            ActionResult(True, "approached"),
            ActionResult(False, "empty grasp"),
            ActionResult(True, "gripper opened"),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("pick and place blue", max_turns=3)

        self.assertTrue(result.success)
        self.assertEqual(self.sim.execute.call_count, 3)
        self.assertEqual(choose_actions.call_count, 3)
        self.assertTrue(policy_calls[1][1])
        recovery_history = policy_calls[1][0]
        self.assertIn("empty grasp", recovery_history[-1])
        self.assertIn("approached", recovery_history[-2])
        self.assertFalse(policy_calls[2][1])
        verify_placement.assert_called_once()

    @patch.object(harness, "choose_actions", side_effect=RuntimeError("OpenCode vision action request failed after 3 attempts: timeout"))
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_provider_failure_remains_terminal(self, from_scenario, perceive, choose_action):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation

        with self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
            harness.run_episode("place the blue cube", max_turns=3)

        choose_action.assert_called_once()
        self.sim.close.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_rejected_completion_claim_is_feedback_before_replanning(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.side_effect = [
            (Action("done", object_id="body-5", goal_xy_cm=(20, 20)),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")
        action_results = []

        result = harness.run_episode(
            "place the blue cube", max_turns=2, on_action_result=lambda turn, action, action_result: action_results.append(
                (turn, action, action_result)
            ),
        )

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn("outside the task's 3 cm tolerance", feedback)
        self.assertIn("expected goal (54, 8) cm within 3 cm", feedback)
        self.assertNotIn("\n", feedback)
        self.assertEqual(len(action_results), 1)
        self.assertFalse(action_results[0][2].accepted)
        verify_placement.assert_called_once()

    @patch.object(harness, "make_scenario")
    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_done_claim_feedback_discloses_custom_scene_goal_not_native_goal(
        self, from_scenario, perceive, choose_action, verify_placement, make_scenario
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        make_scenario.return_value = Scenario(
            "two_object_sort",
            (("blue-cube", "blue", 28, 18, 5),),
            "blue-cube",
            (10.0, 20.0),
        )
        choose_action.side_effect = [
            (Action("done", object_id="body-5", goal_xy_cm=(20, 20)),),
            (Action("done", object_id="body-5", goal_xy_cm=(10, 20)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        feedback = choose_action.call_args_list[1].args[2][-1]
        tol = f"{STRICT_PLACEMENT_TOLERANCE_CM:g}"
        self.assertIn(f"outside the task's {tol} cm tolerance", feedback)
        self.assertIn(f"expected goal (10, 20) cm within {tol} cm", feedback)
        self.assertNotIn("(54, 8)", feedback)
        self.assertNotIn("\n", feedback)
        verify_placement.assert_called_once()
        self.sim.close.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_wrong_object_completion_claim_feedback_discloses_expected_goal(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.side_effect = [
            (Action("done", object_id="body-6", goal_xy_cm=(54, 8)),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn("task target is body-5", feedback)
        self.assertIn("expected goal (54, 8) cm within 3 cm", feedback)
        self.assertNotIn("\n", feedback)
        verify_placement.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_wrong_object_completion_claim_with_occluded_target_does_not_name_it(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        obs_without_target = SimpleNamespace(
            frame=SimpleNamespace(frame_id=4),
            objects=(SimpleNamespace(color="red", segmentation_id=6, x_cm=30., y_cm=30., height_cm=5.),),
        )
        perceive.side_effect = [obs_without_target, self.observation]
        choose_action.side_effect = [
            (Action("done", object_id="body-6", goal_xy_cm=(54, 8)),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn("completion claim named body-6", feedback)
        self.assertIn(
            "target is not currently visible — re-observe/re-identify from camera views", feedback)
        self.assertIn("expected goal (54, 8) cm within 3 cm", feedback)
        self.assertNotIn("task target is", feedback)
        self.assertNotIn("body-5", feedback)
        self.assertNotIn("\n", feedback)
        verify_placement.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_wrong_object_claim_names_depth_invalid_but_perceived_target(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        obs_with_depth_invalid_target = SimpleNamespace(
            frame=SimpleNamespace(frame_id=4),
            objects=(
                SimpleNamespace(color="red", segmentation_id=6, x_cm=30., y_cm=30., height_cm=5., depth_valid=True),
                SimpleNamespace(color="blue", segmentation_id=5, x_cm=20., y_cm=20., height_cm=5., depth_valid=False),
            ),
        )
        perceive.side_effect = [obs_with_depth_invalid_target, self.observation]
        choose_action.side_effect = [
            (Action("done", object_id="body-6", goal_xy_cm=(54, 8)),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn("task target is body-5", feedback)
        self.assertIn("expected goal (54, 8) cm within 3 cm", feedback)
        verify_placement.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_completion_claim_without_object_or_goal_discloses_expected_goal(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.side_effect = [
            (Action("done"),),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")

        result = harness.run_episode("place the blue cube", max_turns=2)

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        feedback = choose_action.call_args_list[1].args[2][-1]
        self.assertIn("did not include an object id and target", feedback)
        self.assertIn("expected goal (54, 8) cm within 3 cm", feedback)
        self.assertNotIn("\n", feedback)
        verify_placement.assert_called_once()

    @patch.object(harness, "verify_placement")
    @patch.object(harness, "choose_actions")
    @patch.object(harness, "perceive")
    @patch.object(harness.TableSim, "from_scenario")
    def test_invalid_model_action_is_feedback_before_replanning(
        self, from_scenario, perceive, choose_action, verify_placement
    ):
        from_scenario.return_value = self.sim
        perceive.return_value = self.observation
        choose_action.side_effect = [
            RuntimeError("model returned an invalid action: unsupported action"),
            (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),),
        ]
        verify_placement.return_value = PlacementVerification(True, True, True, True, True, 0., "placement verified")
        action_results = []

        result = harness.run_episode(
            "place the blue cube", max_turns=2, on_action_result=lambda turn, action, action_result: action_results.append(
                (turn, action, action_result)
            ),
        )

        self.assertTrue(result.success)
        self.assertEqual(choose_action.call_count, 2)
        self.assertIn("invalid action", choose_action.call_args_list[1].args[2][-1])
        self.assertIsNone(action_results[0][1])
        self.assertFalse(action_results[0][2].accepted)
        verify_placement.assert_called_once()

    def test_harness_rejects_text_only_candidate_before_opening_simulator(self):
        with patch.object(harness.TableSim, "from_scenario") as from_scenario:
            with self.assertRaisesRegex(ValueError, "RGB image input"):
                harness.run_episode("pick blue", model_supports_image=False)
            from_scenario.assert_not_called()


if __name__ == "__main__":
    unittest.main()
