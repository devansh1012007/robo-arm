"""Focused coverage for the native manipulation evaluation catalog."""
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch

from roboarm.evaluation import evaluate_scenario, run_catalog
from roboarm.scenarios import make_scenario, scenario_names
from roboarm.types import ActionResult


class EvaluationSuiteTests(unittest.TestCase):
    def test_added_scenes_are_deterministic_and_have_distinct_task_shapes(self):
        self.assertEqual(len(scenario_names()), 7)
        for name in ("edge_to_edge", "dense_cluster", "height_variety"):
            first = make_scenario(name, seed=31, variation_cm=2)
            self.assertEqual(first, make_scenario(name, seed=31, variation_cm=2))
            self.assertGreaterEqual(len(first.objects), 4)
        edge = make_scenario("edge_to_edge")
        self.assertLess(edge.objects[0][2], 12)
        cluster = make_scenario("dense_cluster")
        self.assertLess(cluster.objects[1][2] - cluster.objects[0][2], 10)
        heights = {obj[4] for obj in make_scenario("height_variety").objects}
        self.assertGreater(max(heights) - min(heights), 5)

    def test_outcome_reports_each_manipulation_stage_and_termination(self):
        outcome = evaluate_scenario("two_object_sort")
        self.assertTrue(outcome.terminated)
        self.assertEqual(outcome.action_count, 6)
        # Deterministic scripted episode: all manipulation stages succeed.
        self.assertTrue(outcome.success)
        self.assertTrue(outcome.grasped)
        self.assertTrue(outcome.released)
        self.assertTrue(outcome.placed)
        self.assertEqual(outcome.detail, "grasped, released, and placed within tolerance")
        self.assertEqual(len(outcome.trace), outcome.action_count)
        self.assertEqual(outcome.trace[-1].as_dict()["action"], {"kind": "gripper", "state": "open"})
        json.dumps([event.as_dict() for event in outcome.trace])

    def test_action_budget_is_bounded_and_reported(self):
        outcome = evaluate_scenario("two_object_sort", max_actions=2)
        self.assertFalse(outcome.terminated)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.action_count, 2)
        self.assertIn("budget exhausted", outcome.detail)
        self.assertEqual(len(outcome.trace), 2)
        self.assertTrue(all(event.accepted for event in outcome.trace))
        with self.assertRaises(ValueError):
            evaluate_scenario("two_object_sort", max_actions=0)

    def test_rejected_and_invisible_paths_keep_accurate_traces(self):
        with patch("roboarm.evaluation.TableSim.execute", return_value=ActionResult(False, "blocked")) as execute:
            rejected = evaluate_scenario("two_object_sort")
        # The patched method on the default PyBullet path was the one used.
        execute.assert_called_once()
        self.assertEqual(len(rejected.trace), 1)
        self.assertFalse(rejected.trace[0].accepted)
        self.assertEqual(rejected.trace[0].detail, "blocked")

        with patch("roboarm.evaluation.perceive", return_value=SimpleNamespace(objects=())):
            invisible = evaluate_scenario("two_object_sort")
        self.assertFalse(invisible.success)
        self.assertEqual(invisible.action_count, 0)
        self.assertEqual(invisible.trace, ())

    def test_catalog_reports_per_stage_for_every_selected_scene(self):
        outcomes = run_catalog(max_tasks=2)
        self.assertEqual(len(outcomes), 2)
        self.assertTrue(all(item.distance_cm is not None for item in outcomes))
        self.assertTrue(all(item.terminated for item in outcomes))


if __name__ == "__main__":
    unittest.main()
