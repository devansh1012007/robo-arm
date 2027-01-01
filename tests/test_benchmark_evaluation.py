"""Tests for repeated-seed native RoboArm evaluation reports."""
import unittest
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from benchmarks.evaluation import evaluate_matrix
from roboarm.evaluation import TaskOutcome
from roboarm.scenarios import scenario_names


def outcome(scenario, seed, success, detail):
    return TaskOutcome(scenario, seed, "blue-cube", success, success, success,
                       success, True, 6, 1.0 if success else None, detail)


# Stand-in signature sentinel. The fake ``run_one`` deliberately defaults its
# ``sim_factory``/``sim_backend`` parameters to this object rather than
# ``None``: ``evaluate_matrix`` must actively FORWARD both keyword arguments,
# and a ``None`` default would let a regression that drops the forward (the
# episode then silently sees the default) pass unnoticed.
_UNSET = object()


class BenchmarkEvaluationTests(unittest.TestCase):
    def test_matrix_preserves_order_and_counts_every_failure(self):
        names = ("two_object_sort", "dense_cluster")
        seeds = (7, 9)
        forwarded = []

        def run_one(name, *, seed, variation_cm, max_actions, sim_factory=_UNSET, sim_backend=_UNSET):
            forwarded.append((sim_factory, sim_backend))
            success = (name, seed) in {(names[0], seeds[0]), (names[1], seeds[0])}
            return outcome(name, seed, success, "ok" if success else "reach failure")

        with patch("benchmarks.evaluation.evaluate_scenario", side_effect=run_one), \
                patch("roboarm.settings.load_local_env"), patch.dict(os.environ):
            # No backend preselected by the environment or a repo-root .env.
            os.environ.pop("ROBOARM_SIM_BACKEND", None)
            report = evaluate_matrix(names, seeds, variation_cm=2, max_actions=6)
            explicit = evaluate_matrix(names, seeds, variation_cm=2, max_actions=6, sim_backend="pybullet")

        # Every episode reaches the stand-in with both arguments explicitly
        # forwarded: no factory and the unset backend on the default path
        # (matching ``run_catalog``), and the caller's backend name as given.
        self.assertEqual(forwarded, [(None, None)] * 4 + [(None, "pybullet")] * 4)
        self.assertEqual(report.environment["sim_backend"], "pybullet")
        self.assertEqual(explicit.environment, report.environment)
        self.assertEqual([(item.scenario, item.seed) for item in report.episodes],
                         [(name, seed) for name in names for seed in seeds])
        self.assertEqual((report.episode_count, report.success_count, report.failure_count), (4, 2, 2))
        self.assertEqual(report.success_rate, 0.5)
        self.assertEqual([item.success_rate for item in report.tasks], [0.5, 0.5])
        self.assertEqual([item.failure_details for item in report.tasks],
                         [("reach failure",), ("reach failure",)])

    def test_real_single_pair_keeps_episode_details(self):
        report = evaluate_matrix(("two_object_sort",), (0,))
        episode, task = report.episodes[0], report.tasks[0]
        self.assertEqual(report.episodes[0].scenario, "two_object_sort")
        self.assertEqual(episode.seed, 0)
        self.assertEqual((report.episode_count, report.success_count, report.failure_count), (1, 1, 0))
        self.assertEqual((task.episode_count, task.success_count, task.failure_count), (1, 1, 0))
        self.assertEqual(task.failure_details, ())
        self.assertTrue(episode.success)
        self.assertTrue(episode.grasped)
        self.assertTrue(episode.released)
        self.assertTrue(episode.placed)
        self.assertTrue(episode.terminated)
        self.assertEqual(episode.action_count, 6)
        self.assertEqual(episode.detail, "grasped, released, and placed within tolerance")
        self.assertEqual(len(episode.trace), episode.action_count)
        serialized = json.dumps(report, default=lambda item: item.__dict__)
        self.assertIn('"accepted"', serialized)

    def test_cli_can_persist_replayable_report_json(self):
        from benchmarks.evaluation import main

        with tempfile.TemporaryDirectory() as tempdir:
            output = Path(tempdir) / "report.json"
            args = ["benchmarks.evaluation", "--scenario", "two_object_sort", "--json-output", str(output)]
            with patch.object(sys, "argv", args):
                main()
            contents = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(contents["episode_count"], 1)
        self.assertEqual(len(contents["episodes"][0]["trace"]), contents["episodes"][0]["action_count"])

    def test_rejects_empty_unknown_duplicate_and_invalid_parameters(self):
        known = scenario_names()[0]
        cases = (
            ((), (0,), {}),
            ((known,), (), {}),
            (("unknown",), (0,), {}),
            ((known, known), (0,), {}),
            ((known,), (0, 0), {}),
            ((known,), (True,), {}),
            ((known,), (0,), {"variation_cm": float("nan")}),
            ((known,), (0,), {"max_actions": 0}),
        )
        for scenarios, seeds, kwargs in cases:
            with self.subTest(scenarios=scenarios, seeds=seeds, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    evaluate_matrix(scenarios, seeds, **kwargs)


if __name__ == "__main__":
    unittest.main()
