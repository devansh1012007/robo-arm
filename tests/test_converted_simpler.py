import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from benchmarks.converted.simpler_agentic import (
    SURROGATE_CASES,
    UNSUPPORTED_TASKS,
    get_case,
    golden_answer,
    main,
    run_case,
)
from benchmarks.model_catalog import ModelCandidate
from roboarm.settings import MODEL


def _text_candidate(model_id="text-model"):
    return ModelCandidate(model_id, model_id, ("text",), True, 0.0, 0.0)


class SimplerAgenticAdapterTests(unittest.TestCase):
    def test_surrogate_cases_match_native_scene_goldens(self):
        for task_id, case in SURROGATE_CASES.items():
            with self.subTest(task_id=task_id):
                self.assertEqual(case.source_task_id, task_id)
                self.assertIn(case.scenario, ("two_object_sort", "four_object_clutter"))
                self.assertEqual(case.target_id, "blue-cube")
                self.assertEqual(case.expected_goal_xy_cm, (54.0, 8.0))
                self.assertIn("RoboArm surrogate", case.prompt)

    def test_unsupported_benchmark_tasks_are_rejected_with_reason(self):
        for task_id, reason in UNSUPPORTED_TASKS.items():
            with self.subTest(task_id=task_id):
                with self.assertRaisesRegex(ValueError, reason.split(" ")[0]):
                    get_case(task_id)

    def test_golden_answer_is_the_physics_contract_not_model_claim(self):
        answer = golden_answer("google_robot_pick_coke_can")
        self.assertTrue(answer["surrogate"])
        self.assertEqual(answer["target_id"], "blue-cube")
        self.assertEqual(answer["goal_xy_cm"], [54.0, 8.0])
        self.assertTrue(answer["must_be_released"])
        self.assertTrue(answer["must_be_on_table"])
        self.assertTrue(answer["must_be_stationary"])
        self.assertEqual(answer["max_goal_distance_cm"], 3.0)

    def test_run_case_routes_prompt_and_case_to_live_harness(self):
        calls = []

        def episode_runner(**kwargs):
            calls.append(kwargs)
            return {"success": True, "oracle": "mocked RoboArm placement"}

        with TemporaryDirectory() as temp_dir:
            report = run_case(
                "google_robot_pick_object",
                model_id="test-model", seed=7, variation_cm=1.5, max_turns=9,
                modality="rgb+sensor_summary",
                episode_runner=episode_runner, artifact_root=temp_dir,
            )
            golden_path = Path(report.episodes[0].artifact_dir) / "golden.json"
            golden = json.loads(golden_path.read_text())

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["model_id"], "test-model")
            self.assertEqual(calls[0]["scenario"], "four_object_clutter")
            self.assertEqual(calls[0]["seed"], 7)
            self.assertEqual(calls[0]["variation_cm"], 1.5)
            self.assertEqual(calls[0]["max_turns"], 9)
            self.assertTrue(calls[0]["include_image"])
            self.assertIn("google_robot_pick_object", calls[0]["task"])
            self.assertEqual(report.success_rate_by_model, {"test-model": 1.0})
            self.assertTrue(golden["surrogate"])
            self.assertEqual(golden["target_id"], "blue-cube")
            self.assertEqual(golden["goal_xy_cm"], [54.0, 8.0])


    def test_main_rejects_text_only_model_before_run_case(self):
        stderr = io.StringIO()
        with patch("benchmarks.converted.common.discover_free_models",
                   return_value=(_text_candidate(),)), \
                patch("benchmarks.converted.simpler_agentic.run_case") as run_case_mock, \
                patch.object(sys, "argv", ["prog", "--model", "text-model"]), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("text-only", stderr.getvalue())
        self.assertIn("text-model", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertEqual(run_case_mock.call_count, 0)

    def test_main_default_model_shortcut_passes_canonical_modality(self):
        discover = Mock(side_effect=URLError("catalog down"))
        run_case_mock = Mock(return_value=SimpleNamespace(
            episodes=(), success_rate_by_model={}))
        with patch("benchmarks.converted.common.discover_free_models", discover), \
                patch("benchmarks.converted.simpler_agentic.run_case", run_case_mock), \
                patch.object(sys, "argv", ["prog"]):
            main()
        self.assertEqual(discover.call_count, 0)
        self.assertEqual(run_case_mock.call_count, 1)
        self.assertEqual(run_case_mock.call_args.kwargs["model_id"], MODEL)
        self.assertEqual(run_case_mock.call_args.kwargs["modality"], "rgb+sensor_summary")


if __name__ == "__main__":
    unittest.main()
