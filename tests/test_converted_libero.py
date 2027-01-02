import contextlib
import io
import unittest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import URLError

from benchmarks.converted.common import write_golden_sidecars
from benchmarks.converted.libero_agentic import (
    LIBERO_CASES,
    UNSUPPORTED_CASES,
    get_case,
    main,
    run_case,
)
from benchmarks.model_catalog import ModelCandidate
from roboarm.scenarios import make_scenario
from roboarm.settings import MODEL


def _text_candidate(model_id="text-model"):
    return ModelCandidate(model_id, model_id, ("text",), True, 0.0, 0.0)


class ConvertedLiberoTests(unittest.TestCase):
    def test_supported_cases_have_roboarm_prompt_and_oracle_golden(self):
        for case in LIBERO_CASES:
            with self.subTest(case=case.case_id):
                self.assertIn("blue cube", case.adapted_instruction)
                self.assertIn("54", case.adapted_instruction)
                self.assertEqual(case.scenario, "two_object_sort")
                self.assertEqual(case.golden.target_id, "blue-cube")
                self.assertEqual(case.golden.goal_xy_cm, (54.0, 8.0))
                self.assertTrue(case.golden.requires_release)
                self.assertTrue(case.golden.requires_on_table)
                self.assertTrue(case.golden.requires_stationary)
                native_scene = make_scenario(case.scenario, seed=0, variation_cm=0)
                self.assertEqual(native_scene.target_id, case.golden.target_id)
                self.assertEqual(native_scene.goal_xy_cm, case.golden.goal_xy_cm)

    def test_unsupported_articulated_and_multi_stage_cases_are_explicit(self):
        for case in UNSUPPORTED_CASES:
            with self.subTest(case=case.case_id):
                with self.assertRaisesRegex(ValueError, "unsupported"):
                    get_case(case.case_id)

    def test_golden_sidecar_keys_sorted_and_parsed_identical(self):
        # #170.2: write_golden_sidecars emits sorted keys; the parsed
        # content is identical regardless of input insertion order.
        golden = {"zeta": 1, "alpha": {"y": 2, "x": 3}, "middle": [3, 2, 1]}
        with TemporaryDirectory() as temp_dir:
            report = SimpleNamespace(
                episodes=[SimpleNamespace(artifact_dir=temp_dir)])
            write_golden_sidecars(report, lambda _episode: golden)
            text = (Path(temp_dir) / "golden.json").read_text()
        self.assertEqual(json.loads(text), golden)
        self.assertEqual(text, json.dumps(golden, indent=2, sort_keys=True) + "\n")

    def test_adapter_sends_translated_prompt_through_live_harness_contract(self):
        calls = []

        def episode_runner(**kwargs):
            calls.append(kwargs)
            return {"success": True, "oracle": "mocked RoboArm placement"}

        with TemporaryDirectory() as temp_dir:
            report = run_case(
                "object_alphabet_soup_basket", seed=7, max_turns=12,
                model_id="muse-ember-1.1", episode_runner=episode_runner,
                artifact_root=temp_dir,
            )
            golden_path = Path(report.episodes[0].artifact_dir) / "golden.json"
            golden = json.loads(golden_path.read_text())

            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0]["include_image"])
            self.assertEqual(calls[0]["model_id"], "muse-ember-1.1")
            self.assertEqual(calls[0]["scenario"], "two_object_sort")
            self.assertEqual(calls[0]["seed"], 7)
            self.assertEqual(calls[0]["max_turns"], 12)
            self.assertIn("blue cube", calls[0]["task"])
            self.assertFalse(golden["official_libero_score"])
            self.assertEqual(golden["expected_target_id"], "blue-cube")
            self.assertEqual(golden["expected_goal_xy_cm"], [54.0, 8.0])
            self.assertEqual(report.success_rate_by_model, {"libero-adapted:object_alphabet_soup_basket:muse-ember-1.1": 1.0})


    def test_main_rejects_text_only_model_before_run_case(self):
        stderr = io.StringIO()
        with patch("benchmarks.converted.common.discover_free_models",
                   return_value=(_text_candidate(),)), \
                patch("benchmarks.converted.libero_agentic.run_case") as run_case_mock, \
                patch.object(sys, "argv", ["prog", "--model", "text-model"]), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("text-only", stderr.getvalue())
        self.assertIn("text-model", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertEqual(run_case_mock.call_count, 0)

    def test_main_default_model_shortcut_skips_discovery(self):
        discover = Mock(side_effect=URLError("catalog down"))
        run_case_mock = Mock(return_value=SimpleNamespace(
            success_rate_by_model={}, episodes=(), run_id="test"))
        with patch("benchmarks.converted.common.discover_free_models", discover), \
                patch("benchmarks.converted.libero_agentic.run_case", run_case_mock), \
                patch.object(sys, "argv", ["prog"]):
            main()
        self.assertEqual(discover.call_count, 0)
        self.assertEqual(run_case_mock.call_count, 1)
        self.assertEqual(run_case_mock.call_args.kwargs["model_id"], MODEL)


    def test_run_case_without_image_input_is_rejected_before_runner(self):
        calls = []

        def episode_runner(**kwargs):
            calls.append(kwargs)
            return {"success": True}

        with TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "image input is required"):
                run_case("object_alphabet_soup_basket", include_image=False,
                         episode_runner=episode_runner, artifact_root=temp_dir)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
