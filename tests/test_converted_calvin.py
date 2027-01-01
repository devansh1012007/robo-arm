"""Tests for CALVIN instruction probes routed through RoboArm's agentic matrix."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from benchmarks.converted.calvin_agentic import (
    CALVIN_AGENTIC_CASES,
    adapted_task,
    get_case,
    harness_gold,
    main,
    run_calvin_agentic_cases,
)
from benchmarks.model_catalog import ModelCandidate
from roboarm.settings import MODEL


def _text_candidate(model_id="text-model"):
    return ModelCandidate(model_id, model_id, ("text",), True, 0.0, 0.0)


class ConvertedCalvinTests(unittest.TestCase):
    def test_supported_source_instructions_and_gold_are_explicit(self):
        self.assertEqual(set(CALVIN_AGENTIC_CASES), {
            "lift_blue_block_table", "lift_red_block_table",
        })
        for case_id, expected_color in (("lift_blue_block_table", "blue"),
                                        ("lift_red_block_table", "red")):
            case = get_case(case_id)
            self.assertEqual(case.color, expected_color)
            self.assertIn("0.05 m", case.source_task)
            gold = harness_gold(case_id)
            self.assertEqual(gold["source_benchmark"], "CALVIN")
            self.assertEqual(gold["source_case"], case_id)
            self.assertFalse(gold["official_calvin_score"])
            self.assertIn("released within 3 cm", gold["adapted_success_rule"])

    def test_prompt_preserves_source_instruction_and_adds_harness_goal(self):
        prompt = adapted_task("lift_blue_block_table", seed=4)
        self.assertIn('"grasp and lift the blue block."', prompt)
        self.assertIn("place it at x=54.0 cm, y=8.0 cm", prompt)
        self.assertIn("release and stable placement", prompt)

    def test_agentic_matrix_passes_adapted_cases_to_model_callback_and_saves_gold(self):
        seen = []

        def fake_episode_runner(**kwargs):
            seen.append(kwargs)
            return {"success": True, "detail": "fake verified placement"}

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_calvin_agentic_cases(
                case_ids=("lift_blue_block_table", "lift_red_block_table"),
                model_id="fake-chat-model", seeds=(7,), artifact_root=tempdir,
                include_image=True, episode_runner=fake_episode_runner,
            )
            self.assertEqual(len(report.episodes), 2)
            self.assertEqual([call["scenario"] for call in seen], [
                "lift_blue_block_table", "lift_red_block_table",
            ])
            self.assertTrue(all(call["include_image"] is True for call in seen))
            self.assertTrue(all("CALVIN reference instruction" in call["task"] for call in seen))
            self.assertTrue(all("place it at x=54.0 cm, y=8.0 cm" in call["task"] for call in seen))
            self.assertTrue(all(call["max_turns"] == 12 for call in seen))
            manifests = [json.loads((Path(item.artifact_dir) / "manifest.json").read_text())
                         for item in report.episodes]
            goldens = [json.loads((Path(item.artifact_dir) / "golden.json").read_text())
                       for item in report.episodes]
            self.assertEqual([manifest["scenario"] for manifest in manifests], [
                "lift_blue_block_table", "lift_red_block_table",
            ])
            self.assertEqual([manifest["task"] for manifest in manifests], [call["task"] for call in seen])
            self.assertEqual([item.success for item in report.episodes], [True, True])
            self.assertTrue(all(not golden["official_calvin_score"] for golden in goldens))
            self.assertEqual([golden["source_case"] for golden in goldens], [
                "lift_blue_block_table", "lift_red_block_table",
            ])

    def test_unsupported_calvin_task_is_rejected_instead_of_mis_scored(self):
        with self.assertRaisesRegex(ValueError, "supported"):
            get_case("open_drawer")
        with self.assertRaisesRegex(ValueError, "supported"):
            run_calvin_agentic_cases(case_ids=("turn_on_led",), episode_runner=lambda **_: {"success": True})


    def test_main_rejects_text_only_model_before_run(self):
        stderr = io.StringIO()
        with patch("benchmarks.converted.common.discover_free_models",
                   return_value=(_text_candidate(),)), \
                patch("benchmarks.converted.calvin_agentic.run_calvin_agentic_cases") as run_mock, \
                patch.object(sys, "argv", ["prog", "--model", "text-model"]), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("text-only", stderr.getvalue())
        self.assertIn("text-model", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertEqual(run_mock.call_count, 0)

    def test_main_default_model_shortcut_skips_discovery(self):
        discover = Mock(side_effect=URLError("catalog down"))
        run_mock = Mock(return_value=SimpleNamespace(episodes=()))
        with patch("benchmarks.converted.common.discover_free_models", discover), \
                patch("benchmarks.converted.calvin_agentic.run_calvin_agentic_cases", run_mock), \
                patch.object(sys, "argv", ["prog"]):
            main()
        self.assertEqual(discover.call_count, 0)
        self.assertEqual(run_mock.call_count, 1)
        self.assertEqual(run_mock.call_args.kwargs["model_id"], MODEL)


if __name__ == "__main__":
    unittest.main()
