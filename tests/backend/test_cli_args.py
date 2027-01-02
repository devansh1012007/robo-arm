"""CLI argument-validation tests.

Every case exits via ``parser.error``/``--help`` before any simulator or
model path runs, so these stay headless, offline, and fast.
"""
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from roboarm import cli


class CliArgumentTests(unittest.TestCase):
    def assert_main_exits(self, argv, code, main=cli.main):
        stderr = io.StringIO()
        with patch("sys.argv", ["roboarm.cli", *argv]):
            with redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as caught:
                    main()
        self.assertEqual(caught.exception.code, code)
        return stderr.getvalue()

    def help_text(self, argv, main=cli.main):
        stdout = io.StringIO()
        with patch("sys.argv", ["prog", *argv]):
            with redirect_stdout(stdout):
                with self.assertRaises(SystemExit) as caught:
                    main()
        self.assertEqual(caught.exception.code, 0)
        return stdout.getvalue()

    def test_help_exits_zero_without_starting_a_run(self):
        stdout = self.help_text(["--help"])
        self.assertIn("--evaluate-catalog", stdout)
        self.assertIn("--sim-backend {pybullet,coppeliasim}", stdout)
        self.assertIn("ROBOARM_SIM_BACKEND", stdout)

    def test_unknown_sim_backend_is_rejected_by_argparse_on_every_entry_point(self):
        from benchmarks import evaluation as benchmark_evaluation
        from benchmarks import live_evaluation as benchmark_live
        from roboarm import harness

        for main, label in ((cli.main, "roboarm.cli"), (harness.main, "roboarm.harness"),
                            (benchmark_evaluation.main, "benchmarks.evaluation"),
                            (benchmark_live.main, "benchmarks.live_evaluation")):
            with self.subTest(entry_point=label):
                # --help lists the flag and its choices without any run.
                self.assertIn("--sim-backend {pybullet,coppeliasim}", self.help_text(["--help"], main))
                message = self.assert_main_exits(["--sim-backend", "vortex"], 2, main)
                self.assertIn("invalid choice: 'vortex'", message)

    def test_max_turns_must_be_positive(self):
        message = self.assert_main_exits(["--max-turns", "0"], 2)
        self.assertIn("max-turns must be positive", message)

    def test_variation_cm_must_be_within_bounds(self):
        for value in ("-1", "6.5"):
            with self.subTest(value=value):
                message = self.assert_main_exits(["--variation-cm", value], 2)
                self.assertIn("variation-cm must be between 0 and 6", message)

    def test_max_tasks_must_be_positive(self):
        message = self.assert_main_exits(["--max-tasks", "0"], 2)
        self.assertIn("max-tasks must be positive", message)

    def test_evaluate_catalog_rejects_model_flag(self):
        message = self.assert_main_exits(["--evaluate-catalog", "--model"], 2)
        self.assertIn("--evaluate-catalog is offline; omit --model", message)

    def test_unknown_scenario_is_rejected_by_argparse(self):
        self.assert_main_exits(["--scenario", "not-a-scenario"], 2)


if __name__ == "__main__":
    unittest.main()
