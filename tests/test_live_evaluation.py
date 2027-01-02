"""Artifact and matrix tests for live model evaluation (no network calls)."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from dataclasses import dataclass
from http.client import HTTPException
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import numpy as np

from benchmarks.live_evaluation import (
    EpisodeArtifacts, _matrix_estimate, _safe_component, _termination_category,
    _write_summary, main as live_main, run_live_matrix,
)
from benchmarks.model_catalog import ModelCandidate
from roboarm.settings import MODEL, ModelRequestPolicy, model_request_policy
from roboarm.types import Action, ActionResult


@dataclass(frozen=True)
class FakeObjectEstimate:
    object_id: str
    color: str
    x_cm: float
    y_cm: float
    height_cm: float
    width_cm: float
    confidence: float
    depth_valid: bool
    segmentation_id: int


def observation(frame_id=1, auxiliary_frames=()):
    camera = SimpleNamespace(
        width=2, height=2, near_m=.01, far_m=2., eye_m=(0., 0., 1.),
        target_m=(0., 0., 0.), view_matrix=(), projection_matrix=(), fov_deg=60.,
        table_z_m=.6, workspace_origin_m=(.15, -.3),
    )
    frame = SimpleNamespace(frame_id=frame_id, captured_at=1.5,
                            rgb=np.zeros((2, 2, 3), dtype=np.uint8),
                            depth_m=np.ones((2, 2), dtype=np.float32),
                            segmentation_ids=np.zeros((2, 2), dtype=np.int32), camera=camera,
                            auxiliary_frames=tuple(auxiliary_frames))
    obj = FakeObjectEstimate("blue-cube", "blue", 10., 20., 5., 5., .9, True, 5)
    return SimpleNamespace(frame=frame, objects=(obj,))


def _all_artifact_text(root):
    """Concatenated text of every .json/.jsonl under ``root`` (.npz excluded)."""
    texts = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix in (".json", ".jsonl"):
            texts.append(path.read_text(encoding="utf-8"))
    return "\n".join(texts)


class LiveEvaluationTests(unittest.TestCase):
    def test_artifacts_store_sensor_arrays_and_sanitized_events(self):
        with tempfile.TemporaryDirectory() as tempdir:
            artifacts = EpisodeArtifacts(Path(tempdir) / "episode", {"model_id": "fake"})
            camera = SimpleNamespace(
                width=1, height=1, near_m=.01, far_m=.8, eye_m=(.1, .2, .3),
                target_m=(.1, .2, .2), view_matrix=(1.,), projection_matrix=(2.,),
                fov_deg=78., table_z_m=.6, workspace_origin_m=(.15, -.3),
            )
            wrist = SimpleNamespace(
                frame_id=7, captured_at=1.6, camera=camera,
                rgb=np.full((1, 1, 3), 4, dtype=np.uint8),
                depth_m=np.full((1, 1), .3, dtype=np.float32),
                segmentation_ids=np.full((1, 1), 5, dtype=np.int32),
            )
            saved = artifacts.record_observation(1, observation(auxiliary_frames=(wrist,)))
            artifacts.record_model_event(1, {"latency_s": .1, "raw_response": "{}", "usage": {"total_tokens": 9}})
            # Issue #58: credential-shaped events are sanitize-and-record
            # (redacted), never rejected -- this replaces the former
            # assertRaisesRegex(ValueError, "credentials") contract.
            artifacts.record_model_event(2, {"request": {"headers": {"authorization": "Plant58Headers999zz"}}})
            artifacts.finish(success=True, outcome={"success": True})

            with np.load(saved) as arrays:
                self.assertEqual(arrays["rgb"].shape, (2, 2, 3))
                self.assertEqual(arrays["depth_m"].shape, (2, 2))
                self.assertEqual(arrays["segmentation_ids"].shape, (2, 2))
                self.assertEqual(arrays["auxiliary_0_rgb"].shape, (1, 1, 3))
                self.assertEqual(arrays["auxiliary_0_depth_m"].shape, (1, 1))
                self.assertEqual(arrays["auxiliary_0_segmentation_ids"].shape, (1, 1))
            summary = json.loads(saved.with_suffix(".json").read_text())
            self.assertEqual(summary["auxiliary_cameras"][0]["frame_id"], 7)
            event_rows = [json.loads(line) for line in (Path(tempdir) / "episode" / "events.jsonl").read_text().splitlines()]
            self.assertEqual([row["kind"] for row in event_rows],
                             ["observation", "model_request", "model_request", "episode_end"])
            model_rows = [row for row in event_rows if row["kind"] == "model_request"]
            model_row = model_rows[0]
            self.assertEqual(
                (model_row["reasoning_present"], model_row["reasoning_format"], model_row["reasoning_readable"]),
                (False, None, False),
            )
            self.assertEqual(model_row["usage"]["total_tokens"], 9)
            # The credential-shaped second event recorded redacted, and counts.
            self.assertEqual(model_rows[1]["request"]["headers"], "[REDACTED]")
            self.assertNotIn("Plant58Headers999zz",
                             (Path(tempdir) / "episode" / "events.jsonl").read_text())
            result = json.loads((Path(tempdir) / "episode" / "result.json").read_text())
            self.assertEqual(result["model_requests"], 2)

    def test_model_event_reasoning_labelling(self):
        blob = "x" * 100
        opaque_event = {
            "response_message": {"reasoning_details": [{"type": "reasoning.encrypted", "data": blob}]},
            "reasoning_present": True,
        }
        cases = [
            ("opaque blob", opaque_event, (True, "reasoning_details", False)),
            ("readable bare string",
             {"response_message": {"reasoning_content": "I see the blue cube"}},
             (True, "reasoning_content", True)),
            ("readable nested text",
             {"response_message": {"reasoning_details": [{"text": "because the cube is visible"}]}},
             (True, "reasoning_details", True)),
            ("absent", {"raw_response": "{}"}, (False, None, False)),
            ("trace-flag only present spelling",
             {"reasoning_present": True}, (True, None, False)),
            # #139: session/chat ignore the response_ spelling entirely.
            ("trace-flag only response spelling",
             {"response_reasoning_present": True}, (False, None, False)),
            ("contradictory response spelling flags",
             {"reasoning_present": False, "response_reasoning_present": True},
             (False, None, False)),
            ("multi-key precedence",
             {"response_message": {
                 "reasoning_details": [{"type": "reasoning.encrypted", "data": blob}],
                 "reasoning_content": "txt",
             }},
             (True, "reasoning_content", True)),
            ("empty values",
             {"response_message": {"reasoning_details": [], "reasoning_content": ""}},
             (False, None, False)),
            ("non-mapping string message",
             {"response_message": "oops"}, (False, None, False)),
            ("non-mapping None message",
             {"response_message": None}, (False, None, False)),
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            artifacts = EpisodeArtifacts(Path(tempdir) / "episode", {"model_id": "fake"})
            # #140: full deepcopy equality of every caller event, nested
            # response_message included -- catches reasoning_present
            # overwrites and nested in-place mutation the old two-key
            # assertNotIn pin could not see.
            caller_snapshots = [copy.deepcopy(event) for _name, event, _expected in cases]
            for _name, event, _expected in cases:
                artifacts.record_model_event(1, event)
            for (name, event, _expected), snapshot in zip(cases, caller_snapshots):
                with self.subTest(case=name):
                    self.assertEqual(event, snapshot)
            self.assertEqual(opaque_event, caller_snapshots[0])

            all_rows = [json.loads(line) for line in (Path(tempdir) / "episode" / "events.jsonl").read_text().splitlines()]
            rows = [row for row in all_rows if row["kind"] == "model_request"]
            self.assertEqual(len(rows), len(cases))
            for (name, _event, expected), row in zip(cases, rows):
                with self.subTest(case=name):
                    for key in ("reasoning_present", "reasoning_format", "reasoning_readable"):
                        self.assertIn(key, row)
                    self.assertEqual(
                        (row["reasoning_present"], row["reasoning_format"], row["reasoning_readable"]),
                        expected,
                    )
            # Labelling only: opaque payload still stored verbatim (no dedupe/ref).
            self.assertEqual(
                rows[0]["response_message"]["reasoning_details"][0]["data"], blob)

    def test_artifacts_redact_planted_secrets_in_every_file(self):
        # Issue #58: every planted form (distinct sentinels, #32 table
        # shapes) must be absent from every artifact file, while benign
        # telemetry, counters, and #34 reasoning labels survive.
        sentinels = {
            "task_token": "Plant58Task111aa", "task_key": "Plant58Key222bb",
            "obs": "Plant58Obs000jj", "basic": "Plant58Basic333cc",
            "bearer": "Plant58Bearer444dd", "sk": "Plant58Sk555ee",
            "userinfo": "Plant58User666ff", "urlparam": "Plant58Url777gg",
            "note": "Plant58Note888hh", "json": "Plant58Json999ii",
            "xapi": "Plant58Xapi111kk", "headers": "Plant58Hdr222ll",
            "action": "Plant58Act333mm", "finish_user": "Plant58Fin444nn",
            "finish_token": "Plant58Fin555oo", "outcome": "Plant58Out666pp",
            "bearer2": "Plant58Bearer777qq",
        }
        planted_obs = observation()
        planted_obs = SimpleNamespace(
            frame=planted_obs.frame,
            objects=(FakeObjectEstimate("blue-cube", f"token={sentinels['obs']}",
                                        10., 20., 5., 5., .9, True, 5),))
        with tempfile.TemporaryDirectory() as tempdir:
            episode_dir = Path(tempdir) / "episode"
            artifacts = EpisodeArtifacts(episode_dir, {
                "model_id": "fake",
                "task": f"pick token={sentinels['task_token']} api_key={sentinels['task_key']}",
            })
            # Stored manifest copy is sanitized, not just the written file.
            self.assertNotIn(sentinels["task_token"], artifacts.manifest["task"])
            self.assertIn("[REDACTED]", artifacts.manifest["task"])

            artifacts.record_observation(1, planted_obs)
            event = {
                "raw_response": f"Authorization: Basic {sentinels['basic']}",
                "note": f"note: api_key={sentinels['note']}",
                "bearer_note": f"Bearer {sentinels['bearer']}",
                "sk_note": f"sk-{sentinels['sk']}",
                "link": f"https://user:{sentinels['userinfo']}@h.test/path?api_key={sentinels['urlparam']}",
                "json_text": '{"api_key":"' + sentinels["json"] + '"}',
                "nested": {"x-api-key": sentinels["xapi"]},
                "headers": {"authorization": sentinels["headers"]},
                "usage": {"total_tokens": 9},
                "retry_count": 1,
                "attempt_records": [{"outcome": "http_error", "status_code": 503}],
                "response_message": {"reasoning_content": "I see the blue cube"},
            }
            artifacts.record_model_event(1, event)
            artifacts.on_request({
                "frame_id": 1, "attempts": 3, "retry_count": 2,
                "raw_response": f"Bearer {sentinels['bearer2']}",
                "response_message": {"reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "x" * 50}]},
            })
            artifacts.on_action_result(1, Action("gripper", state="closed"),
                                       ActionResult(True, f"contact token={sentinels['action']}"))
            artifacts.finish(
                success=False,
                error=f"RuntimeError: https://user:{sentinels['finish_user']}@h.test/ token={sentinels['finish_token']}",
                outcome={"detail": f"api_key={sentinels['outcome']}"})

            text = _all_artifact_text(episode_dir)
            for name, sentinel in sentinels.items():
                with self.subTest(sentinel=name):
                    self.assertNotIn(sentinel, text)
            self.assertIn("[REDACTED]", text)
            # Caller event unmutated: sanitize/labels act on copies only.
            self.assertIn(sentinels["basic"], event["raw_response"])

            # Counters and retained attempt outcome read the original event.
            self.assertEqual((artifacts.model_requests, artifacts.request_retries), (2, 3))
            self.assertEqual(artifacts.last_attempt_outcome, "http_error")
            result = json.loads((episode_dir / "result.json").read_text())
            self.assertEqual((result["model_requests"], result["request_retries"],
                              result["accepted_actions"]), (2, 3, 1))

            # #34 labels still derived (on the raw message) and recorded
            # post-sanitize; benign reasoning payloads/tokens preserved.
            rows = [json.loads(line) for line in (episode_dir / "events.jsonl").read_text().splitlines()]
            model_rows = [row for row in rows if row["kind"] == "model_request"]
            self.assertEqual(
                (model_rows[0]["reasoning_present"], model_rows[0]["reasoning_format"],
                 model_rows[0]["reasoning_readable"]),
                (True, "reasoning_content", True))
            self.assertEqual(model_rows[0]["response_message"]["reasoning_content"],
                             "I see the blue cube")
            self.assertEqual(model_rows[0]["usage"]["total_tokens"], 9)
            self.assertEqual(
                (model_rows[1]["reasoning_present"], model_rows[1]["reasoning_format"],
                 model_rows[1]["reasoning_readable"]),
                (True, "reasoning_details", False))
            self.assertEqual(model_rows[1]["response_message"]["reasoning_details"][0]["data"], "x" * 50)

    def test_matrix_redacts_secrets_including_top_level_summary(self):
        # Issue #58 end-to-end: secret-bearing task/error/outcome through
        # run_live_matrix persist in no artifact file (incl. top-level
        # summary.json) and not in the returned report error, while the
        # runner still receives the raw task on the wire.
        sentinels = {
            "task": "Plant58MTask111aa", "obs": "Plant58MObs222bb",
            "basic": "Plant58MBasic333cc", "bearer": "Plant58MBearer444dd",
            "sk": "Plant58MSk555ee", "token": "Plant58MToken666ff",
            "xapi": "Plant58MXapi777gg", "action": "Plant58MAct888hh",
            "err_user": "Plant58MErr999ii", "err_token": "Plant58MErr000jj",
        }
        raw_task = f"same task token={sentinels['task']}"
        seen_tasks = []

        def episode_runner(**kwargs):
            seen_tasks.append(kwargs["task"])
            planted_obs = observation()
            planted_obs = SimpleNamespace(
                frame=planted_obs.frame,
                objects=(FakeObjectEstimate("blue-cube", f"token={sentinels['obs']}",
                                            10., 20., 5., 5., .9, True, 5),))
            kwargs["on_observation"](1, planted_obs)
            kwargs["on_request"]({
                "frame_id": 1, "retry_count": 1, "attempts": 2,
                "raw_response": (f"Authorization: Basic {sentinels['basic']} "
                                 f"Bearer {sentinels['bearer']} sk-{sentinels['sk']}"),
                "note": f"token={sentinels['token']}",
                "nested": {"x-api-key": sentinels["xapi"]},
                "response_message": {"reasoning_content": "I see the blue cube"},
            })
            kwargs["on_action_result"](1, Action("gripper", state="closed"),
                                       ActionResult(True, f"contact token={sentinels['action']}"))
            raise RuntimeError(
                f"provider failed https://user:{sentinels['err_user']}@h.test/p "
                f"token={sentinels['err_token']}")

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=lambda scenario, seed: raw_task,
                modality_by_model={"vision": "rgb+sensor_summary"},
            )
            self.assertEqual(seen_tasks, [raw_task])  # wire task unchanged
            episode = report.episodes[0]
            self.assertFalse(episode.success)
            self.assertEqual((episode.model_requests, episode.request_retries), (1, 1))
            self.assertTrue(episode.error.startswith("RuntimeError: provider failed"))
            self.assertIn("[REDACTED]", episode.error)
            for name, sentinel in sentinels.items():
                with self.subTest(sentinel=name):
                    self.assertNotIn(sentinel, episode.error)

            self.assertTrue(next(Path(tempdir).rglob("summary.json")).is_file())
            text = _all_artifact_text(tempdir)
            for name, sentinel in sentinels.items():
                with self.subTest(artifact_sentinel=name):
                    self.assertNotIn(sentinel, text)
            self.assertIn("[REDACTED]", text)
            # Matrix report/termination still behave on the redacted error.
            self.assertEqual(episode.termination, "episode_error")

    def test_matrix_redacts_error_when_not_continuing_after_error(self):
        # Issue #58 §2.6 second construction site: with
        # continue_after_error=False the raw exception still propagates to
        # the caller, but the recorded finish error is redacted.
        sentinel = "Plant58NoCont111aa"

        def episode_runner(**kwargs):
            raise RuntimeError(f"provider failed token={sentinel}")

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=tempdir, episode_runner=episode_runner,
                    task_factory=lambda scenario, seed: "same task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                    continue_after_error=False,
                )
            text = _all_artifact_text(tempdir)
            self.assertNotIn(sentinel, text)
            self.assertIn("[REDACTED]", text)
            result = json.loads(next(Path(tempdir).rglob("result.json")).read_text())
            self.assertIn("[REDACTED]", result["error"])

    def test_artifacts_accept_legacy_frame_without_auxiliary_frames(self):
        legacy = observation()
        del legacy.frame.auxiliary_frames
        with tempfile.TemporaryDirectory() as tempdir:
            artifacts = EpisodeArtifacts(Path(tempdir) / "episode", {"model_id": "fake"})
            saved = artifacts.record_observation(1, legacy)
            with np.load(saved) as arrays:
                self.assertEqual(sorted(arrays.files), ["depth_m", "rgb", "segmentation_ids"])
            summary = json.loads(saved.with_suffix(".json").read_text())
            self.assertEqual(summary["auxiliary_cameras"], [])

    def test_safe_component_rejects_dot_segments(self):
        self.assertEqual(_safe_component(".."), "unnamed")
        self.assertEqual(_safe_component("."), "unnamed")
        self.assertEqual(_safe_component(""), "unnamed")
        self.assertEqual(_safe_component("muse-ember-1.1_rgb"), "muse-ember-1.1_rgb")
        with tempfile.TemporaryDirectory() as tempdir:
            run_dir = Path(tempdir) / "run"
            component = _safe_component("../../x")
            self.assertNotIn("/", component)
            self.assertNotIn("\\", component)
            self.assertNotIn(component, (".", "..", ""))
            self.assertTrue((run_dir / component).resolve().is_relative_to(run_dir.resolve()))

    def test_matrix_pairs_tasks_across_models_and_records_failures(self):
        calls = []

        def episode_runner(**kwargs):
            calls.append(kwargs)
            kwargs["on_observation"](1, observation())
            kwargs["on_request"]({"frame_id": 1, "latency_s": .2, "attempts": 2, "retry_count": 1, "raw_response": "{}"})
            kwargs["on_action_result"](1, Action("gripper", state="closed"), ActionResult(True, "contact"))
            if kwargs["model_id"] == "broken":
                raise RuntimeError("bad model response")
            return {"success": kwargs["seed"] == 4, "distance_cm": 2.}

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("vision", "broken"), scenarios=("two_object_sort",), seeds=(4, 5),
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=lambda scenario, seed: f"same task for {scenario}",
                modality_by_model={"vision": "rgb+sensor_summary", "broken": "rgb+sensor_summary"},
                model_ids_by_label={"vision": "vision-api-id"},
            )
            self.assertEqual(len(report.episodes), 4)
            self.assertEqual(report.success_rate_by_model, {"broken": 0., "vision": .5})
            metrics = report.metrics_by_model_scenario["vision"]["two_object_sort"]
            self.assertEqual((metrics["episodes"], metrics["successes"]), (2, 1))
            self.assertLess(metrics["wilson_95_low"], .5)
            self.assertGreater(metrics["wilson_95_high"], .5)
            self.assertEqual(metrics["model_requests"], 2)
            self.assertEqual(metrics["request_retries"], 2)
            self.assertEqual(metrics["accepted_actions"], 2)
            self.assertTrue(all(call["include_image"] for call in calls))
            self.assertTrue(all(call["structured_output"] for call in calls))
            self.assertEqual([call["task"] for call in calls], ["same task for two_object_sort"] * 4)
            self.assertEqual([call["model_id"] for call in calls],
                             ["vision-api-id", "vision-api-id", "broken", "broken"])
            self.assertEqual(len({call["session_id"] for call in calls}), 4)
            failed = next(row for row in report.episodes if row.model == "broken" and row.seed == 4)
            self.assertEqual(failed.error, "RuntimeError: bad model response")
            result_path = Path(failed.artifact_dir) / "result.json"
            failed_result = json.loads(result_path.read_text())
            self.assertFalse(failed_result["success"])
            self.assertEqual(failed_result["model_requests"], 1)
            self.assertEqual(failed_result["request_retries"], 1)
            self.assertEqual(failed_result["accepted_actions"], 1)
            manifest = json.loads((Path(report.episodes[0].artifact_dir) / "manifest.json").read_text())
            self.assertEqual(manifest["model_id"], "vision-api-id")
            self.assertEqual(manifest["input_modality"], "rgb+sensor_summary")
            self.assertNotIn("session_id", manifest)
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 4)
            self.assertTrue(summary["complete"])
            self.assertIsNone(summary["interrupted_by"])

    def test_matrix_reuses_one_task_per_scenario_seed_across_models(self):
        factory_calls, seen = [], []

        def task_factory(scenario, seed):  # stateful: every call returns a distinct string
            factory_calls.append((scenario, seed))
            return f"task-{len(factory_calls)} for {scenario} seed {seed}"

        def episode_runner(**kwargs):
            seen.append(kwargs)
            return {"success": True}

        scenarios, seeds = ("two_object_sort", "four_object_clutter"), (4, 5)
        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("vision-a", "vision-b"), scenarios=scenarios, seeds=seeds,
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=task_factory,
                modality_by_model={"vision-a": "rgb+sensor_summary",
                                   "vision-b": "rgb+sensor_summary"},
            )
            # Manifests carry the same reused task the runner received.
            for episode in report.episodes:
                manifest = json.loads((Path(episode.artifact_dir) / "manifest.json").read_text())
                call_number = factory_calls.index((episode.scenario, episode.seed)) + 1
                expected = f"task-{call_number} for {episode.scenario} seed {episode.seed}"
                self.assertEqual(manifest["task"], expected)
        # One call per (scenario, seed), scenario-major — not per model.
        self.assertEqual(factory_calls, [(s, seed) for s in scenarios for seed in seeds])
        self.assertEqual(len(factory_calls), len(scenarios) * len(seeds))
        self.assertEqual(len(report.episodes), 8)
        by_pair = {}
        for call in seen:
            by_pair.setdefault((call["scenario"], call["seed"]), set()).add(call["task"])
        # Identical task for the same pair across models...
        self.assertTrue(all(len(tasks) == 1 for tasks in by_pair.values()))
        # ...and distinct per pair (stateful counter makes a wrong key visible).
        self.assertEqual(len({task for tasks in by_pair.values() for task in tasks}), 4)

    def test_task_factory_failure_fails_before_first_episode(self):
        runner = Mock(return_value={"success": True})

        def task_factory(scenario, seed):
            if (scenario, seed) == ("four_object_clutter", 5):
                raise RuntimeError("factory boom")
            return "task"

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaisesRegex(RuntimeError, "factory boom"):
                run_live_matrix(
                    models=("vision-a", "vision-b"), scenarios=("two_object_sort", "four_object_clutter"),
                    seeds=(4, 5), artifact_root=tempdir, episode_runner=runner,
                    task_factory=task_factory,
                    modality_by_model={"vision-a": "rgb+sensor_summary",
                                       "vision-b": "rgb+sensor_summary"},
                )
            # #168: the memoised-tasks failure still leaves the terminal
            # 0-episode summary from the outer finally block.
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 0)
            self.assertEqual(summary["episodes"], [])
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["interrupted_by"], "RuntimeError")
        self.assertEqual(runner.call_count, 0)

    def test_keyboard_interrupt_finishes_in_flight_episode_and_writes_partial_summary(self):
        calls = []

        def episode_runner(**kwargs):
            calls.append(kwargs)
            if kwargs["seed"] == 1:
                raise KeyboardInterrupt
            kwargs["on_observation"](1, observation())
            kwargs["on_request"]({"frame_id": 1, "latency_s": .2, "attempts": 1,
                                  "retry_count": 0, "raw_response": "{}"})
            return {"success": True}

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaises(KeyboardInterrupt):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1, 2),
                    artifact_root=tempdir, episode_runner=episode_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            self.assertEqual(len(calls), 2)  # seed 2 never started
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 2)
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["interrupted_by"], "KeyboardInterrupt")
            self.assertTrue(summary["episodes"][0]["success"])
            self.assertFalse(summary["episodes"][1]["success"])
            self.assertTrue(summary["episodes"][1]["error"].startswith("KeyboardInterrupt"))
            self.assertEqual(summary["episodes"][1]["termination"], "episode_error")
            seed0 = json.loads((Path(summary["episodes"][0]["artifact_dir"]) / "result.json").read_text())
            self.assertTrue(seed0["success"])
            seed1 = json.loads((Path(summary["episodes"][1]["artifact_dir"]) / "result.json").read_text())
            self.assertFalse(seed1["success"])
            self.assertTrue(seed1["outcome"]["aborted"])

    def test_baseexception_outcome_kind_classifies_interrupted_episode(self):
        # #169: a kind-carrying KeyboardInterrupt subclass follows the
        # documented structured precedence, not the error-string fallback.
        class KindInterrupt(KeyboardInterrupt):
            outcome_kind = "timeout"

        def episode_runner(**kwargs):
            raise KindInterrupt("deadline exceeded")

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaises(KindInterrupt):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=tempdir, episode_runner=episode_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["interrupted_by"], "KindInterrupt")
            self.assertEqual(summary["episode_count"], 1)
            episode = summary["episodes"][0]
            self.assertEqual(episode["error"], "KindInterrupt: deadline exceeded")
            self.assertEqual(episode["termination"], "inference_timeout")
            result = json.loads((Path(episode["artifact_dir"]) / "result.json").read_text())
            self.assertEqual(result["outcome"],
                             {"aborted": True, "outcome_kind": "timeout"})

    def test_raising_outcome_kind_property_cannot_mask_terminal_exception(self):
        # #169 (shared guarded helper, cf. #128): a raising outcome_kind
        # property falls back to string classification and never masks
        # either a BaseException interrupt or an ordinary episode error.
        class BadKindInterrupt(KeyboardInterrupt):
            @property
            def outcome_kind(self):
                raise RuntimeError("property boom")

        class BadKindError(RuntimeError):
            @property
            def outcome_kind(self):
                raise RuntimeError("property boom")

        def interrupt_runner(**kwargs):
            raise BadKindInterrupt

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaises(BadKindInterrupt):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=tempdir, episode_runner=interrupt_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["interrupted_by"], "BadKindInterrupt")
            self.assertEqual(summary["episode_count"], 1)
            self.assertEqual(summary["episodes"][0]["termination"], "episode_error")
            result = json.loads(
                (Path(summary["episodes"][0]["artifact_dir"]) / "result.json").read_text())
            self.assertEqual(result["outcome"], {"aborted": True})

        def error_runner(**kwargs):
            raise BadKindError("bad model response")

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                artifact_root=tempdir, episode_runner=error_runner,
                task_factory=lambda s, seed: "task",
                modality_by_model={"vision": "rgb+sensor_summary"},
            )
            episode = report.episodes[0]
            self.assertEqual(episode.error, "BadKindError: bad model response")
            self.assertEqual(episode.termination, "episode_error")
            result = json.loads((Path(episode.artifact_dir) / "result.json").read_text())
            self.assertEqual(result["outcome"], {})

    def test_baseexception_outcome_kind_property_cannot_mask_terminal_exception(self):
        # #128: a property raising BaseException (KeyboardInterrupt or a
        # custom BaseException subclass) must not mask the terminal
        # exception or drop the episode -- classify via the string
        # fallback, record the episode, then re-raise: the pending
        # property interrupt on the Exception path, the original
        # interrupt on the BaseException path.
        class CustomBase(BaseException):
            pass

        class ErrorBadKindInterrupt(RuntimeError):
            @property
            def outcome_kind(self):
                raise KeyboardInterrupt("property interrupt")

        class ErrorBadKindCustomBase(RuntimeError):
            @property
            def outcome_kind(self):
                raise CustomBase("property base-boom")

        class InterruptBadKind(KeyboardInterrupt):
            @property
            def outcome_kind(self):
                raise KeyboardInterrupt("property interrupt")

        def error_interrupt_runner(**kwargs):
            raise ErrorBadKindInterrupt("bad model response")

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaises(KeyboardInterrupt):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=tempdir, episode_runner=error_interrupt_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["interrupted_by"], "KeyboardInterrupt")
            self.assertEqual(summary["episode_count"], 1)
            episode = summary["episodes"][0]
            self.assertEqual(episode["error"], "ErrorBadKindInterrupt: bad model response")
            self.assertEqual(episode["termination"], "episode_error")
            result = json.loads((Path(episode["artifact_dir"]) / "result.json").read_text())
            self.assertEqual(result["outcome"], {})

        def error_custom_base_runner(**kwargs):
            raise ErrorBadKindCustomBase("bad model response")

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaises(CustomBase):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=tempdir, episode_runner=error_custom_base_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["interrupted_by"], "CustomBase")
            self.assertEqual(summary["episode_count"], 1)
            self.assertEqual(summary["episodes"][0]["termination"], "episode_error")

        def interrupt_runner(**kwargs):
            raise InterruptBadKind("deadline exceeded")

        with tempfile.TemporaryDirectory() as tempdir:
            # The original InterruptBadKind propagates, not the property's
            # plain KeyboardInterrupt.
            with self.assertRaises(InterruptBadKind):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=tempdir, episode_runner=interrupt_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["interrupted_by"], "InterruptBadKind")
            self.assertEqual(summary["episode_count"], 1)
            episode = summary["episodes"][0]
            self.assertEqual(episode["error"], "InterruptBadKind: deadline exceeded")
            self.assertEqual(episode["termination"], "episode_error")
            result = json.loads((Path(episode["artifact_dir"]) / "result.json").read_text())
            self.assertEqual(result["outcome"], {"aborted": True})

    def test_second_interrupt_during_aborted_finish_still_records_episode(self):
        # #170.3: a second KeyboardInterrupt inside artifacts.finish
        # (unguarded by the handler's except Exception) propagates, but
        # the in-flight episode was already appended, so the finally
        # summary still counts it.
        def episode_runner(**kwargs):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tempdir:
            with patch.object(EpisodeArtifacts, "finish",
                              side_effect=KeyboardInterrupt), \
                    self.assertRaises(KeyboardInterrupt):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1),
                    artifact_root=tempdir, episode_runner=episode_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 1)
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["interrupted_by"], "KeyboardInterrupt")
            self.assertFalse(summary["episodes"][0]["success"])
            self.assertTrue(summary["episodes"][0]["error"].startswith("KeyboardInterrupt"))
            self.assertEqual(summary["episodes"][0]["termination"], "episode_error")

    def test_periodic_summary_is_written_after_each_episode(self):
        # #168: inspect summary.json *during* episode 2 -- the finally
        # rewrite cannot mask a missing periodic write here, and this
        # periodic file is the only summary that survives a hard kill.
        captured = []

        def episode_runner(**kwargs):
            if kwargs["seed"] == 1:
                summary_path = next(Path(tempdir).glob("*/summary.json"))
                captured.append(json.loads(summary_path.read_text()))
            return {"success": True}

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1, 2),
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=lambda s, seed: "task",
                modality_by_model={"vision": "rgb+sensor_summary"},
            )
            self.assertEqual(len(report.episodes), 3)
            self.assertEqual(len(captured), 1)
            periodic = captured[0]
            self.assertEqual(periodic["episode_count"], 1)
            self.assertFalse(periodic["complete"])
            self.assertIsNone(periodic["interrupted_by"])
            self.assertEqual(len(periodic["episodes"]), 1)
            self.assertEqual(periodic["episodes"][0]["seed"], 0)
            self.assertTrue(periodic["episodes"][0]["success"])
            final = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(final["episode_count"], 3)
            self.assertTrue(final["complete"])
            self.assertIsNone(final["interrupted_by"])

    def test_write_summary_fsyncs_file_and_directory(self):
        # #170.1/#200: summary writes are power-loss durable -- the temp
        # file is fsynced before the rename and the directory after it.
        # Ordering/identity pinned via fstat mode per fd, not just count.
        import stat as stat_module
        payload = {"episode_count": 1, "complete": False}
        kinds = []
        real_fsync = os.fsync

        def recording_fsync(fd):
            kinds.append("dir" if stat_module.S_ISDIR(os.fstat(fd).st_mode) else "file")
            return real_fsync(fd)

        with tempfile.TemporaryDirectory() as tempdir:
            run_dir = Path(tempdir)
            with patch("os.fsync", side_effect=recording_fsync):
                _write_summary(run_dir, payload)
            self.assertEqual(kinds, ["file", "dir"])
            self.assertEqual(
                json.loads((run_dir / "summary.json").read_text()), payload)
            self.assertFalse((run_dir / "summary.json.tmp").exists())

    def test_write_summary_degrades_when_directory_fsync_fails(self):
        # #200: a directory-fsync OSError (platform/filesystem without
        # support) must not fail the run — summary.json is already
        # correctly written via rename; only the best-effort dir fsync
        # degrades (file fsync stays strict, so the first call succeeds).
        import stat as stat_module
        payload = {"episode_count": 1, "complete": True}
        real_fsync = os.fsync

        def fsync_failing_dirs(fd):
            if stat_module.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("dir fsync unsupported")
            return real_fsync(fd)

        with tempfile.TemporaryDirectory() as tempdir:
            run_dir = Path(tempdir)
            with patch("os.fsync", side_effect=fsync_failing_dirs):
                _write_summary(run_dir, payload)  # must not raise
            self.assertEqual(
                json.loads((run_dir / "summary.json").read_text()), payload)
            self.assertFalse((run_dir / "summary.json.tmp").exists())

    def test_pending_interrupt_survives_failing_finish_on_exception_path(self):
        # #201: ordinary-Exception runner whose outcome_kind property
        # raises a pending KeyboardInterrupt, plus a failing
        # EpisodeArtifacts.finish — the pending interrupt must propagate
        # by identity and the episode must still be recorded.
        sentinel = KeyboardInterrupt("property interrupt")

        class ErrorBadKindInterrupt(RuntimeError):
            @property
            def outcome_kind(self):
                raise sentinel

        def runner(**kwargs):
            raise ErrorBadKindInterrupt("bad model response")

        def boom_finish(self, **kwargs):
            raise RuntimeError("finish boom")

        with tempfile.TemporaryDirectory() as tempdir, \
                patch.object(EpisodeArtifacts, "finish", boom_finish):
            with self.assertRaises(KeyboardInterrupt) as caught:
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1),
                    artifact_root=tempdir, episode_runner=runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                )
            self.assertIs(caught.exception, sentinel)
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["interrupted_by"], "KeyboardInterrupt")
            self.assertEqual(summary["episode_count"], 1)
            self.assertEqual(summary["episodes"][0]["error"],
                             "ErrorBadKindInterrupt: bad model response")
            self.assertFalse(summary["episodes"][0]["success"])

    def test_continue_after_error_false_records_episode_before_raising(self):
        def episode_runner(**kwargs):
            raise RuntimeError("bad model response")

        with tempfile.TemporaryDirectory() as tempdir:
            with self.assertRaisesRegex(RuntimeError, "bad model response"):
                run_live_matrix(
                    models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1),
                    artifact_root=tempdir, episode_runner=episode_runner,
                    task_factory=lambda s, seed: "task",
                    modality_by_model={"vision": "rgb+sensor_summary"},
                    continue_after_error=False,
                )
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 1)
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["interrupted_by"], "RuntimeError")
            self.assertFalse(summary["episodes"][0]["success"])
            self.assertEqual(summary["episodes"][0]["error"], "RuntimeError: bad model response")

    def test_finish_failure_on_continue_path_records_episode_and_continues(self):
        # #205 (mirroring #201): ordinary-Exception runner under the
        # default continue_after_error=True, plus a failing
        # EpisodeArtifacts.finish — each episode must still be appended
        # and counted, the finish failure swallowed, and the matrix must
        # continue to completion instead of aborting with the episode
        # dropped (previously episode_count == 0).
        def runner(**kwargs):
            raise RuntimeError("plain bad")

        def boom_finish(self, **kwargs):
            raise RuntimeError("finish boom")

        with tempfile.TemporaryDirectory() as tempdir, \
                patch.object(EpisodeArtifacts, "finish", boom_finish):
            report = run_live_matrix(
                models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1),
                artifact_root=tempdir, episode_runner=runner,
                task_factory=lambda s, seed: "task",
                modality_by_model={"vision": "rgb+sensor_summary"},
            )
            self.assertEqual(len(report.episodes), 2)
            self.assertEqual([episode.seed for episode in report.episodes], [0, 1])
            self.assertTrue(all(not episode.success for episode in report.episodes))
            self.assertTrue(all(episode.error == "RuntimeError: plain bad"
                                  for episode in report.episodes))
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 2)
            self.assertTrue(summary["complete"])
            self.assertIsNone(summary["interrupted_by"])

    def test_finish_failure_on_continue_path_then_successful_episode(self):
        # #205: a finish failure on a continued error episode must not
        # prevent the next (successful) episode from running and being
        # recorded as a success.
        finish_calls = []

        def runner(**kwargs):
            if kwargs["seed"] == 0:
                raise RuntimeError("plain bad")
            return {"success": True}

        def flaky_finish(self, **kwargs):
            finish_calls.append(1)
            if len(finish_calls) == 1:
                raise RuntimeError("finish boom")
            return None

        with tempfile.TemporaryDirectory() as tempdir, \
                patch.object(EpisodeArtifacts, "finish", flaky_finish):
            report = run_live_matrix(
                models=("vision",), scenarios=("two_object_sort",), seeds=(0, 1),
                artifact_root=tempdir, episode_runner=runner,
                task_factory=lambda s, seed: "task",
                modality_by_model={"vision": "rgb+sensor_summary"},
            )
            self.assertEqual(len(report.episodes), 2)
            self.assertFalse(report.episodes[0].success)
            self.assertEqual(report.episodes[0].error, "RuntimeError: plain bad")
            self.assertTrue(report.episodes[1].success)
            summary = json.loads(next(Path(tempdir).glob("*/summary.json")).read_text())
            self.assertEqual(summary["episode_count"], 2)
            self.assertTrue(summary["complete"])

    def test_termination_category_exact_string_fallback_table(self):
        budget = ("(per-attempt timeouts 29.202s, 44.651s, 87.441s, nominal worst-case turn budget 164.294s; "
                  "per-attempt socket timeouts, not a total deadline)")
        cases = [
            (f"RuntimeError: OpenCode vision action request timed out after 3 attempts {budget}: TimeoutError: timed out",
             "inference_timeout"),
            (f"RuntimeError: OpenCode vision action request failed after 3 attempts {budget}: "
             "<urlopen error [Errno -2] Name or service not known>",
             "provider_transport_error"),
            (f"RuntimeError: OpenCode vision action request failed after 3 attempts {budget}: "
             "[Errno 104] Connection reset by peer",
             "provider_transport_error"),
            (f"RuntimeError: OpenCode Go vision request failed (HTTP 500) after 3 attempts {budget}",
             "provider_transport_error"),
            (f"RuntimeError: OpenCode Go vision request failed (HTTP 400) after 1 attempts {budget}",
             "provider_transport_error"),
            ("RuntimeError: model did not complete within 12 observation/action turns",
             "action_budget_exhausted"),
            ("RuntimeError: model did not complete within 12 observation/action turns; "
             "last rejected decision: move failed: IK error",
             "action_budget_exhausted"),
            ("RuntimeError: model did not complete within 12 observation/action turns; "
             "last rejected decision: completion claim rejected: placement not verified",
             "action_budget_exhausted"),
            ("RuntimeError: model did not complete within 12 observation/action turns; "
             "last rejected decision: model returned an invalid action: bad json",
             "action_budget_exhausted"),
            ("RuntimeError: model did not complete within 12 observation/action turns; "
             "last rejected decision: grasp failed: gripper missed",
             "action_budget_exhausted"),
            (f"RuntimeError: OpenCode vision action request failed after 3 attempts {budget}: "
             "[Errno -2] Name or service not known",
             "provider_transport_error"),
            (f"RuntimeError: OpenCode vision action request timed out after 3 attempts {budget}: "
             "[Errno 110] Connection timed out",
             "inference_timeout"),
            # #129 mixed-token strings: the "timed out" verb phrase wins
            # over transport tokens, transport tokens win over a bare
            # "timeout" word in trailing body/DNS detail text.
            (f"RuntimeError: OpenCode Go vision request failed (HTTP 400) after 1 attempts {budget}: "
             "gateway timeout exceeded",
             "provider_transport_error"),
            (f"RuntimeError: OpenCode vision action request failed after 3 attempts {budget}: "
             "gaierror: timeout looking up host",
             "provider_transport_error"),
            ("RuntimeError: request timeout after 60s", "inference_timeout"),
            # #129 doubly-prefixed budget string still reaches F1.
            ("RuntimeError: RuntimeError: model did not complete within 12 observation/action turns",
             "action_budget_exhausted"),
            ("RuntimeError: RuntimeError: model did not complete within 12 observation/action turns; "
             "last rejected decision: move failed: IK error",
             "action_budget_exhausted"),
            ("RuntimeError: bad model response", "episode_error"),
            ("RuntimeError: model returned an invalid action: bad json", "invalid_model_action"),
            ("RuntimeError: completion claim rejected: placement not verified", "verification_failure"),
            ("RuntimeError: move failed: IK error", "simulator_action_failure"),
        ]
        for error, expected in cases:
            with self.subTest(error=error):
                self.assertEqual(_termination_category(error, False), expected)
        self.assertEqual(_termination_category("RuntimeError: timeout http bad model response", True),
                         "verified_success")

    def test_structured_exception_outcome_kind_wins_over_error_text(self):
        budget = ("(per-attempt timeouts 29.202s, 44.651s, 87.441s, nominal worst-case turn budget 164.294s; "
                  "per-attempt socket timeouts, not a total deadline)")

        def make_error(text, outcome_kind):
            exc = RuntimeError(text)
            exc.outcome_kind = outcome_kind
            return exc

        failures = {
            "http-model": make_error(
                f"OpenCode Go vision request failed (HTTP 503) after 3 attempts {budget}", "http_error"),
            "timeout-model": make_error(
                f"OpenCode vision action request failed after 3 attempts {budget}: Connection reset by peer",
                "timeout"),
            "transport-model": make_error(
                f"OpenCode vision action request timed out after 3 attempts {budget}: TimeoutError: timed out",
                "transport_error"),
        }

        def episode_runner(**kwargs):
            raise failures[kwargs["model_id"]]

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=tuple(failures), scenarios=("two_object_sort",), seeds=(0,),
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=lambda scenario, seed: "same task",
                modality_by_model={model: "rgb+sensor_summary" for model in failures},
            )
            expected = {"http-model": "provider_transport_error", "timeout-model": "inference_timeout",
                        "transport-model": "provider_transport_error"}
            self.assertEqual({row.model: row.termination for row in report.episodes}, expected)
            for row in report.episodes:
                with self.subTest(model=row.model):
                    self.assertEqual(row.error, f"RuntimeError: {failures[row.model]}")
                    result = json.loads((Path(row.artifact_dir) / "result.json").read_text())
                    self.assertEqual(result["outcome"],
                                     {"outcome_kind": failures[row.model].outcome_kind})

    def test_retained_attempt_outcome_classifies_unannotated_errors(self):
        def episode_runner(**kwargs):
            model = kwargs["model_id"]
            if model == "ok-model":
                kwargs["on_request"]({"frame_id": 1, "attempts": 1, "retry_count": 0,
                                      "attempt_records": [{"outcome": "http_error", "status_code": 503}]})
                kwargs["on_request"]({"frame_id": 1, "attempts": 1, "retry_count": 0,
                                      "attempt_records": [{"outcome": "ok", "status_code": 200}]})
                raise RuntimeError("model did not complete within 12 observation/action turns; "
                                   "last rejected decision: move failed: IK error")
            outcome = {"http-model": "http_error", "timeout-model": "timeout"}[model]
            kwargs["on_request"]({"frame_id": 1, "attempts": 3, "retry_count": 2,
                                  "attempt_records": [{"outcome": outcome,
                                                       "status_code": 503 if outcome == "http_error" else None}]})
            raise RuntimeError("OpenCode vision action request failed after 3 attempts: provider unavailable")

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("http-model", "timeout-model", "ok-model"), scenarios=("two_object_sort",), seeds=(0,),
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=lambda scenario, seed: "same task",
                modality_by_model={model: "rgb+sensor_summary"
                                   for model in ("http-model", "timeout-model", "ok-model")},
            )
            self.assertEqual({row.model: row.termination for row in report.episodes},
                             {"http-model": "provider_transport_error", "timeout-model": "inference_timeout",
                              "ok-model": "action_budget_exhausted"})

    def test_exception_outcome_kind_beats_retained_attempt_and_string(self):
        def episode_runner(**kwargs):
            if kwargs["model_id"] == "returned-model":
                return {"success": False, "outcome_kind": "timeout"}
            kwargs["on_request"]({"frame_id": 1, "attempts": 3, "retry_count": 2,
                                  "attempt_records": [{"outcome": "http_error", "status_code": 503}]})
            exc = RuntimeError("model did not complete within 12 observation/action turns; "
                               "last rejected decision: move failed: IK error")
            exc.outcome_kind = "max_turns_exhausted"
            raise exc

        with tempfile.TemporaryDirectory() as tempdir:
            report = run_live_matrix(
                models=("precedence-model", "returned-model"), scenarios=("two_object_sort",), seeds=(0,),
                artifact_root=tempdir, episode_runner=episode_runner,
                task_factory=lambda scenario, seed: "same task",
                modality_by_model={"precedence-model": "rgb+sensor_summary",
                                   "returned-model": "rgb+sensor_summary"},
            )
            by_model = {row.model: row for row in report.episodes}
            self.assertEqual(by_model["precedence-model"].termination, "action_budget_exhausted")
            self.assertEqual(by_model["precedence-model"].error,
                             "RuntimeError: model did not complete within 12 observation/action turns; "
                             "last rejected decision: move failed: IK error")
            result = json.loads((Path(by_model["precedence-model"].artifact_dir) / "result.json").read_text())
            self.assertEqual(result["outcome"], {"outcome_kind": "max_turns_exhausted"})
            self.assertEqual(by_model["returned-model"].termination, "inference_timeout")

    def test_matrix_rejects_unknown_modality_labels_without_artifacts(self):
        runner = Mock(return_value={"success": True})
        for label in ("not_rgb_at_all", "rgb", "image", "RGB+sensor_summary",
                      "rgb+sensor_summary ", ""):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tempdir:
                root = Path(tempdir) / "artifacts"
                with self.assertRaisesRegex(ValueError, "unsupported input modality"):
                    run_live_matrix(
                        models=("m1",), scenarios=("two_object_sort",), seeds=(0,),
                        artifact_root=root, episode_runner=runner,
                        task_factory=lambda s, seed: "test",
                        modality_by_model={"m1": label},
                    )
                self.assertEqual(runner.call_count, 0)
                self.assertFalse(root.exists())

    def test_matrix_known_text_label_honors_require_flag_but_unknown_still_fails(self):
        calls = []

        def runner(**kwargs):
            calls.append(kwargs)
            return {"success": True}

        with tempfile.TemporaryDirectory() as tempdir:
            with patch("benchmarks.live_evaluation.REQUIRE_IMAGE_INPUT", False):
                report = run_live_matrix(
                    models=("m1",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=Path(tempdir) / "ok", episode_runner=runner,
                    task_factory=lambda s, seed: "test",
                    modality_by_model={"m1": "sensor_summary_only"},
                )
                self.assertEqual(len(report.episodes), 1)
                self.assertFalse(calls[-1]["include_image"])
                with self.assertRaisesRegex(ValueError, "unsupported input modality"):
                    run_live_matrix(
                        models=("m1",), scenarios=("two_object_sort",), seeds=(0,),
                        artifact_root=Path(tempdir) / "bad", episode_runner=runner,
                        task_factory=lambda s, seed: "test",
                        modality_by_model={"m1": "not_rgb_at_all"},
                    )

    def test_rejects_empty_matrix_or_missing_modality(self):
        with tempfile.TemporaryDirectory() as tempdir:
            for kwargs in (
                {"models": (), "scenarios": ("two_object_sort",), "seeds": (0,), "modality_by_model": {}},
                {"models": ("m",), "scenarios": ("two_object_sort",), "seeds": (0,), "modality_by_model": {}},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    run_live_matrix(artifact_root=tempdir, episode_runner=lambda **kw: {"success": True},
                                    task_factory=lambda s, seed: "test", **kwargs)

            with self.assertRaisesRegex(ValueError, "RGB image input"):
                run_live_matrix(
                    models=("text-only",), scenarios=("two_object_sort",), seeds=(0,),
                    artifact_root=Path(tempdir) / "text-only", episode_runner=lambda **kw: {"success": True},
                    task_factory=lambda s, seed: "test", modality_by_model={"text-only": "sensor_summary_only"},
                )


def _candidate(model_id, *, image=True, input_price=0.0, output_price=0.0):
    return ModelCandidate(model_id, model_id,
                          ("text", "image/png") if image else ("text",),
                          True, input_price, output_price)


class LiveMainDiscoveryTests(unittest.TestCase):
    """main() discovery guard (#51) and, later in this file, #52/#50 pins."""

    def _run_main(self, argv, *, discovered=(), discovery_exc=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        matrix = Mock(return_value=SimpleNamespace(
            success_rate_by_model={}, metrics_by_model_scenario={}, episodes=(), run_id="test"))
        discover = Mock(side_effect=discovery_exc) if discovery_exc is not None \
            else Mock(return_value=discovered)
        code = None
        with patch("benchmarks.model_catalog.discover_free_models", discover), \
                patch("benchmarks.live_evaluation.run_live_matrix", matrix), \
                patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                live_main()
            except SystemExit as exc:
                code = exc.code
        return SimpleNamespace(code=code, stdout=stdout.getvalue(), stderr=stderr.getvalue(),
                               matrix=matrix, discover=discover)

    @staticmethod
    def _discovery_errors():
        try:
            json.loads(b"{")
        except json.JSONDecodeError as exc:
            decode_error = exc
        return [
            ("URLError", URLError("Name or service not known")),
            ("HTTPError", HTTPError("https://opencode.ai/inference/go/v1/models", 503,
                                     "Service Unavailable", {}, None)),
            ("TimeoutError", TimeoutError("timed out")),
            ("JSONDecodeError", decode_error),
            # #145: bare HTTPException is neither OSError nor ValueError;
            # deleting it from main()'s tuple must fail these matrices.
            ("HTTPException", HTTPException("malformed status line")),
        ]

    def test_discovery_failure_degrades_explicit_muse_runs(self):
        for name, exc in self._discovery_errors():
            for argv in (["prog", "--include-muse"], ["prog", "--model", "muse-ember-1.1"]):
                with self.subTest(error=name, argv=argv):
                    result = self._run_main(argv, discovery_exc=exc)
                    self.assertIsNone(result.code)
                    self.assertEqual(result.matrix.call_count, 1)
                    self.assertEqual(result.matrix.call_args.kwargs["models"],
                                     ["muse-ember-1.1:rgb"])
                    self.assertIn("live catalog discovery failed", result.stderr)
                    self.assertIn(name, result.stderr)

    def test_discovery_failure_without_explicit_models_is_infrastructure_error(self):
        for name, exc in self._discovery_errors():
            with self.subTest(error=name):
                result = self._run_main(["prog"], discovery_exc=exc)
                self.assertEqual(result.code, 2)
                self.assertEqual(result.matrix.call_count, 0)
                self.assertIn("infrastructure unavailable", result.stderr)
                self.assertIn(name, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertNotIn("worst_case_time_h", result.stdout)

    def test_discovery_failure_makes_explicit_free_model_unverifiable(self):
        exc = URLError("Name or service not known")
        for argv in (["prog", "--model", "some-free"],
                     ["prog", "--model", "muse-ember-1.1", "--model", "some-free"]):
            with self.subTest(argv=argv):
                result = self._run_main(argv, discovery_exc=exc)
                self.assertEqual(result.code, 2)
                self.assertEqual(result.matrix.call_count, 0)
                self.assertIn("cannot be verified", result.stderr)
                self.assertIn("catalog unavailable", result.stderr)
                self.assertIn("some-free", result.stderr)
                self.assertNotIn("is not a current free model", result.stderr)

    def test_empty_catalog_controls_have_no_degradation_warning(self):
        for argv in (["prog", "--include-muse"], ["prog", "--model", "muse-ember-1.1"]):
            with self.subTest(argv=argv):
                result = self._run_main(argv, discovered=())
                self.assertIsNone(result.code)
                self.assertEqual(result.matrix.call_args.kwargs["models"],
                                 ["muse-ember-1.1:rgb"])
                self.assertNotIn("live catalog discovery failed", result.stderr)
        result = self._run_main(["prog"], discovered=())
        self.assertEqual(result.code, 2)
        self.assertIn("returned no active free image-capable chat models", result.stderr)
        result = self._run_main(["prog", "--model", "some-free"], discovered=())
        self.assertEqual(result.code, 2)
        self.assertIn("is not a current free model", result.stderr)

    def test_explicit_text_only_free_model_reports_text_only_not_absent(self):
        discovered = (_candidate("free-text", image=False), _candidate("free-image"))
        result = self._run_main(["prog", "--model", "free-text"], discovered=discovered)
        self.assertEqual(result.code, 2)
        self.assertEqual(result.matrix.call_count, 0)
        self.assertIn("is text-only", result.stderr)
        self.assertIn("free-text", result.stderr)
        self.assertNotIn("is not a current free model", result.stderr)

        result = self._run_main(["prog", "--model", "free-image"], discovered=discovered)
        self.assertIsNone(result.code)
        self.assertEqual(result.matrix.call_args.kwargs["models"], ["free-image"])
        self.assertEqual(result.matrix.call_args.kwargs["modality_by_model"],
                         {"free-image": "rgb+sensor_summary"})

    def test_duplicate_explicit_models_are_parser_error_before_matrix(self):
        # #147: repeated --model values exit 2 listing the duplicate,
        # with no estimate output, traceback, or matrix call.
        discovered = (_candidate("free-image"),)
        for argv, duplicate in (
            (["prog", "--model", "free-image", "--model", "free-image"], "free-image"),
            (["prog", "--model", MODEL, "--model", MODEL], MODEL),
        ):
            with self.subTest(argv=argv):
                result = self._run_main(argv, discovered=discovered)
                self.assertEqual(result.code, 2)
                self.assertEqual(result.matrix.call_count, 0)
                self.assertIn("duplicate", result.stderr)
                self.assertIn(duplicate, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertNotIn("worst_case_time_h", result.stdout)

    def test_duplicate_catalog_ids_are_parser_error_before_matrix(self):
        # #147: duplicate ids in catalog discovery likewise fail cleanly
        # via default enrollment, before estimate/matrix/artifacts.
        discovered = (_candidate("free-a"), _candidate("free-a"), _candidate("free-b"))
        result = self._run_main(["prog"], discovered=discovered)
        self.assertEqual(result.code, 2)
        self.assertEqual(result.matrix.call_count, 0)
        self.assertIn("duplicate", result.stderr)
        self.assertIn("free-a", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("worst_case_time_h", result.stdout)

    def test_model_plus_include_muse_is_not_a_duplicate(self):
        result = self._run_main(["prog", "--model", MODEL, "--include-muse"],
                                discovered=())
        self.assertIsNone(result.code)
        self.assertEqual(result.matrix.call_args.kwargs["models"],
                         ["muse-ember-1.1:rgb"])

    def test_discovery_success_filters_text_only_from_default_enrollment(self):
        discovered = (_candidate("free-image"), _candidate("free-text", image=False))
        result = self._run_main(["prog", "--include-muse"], discovered=discovered)
        self.assertIsNone(result.code)
        self.assertEqual(result.matrix.call_args.kwargs["models"],
                         ["free-image", "muse-ember-1.1:rgb"])


    def test_matrix_estimate_uses_injected_policy(self):
        policy = ModelRequestPolicy(attempt_timeouts_seconds=(10, 10), max_attempts=2,
                                    backoff_base_seconds=1, backoff_max_seconds=8)
        self.assertEqual(policy.worst_case_seconds, 21.0)
        estimate = _matrix_estimate(model_count=2, scenario_count=7, seed_count=3,
                                    max_turns=12, policy=policy)
        self.assertEqual(estimate["episodes_per_model"], 21)
        self.assertEqual(estimate["episodes"], 42)
        self.assertEqual(estimate["max_policy_calls"], 504)
        self.assertEqual(estimate["max_attempts"], 1008)
        self.assertEqual(estimate["worst_case_seconds_per_turn"], 21.0)
        self.assertEqual(estimate["worst_case_seconds"], 10584)

    def test_matrix_estimate_defaults_match_live_policy(self):
        policy = model_request_policy()
        estimate = _matrix_estimate(model_count=1, scenario_count=7, seed_count=3,
                                    max_turns=12, policy=policy)
        self.assertEqual(estimate["episodes_per_model"], 21)
        self.assertEqual(estimate["episodes"], 21)
        self.assertEqual(estimate["max_policy_calls"], 252)
        self.assertEqual(estimate["max_attempts"], 756)
        self.assertAlmostEqual(estimate["worst_case_seconds"], 41402.088, places=6)
        self.assertAlmostEqual(estimate["worst_case_seconds"] / 3600, 11.50058, places=5)
        estimate15 = _matrix_estimate(model_count=15, scenario_count=7, seed_count=3,
                                      max_turns=12, policy=policy)
        self.assertEqual(estimate15["episodes"], 315)
        self.assertEqual(estimate15["max_attempts"], 11340)
        self.assertAlmostEqual(estimate15["worst_case_seconds"], 621031.32, places=4)
        self.assertAlmostEqual(estimate15["worst_case_seconds"] / 3600, 172.5087, places=5)

    def test_default_enrollment_over_cap_is_gated_before_matrix(self):
        discovered = tuple(_candidate(f"free-{suffix}") for suffix in "abcd")
        result = self._run_main(["prog"], discovered=discovered)
        self.assertEqual(result.code, 2)
        self.assertEqual(result.matrix.call_count, 0)
        self.assertIn("models=4", result.stdout)
        self.assertIn("episodes=84", result.stdout)
        self.assertIn("max_policy_calls=1008", result.stdout)
        self.assertIn("worst_case_time_h=", result.stdout)
        for suffix in "abcd":
            self.assertIn(f"free-{suffix}", result.stderr)
        self.assertIn("--max-models", result.stderr)
        self.assertIn("--yes", result.stderr)

    def test_cap_bypasses_run_matrix(self):
        cases = [
            (["prog", "--yes"], 4),
            (["prog", "--max-models=4"], 4),
            (["prog", "--max-models=1", "--yes"], 4),
            (["prog"], 3),
        ]
        for argv, count in cases:
            with self.subTest(argv=argv, count=count):
                discovered = tuple(_candidate(f"free-{suffix}") for suffix in "abcd"[:count])
                result = self._run_main(argv, discovered=discovered)
                self.assertIsNone(result.code)
                self.assertEqual(result.matrix.call_count, 1)

    def test_max_models_validation_precedes_discovery(self):
        result = self._run_main(["prog", "--max-models=0"],
                                discovered=(_candidate("free-a"),))
        self.assertEqual(result.code, 2)
        self.assertEqual(result.discover.call_count, 0)
        self.assertEqual(result.matrix.call_count, 0)

    def test_explicit_models_bypass_cap(self):
        discovered = tuple(_candidate(f"free-{suffix}") for suffix in "abcde")
        argv = ["prog"] + [item for suffix in "abcde" for item in ("--model", f"free-{suffix}")]
        result = self._run_main(argv, discovered=discovered)
        self.assertIsNone(result.code)
        self.assertEqual(result.matrix.call_count, 1)
        self.assertIn("enrollment=explicit", result.stdout)

        result = self._run_main(["prog", "--model", MODEL],
                                discovered=tuple(_candidate(f"free-{s}") for s in "abcd"))
        self.assertIsNone(result.code)
        self.assertEqual(result.matrix.call_count, 1)

    def test_include_muse_counts_toward_cap(self):
        discovered = tuple(_candidate(f"free-{suffix}") for suffix in "abc")
        result = self._run_main(["prog", "--include-muse"], discovered=discovered)
        self.assertEqual(result.code, 2)
        self.assertEqual(result.matrix.call_count, 0)
        self.assertIn(MODEL, result.stderr)
        for suffix in "abc":
            self.assertIn(f"free-{suffix}", result.stderr)

        discovered = tuple(_candidate(f"free-{suffix}") for suffix in "ab")
        result = self._run_main(["prog", "--include-muse"], discovered=discovered)
        self.assertIsNone(result.code)
        self.assertEqual(result.matrix.call_count, 1)

    def test_estimate_prints_prices_without_fabricated_total(self):
        discovered = (_candidate("free-a"), _candidate("free-b"))
        result = self._run_main(["prog", "--include-muse"], discovered=discovered)
        self.assertIsNone(result.code)
        self.assertIn("models=3", result.stdout)
        self.assertIn("episodes_per_model=21", result.stdout)
        self.assertIn("worst_case_seconds_per_turn=164.294", result.stdout)
        self.assertIn("worst_case_time_s=124206", result.stdout)
        self.assertIn("worst_case_time_h=", result.stdout)
        self.assertIn("enrollment=default", result.stdout)
        self.assertIn("catalog_status=ok", result.stdout)
        lines = result.stdout.splitlines()
        free_line = next(line for line in lines if line.startswith("candidate=free-a "))
        self.assertIn("input_price=0 ", free_line + " ")
        self.assertIn("output_price=0", free_line)
        muse_line = next(line for line in lines if line.startswith("candidate=muse-ember-1.1:rgb "))
        self.assertIn("input_price=0.07", muse_line)
        self.assertIn("output_price=0.35", muse_line)
        self.assertIn("paid_allowance_tokens_unknown=true", muse_line)
        self.assertNotIn("$", result.stdout)

    def test_degraded_discovery_estimates_single_muse_model(self):
        result = self._run_main(["prog", "--include-muse"],
                                discovery_exc=URLError("Name or service not known"))
        self.assertIsNone(result.code)
        self.assertIn("models=1", result.stdout)
        self.assertIn("catalog_status=unavailable-degraded", result.stdout)
        self.assertIn("worst_case_time_s=41402", result.stdout)


if __name__ == "__main__":
    unittest.main()
