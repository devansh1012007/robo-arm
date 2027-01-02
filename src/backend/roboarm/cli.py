"""User-facing CLI for scripted evaluation and the modular RoboArm harness."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from .evaluation import evaluate_scenario, run_catalog
from .harness import run_episode
from .run_logging import default_run_dir
from .scenarios import scenario_names
from .settings import (
    MODEL,
    PERCEPTION_MODES,
    PERCEPTION_MODE_DEFAULT,
    PERCEPTION_MODE_ENV,
    SIM_BACKENDS,
    SIM_BACKEND_DEFAULT,
    SIM_BACKEND_ENV,
)


def run(
    task: str,
    *,
    gui: bool = False,
    max_turns: int = 24,
    scenario: str = "two_object_sort",
    seed: int = 0,
    variation_cm: float = 0.0,
    model: bool = False,
    model_id: str | None = None,
    model_supports_image: bool | None = None,
    structured_output: bool | None = None,
    session_id: str | None = None,
    on_request: Callable | None = None,
    on_observation: Callable | None = None,
    on_action_result: Callable | None = None,
    artifact_dir: str | Path | None = None,
    disable_run_artifacts: bool = False,
    sim_backend: str | None = None,
    perception_mode: str | None = None,
):
    """Compatibility facade: offline baseline or the shared agentic harness.

    ``--model`` runs write per-run artifacts by default (see
    ``roboarm.run_logging``); pass ``artifact_dir`` to override the
    directory or ``disable_run_artifacts=True`` to turn logging off.
    Scripted (non-model) runs are not logged: they have no model loop and
    already report through the evaluation path.

    ``sim_backend`` selects the simulator for either path (a name from
    ``roboarm.settings.SIM_BACKENDS``; ``None`` resolves the
    ``ROBOARM_SIM_BACKEND`` setting, PyBullet by default).
    """
    if not model:
        if artifact_dir is not None and not disable_run_artifacts:
            print("warning: run artifacts are only written for --model runs; ignoring artifact_dir")
        outcome = evaluate_scenario(scenario, seed=seed, variation_cm=variation_cm, gui=gui,
                                    sim_backend=sim_backend, perception_mode=perception_mode)
        print(
            f"offline scenario={outcome.scenario} seed={outcome.seed} success={outcome.success} "
            f"grasped={outcome.grasped} distance_cm={outcome.distance_cm} detail={outcome.detail}"
        )
        return outcome
    selected_artifact_dir = None
    if not disable_run_artifacts:
        selected_artifact_dir = (
            Path(artifact_dir) if artifact_dir is not None else default_run_dir(task)
        )
    return run_episode(
        task,
        gui=gui,
        max_turns=max_turns,
        scenario=scenario,
        seed=seed,
        variation_cm=variation_cm,
        model_id=model_id or MODEL,
        model_supports_image=model_supports_image,
        structured_output=structured_output,
        session_id=session_id,
        on_request=on_request,
        on_observation=on_observation,
        on_action_result=on_action_result,
        artifact_dir=selected_artifact_dir,
        sim_backend=sim_backend,
        perception_mode=perception_mode,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RoboArm simulation and modular agentic harness")
    parser.add_argument("task", nargs="?", default="pick up the blue cube and place it near x=54 cm, y=8 cm")
    parser.add_argument("--gui", action="store_true", help="show the simulator 3D workspace window")
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--scenario", choices=scenario_names(), default="two_object_sort")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variation-cm", type=float, default=0.0)
    parser.add_argument("--model", action="store_true", help=f"run image-capable OpenCode model {MODEL}")
    parser.add_argument("--artifact-dir", "--run-artifact-dir", dest="artifact_dir", type=Path, default=None,
                        help="directory for per-run model artifacts (default: artifacts/runs/<timestamp>-<task-slug>-<rand6>/; "
                             "must be new or empty when overridden; ignored for scripted/catalog runs)")
    parser.add_argument("--no-run-logging", "--disable-run-logging", "--no-artifacts",
                        dest="disable_run_artifacts", action="store_true",
                        help="disable automatic per-run artifact logging for --model runs")
    parser.add_argument("--evaluate-catalog", action="store_true", help="run offline scripted episodes across all scenarios")
    parser.add_argument("--max-tasks", type=int, default=None, help="bound catalog evaluation to the first N scenarios")
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS),
                        help=f"simulator backend for scripted and --model runs (default: {SIM_BACKEND_DEFAULT}, "
                             f"or the {SIM_BACKEND_ENV} environment variable when set)")
    parser.add_argument("--perception-mode", choices=list(PERCEPTION_MODES),
                        help=f"perception provider for scripted and --model runs (default: {PERCEPTION_MODE_DEFAULT}, "
                             f"or the {PERCEPTION_MODE_ENV} environment variable when set; detector tiers "
                             "need requirements-perception.txt)")
    args = parser.parse_args()
    if args.max_turns < 1:
        parser.error("max-turns must be positive")
    if not 0 <= args.variation_cm <= 6:
        parser.error("variation-cm must be between 0 and 6")
    if args.max_tasks is not None and args.max_tasks < 1:
        parser.error("max-tasks must be positive")
    if args.evaluate_catalog:
        if args.model:
            parser.error("--evaluate-catalog is offline; omit --model")
        if args.gui:
            print("warning: --gui is ignored for --evaluate-catalog (catalog runs are headless)", file=sys.stderr)
        if args.artifact_dir is not None and not args.disable_run_artifacts:
            print("warning: --artifact-dir is ignored for --evaluate-catalog (scripted runs are not logged)")
        outcomes = run_catalog(seed=args.seed, variation_cm=args.variation_cm, max_tasks=args.max_tasks,
                               sim_backend=args.sim_backend, perception_mode=args.perception_mode)
        for outcome in outcomes:
            print(
                f"scenario={outcome.scenario} success={outcome.success} grasped={outcome.grasped} "
                f"distance_cm={outcome.distance_cm} detail={outcome.detail}"
            )
        passed = sum(item.success for item in outcomes)
        print(f"summary: {passed}/{len(outcomes)} successful")
        return
    if args.max_tasks is not None:
        print("warning: --max-tasks is only used with --evaluate-catalog; ignoring --max-tasks", file=sys.stderr)
    run(
        args.task,
        gui=args.gui,
        max_turns=args.max_turns,
        scenario=args.scenario,
        seed=args.seed,
        variation_cm=args.variation_cm,
        model=args.model,
        artifact_dir=args.artifact_dir,
        disable_run_artifacts=args.disable_run_artifacts,
        sim_backend=args.sim_backend,
        perception_mode=args.perception_mode,
    )


if __name__ == "__main__":
    main()
