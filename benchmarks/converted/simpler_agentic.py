"""SIMPLER task-shaped cases routed through RoboArm's agentic harness.

These are explicitly RoboArm surrogates, not SIMPLER environment rollouts or
SIMPLER scores. SIMPLER's tasks use different robots, actions, objects, and
oracles. Source task names are retained for traceability; original VLA policy
code remains untouched in the upstream checkout and is never imported here.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboarm.scenarios import make_scenario
from benchmarks.converted.common import validate_image_model, write_golden_sidecars
from benchmarks.live_evaluation import IMAGE_INPUT_MODALITY, run_live_matrix
from roboarm.backends import resolve_sim_backend
from roboarm.settings import MODEL, SIM_BACKENDS
from roboarm import verification


@dataclass(frozen=True)
class SimplerSurrogateCase:
    source_task_id: str
    scenario: str
    target_id: str
    prompt: str
    expected_goal_xy_cm: tuple[float, float]
    conversion_note: str


_GOOGLE_PICK_NOTE = (
    "Pick-only SIMPLER behavior is extended to RoboArm pick-and-place because "
    "RoboArm's independent success oracle requires a released object at a goal. "
    "The source can, robot, camera, and physical scene are not reproduced."
)

SURROGATE_CASES: dict[str, SimplerSurrogateCase] = {
    "google_robot_pick_coke_can": SimplerSurrogateCase(
        source_task_id="google_robot_pick_coke_can",
        scenario="two_object_sort",
        target_id="blue-cube",
        prompt=(
            "RoboArm surrogate inspired by SIMPLER google_robot_pick_coke_can: "
            "pick up the blue cube named blue-cube and place it at x=54 cm, y=8 cm. "
            "Use the camera and metric sensor summary, then verify the release."
        ),
        expected_goal_xy_cm=(54.0, 8.0),
        conversion_note=_GOOGLE_PICK_NOTE,
    ),
    "google_robot_pick_object": SimplerSurrogateCase(
        source_task_id="google_robot_pick_object",
        scenario="four_object_clutter",
        target_id="blue-cube",
        prompt=(
            "RoboArm surrogate inspired by SIMPLER google_robot_pick_object: "
            "pick up the blue cube named blue-cube and place it at x=54 cm, y=8 cm. "
            "Use the camera and metric sensor summary, then verify the release."
        ),
        expected_goal_xy_cm=(54.0, 8.0),
        conversion_note=_GOOGLE_PICK_NOTE,
    ),
}

UNSUPPORTED_TASKS: dict[str, str] = {
    "google_robot_move_near": "relative object-to-object placement is not represented by RoboArm's fixed drop-zone oracle",
    "google_robot_open_drawer": "no articulated drawer or joint-state oracle",
    "google_robot_close_drawer": "no articulated drawer or joint-state oracle",
    "google_robot_place_in_closed_drawer": "no drawer geometry or containment oracle",
    "widowx_spoon_on_towel": "no towel, spoon, or deformable-object task support",
    "widowx_carrot_on_plate": "no plate asset or food-object task support",
    "widowx_stack_cube": "stacking and support-relation scoring are not implemented",
    "widowx_put_eggplant_in_basket": "no basket containment or corresponding object assets",
}


def get_case(source_task_id: str) -> SimplerSurrogateCase:
    """Return one documented RoboArm surrogate or explain why it is unsupported."""
    try:
        case = SURROGATE_CASES[source_task_id]
    except KeyError:
        if source_task_id in UNSUPPORTED_TASKS:
            raise ValueError(f"SIMPLER task {source_task_id!r} unsupported: {UNSUPPORTED_TASKS[source_task_id]}")
        raise ValueError(f"unknown SIMPLER task id: {source_task_id!r}") from None

    scene = make_scenario(case.scenario, seed=0, variation_cm=0)
    if case.target_id != scene.target_id:
        raise RuntimeError(f"surrogate target drift for {source_task_id}: expected {scene.target_id}")
    if case.expected_goal_xy_cm != scene.goal_xy_cm:
        raise RuntimeError(f"surrogate goal drift for {source_task_id}: expected {scene.goal_xy_cm}")
    return case


def golden_answer(source_task_id: str) -> dict[str, Any]:
    """Return RoboArm's independent physical success contract for a surrogate.

    This is not SIMPLER's original golden result. The outcome must be returned
    by RoboArm's simulator verifier after the model releases the named object.
    """
    case = get_case(source_task_id)
    return {
        "source_task_id": source_task_id,
        "surrogate": True,
        "target_id": case.target_id,
        "goal_xy_cm": list(case.expected_goal_xy_cm),
        "must_be_released": True,
        "must_be_on_table": True,
        "must_be_stationary": True,
        "max_goal_distance_cm": verification.STRICT_PLACEMENT_TOLERANCE_CM,
        "conversion_note": case.conversion_note,
    }


def run_case(
    source_task_id: str,
    *,
    model_id: str = MODEL,
    seed: int = 0,
    variation_cm: float = 2.0,
    max_turns: int = 12,
    artifact_root: str | Path = "artifacts/live-evaluation/simpler-surrogates",
    modality: str = IMAGE_INPUT_MODALITY,
    episode_runner=None,
    sim_backend: str | None = None,
):
    """Run one converted case through RoboArm's live LLM-action harness.

    Model inference is real and requires the credentials configured by RoboArm.
    Callers should use one seed and no more than 12 turns for smoke runs.
    """
    if modality != IMAGE_INPUT_MODALITY:
        raise ValueError("image input is required for VLA evaluation")
    case = get_case(source_task_id)
    report = run_live_matrix(
        models=(model_id,),
        scenarios=(case.scenario,),
        seeds=(seed,),
        artifact_root=artifact_root, episode_runner=episode_runner,
        task_factory=lambda _scenario, _seed: case.prompt,
        modality_by_model={model_id: modality},
        model_ids_by_label={model_id: model_id},
        variation_cm=variation_cm,
        max_turns=max_turns,
        sim_backend=sim_backend,
    )
    write_golden_sidecars(report, lambda _episode: golden_answer(source_task_id))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a SIMPLER-shaped tabletop task through RoboArm's LLM harness"
    )
    parser.add_argument("--case", choices=tuple(SURROGATE_CASES), default="google_robot_pick_coke_can")
    parser.add_argument("--model", default=MODEL,
                        help=f"image-capable model ID: configured default {MODEL!r} "
                             "or a current free catalog vision model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variation-cm", type=float, default=2.0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--artifact-root", default="artifacts/live-evaluation/simpler-surrogates")
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS), default=None,
                        help="simulator backend (defaults to ROBOARM_SIM_BACKEND / pybullet)")
    args = parser.parse_args()
    if args.max_turns < 1 or not 0 <= args.variation_cm <= 6:
        parser.error("--max-turns must be positive and --variation-cm must be in [0, 6]")
    try:
        modality = validate_image_model(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    case = get_case(args.case)
    resolved = resolve_sim_backend(args.sim_backend)
    scorer = "bullet" if resolved == "pybullet" else resolved
    print(f"translated_task={case.source_task_id} model={args.model}")
    print(f"prompt={case.prompt}")
    print(f"score=RoboArm {scorer} oracle; not an official SIMPLER score")
    report = run_case(
        args.case, model_id=args.model, seed=args.seed, variation_cm=args.variation_cm,
        max_turns=args.max_turns, artifact_root=args.artifact_root,
        modality=modality,
        sim_backend=args.sim_backend,
    )
    for episode in report.episodes:
        print(f"success={episode.success} error={episode.error} artifact_dir={episode.artifact_dir}")
    print(f"success_rate={report.success_rate_by_model}")


if __name__ == "__main__":
    main()
