"""Agentic RoboArm probes adapted from CALVIN's tabletop lift tasks.

These are compatibility probes, not CALVIN benchmark results. The upstream
CALVIN policy implementation remains untouched under ``src/backend/benchmarks/upstream``.
RoboArm cannot faithfully represent CALVIN's lift-only oracle, articulated
fixtures, action space, proprioception, or long-horizon chains. To exercise its
existing closed-loop model harness, supported object-lift instructions are
extended to a pick-and-place goal and scored with RoboArm's independent
placement verifier.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

from benchmarks.converted.common import validate_image_model, write_golden_sidecars
from benchmarks.live_evaluation import IMAGE_INPUT_MODALITY, LiveMatrixReport, run_live_matrix
from roboarm.settings import MODEL, SIM_BACKENDS
from roboarm import verification
from roboarm.scenarios import make_scenario


@dataclass(frozen=True)
class CalvinAgenticCase:
    case_id: str
    source_instruction: str
    source_task: str
    source_success_rule: str
    color: str
    roboarm_scenario: str


# Source instructions/oracles are from CALVIN's
# calvin_models/conf/annotations/new_playtable_validation.yaml and
# calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml.
# Only tabletop blue/red lift cases fit RoboArm's object/color set and scene
# interface. Their actual RoboArm scoring rule is recorded separately below.
CALVIN_AGENTIC_CASES: Mapping[str, CalvinAgenticCase] = {
    "lift_blue_block_table": CalvinAgenticCase(
        case_id="lift_blue_block_table",
        source_instruction="grasp and lift the blue block",
        source_task="lift_object(block_blue, 0.05 m, table, base_link)",
        source_success_rule="CALVIN task oracle reports the blue block lifted 0.05 m from the table.",
        color="blue",
        roboarm_scenario="two_object_sort",
    ),
    "lift_red_block_table": CalvinAgenticCase(
        case_id="lift_red_block_table",
        source_instruction="grasp and lift the red block",
        source_task="lift_object(block_red, 0.05 m, table, base_link)",
        source_success_rule="CALVIN task oracle reports the red block lifted 0.05 m from the table.",
        color="red",
        roboarm_scenario="dense_cluster",
    ),
}


def get_case(case_id: str) -> CalvinAgenticCase:
    """Return a supported adapted case or explain why it is not in this slice."""
    try:
        return CALVIN_AGENTIC_CASES[case_id]
    except KeyError as exc:
        raise ValueError(
            f"unsupported CALVIN-to-RoboArm case {case_id!r}; supported: "
            f"{', '.join(CALVIN_AGENTIC_CASES)}"
        ) from exc


def adapted_task(case_id: str, seed: int, variation_cm: float = 2.0) -> str:
    """Build the actionable instruction, preserving the CALVIN source phrase."""
    case = get_case(case_id)
    scene = make_scenario(case.roboarm_scenario, seed, variation_cm)
    target = next(obj for obj in scene.objects if obj[0] == scene.target_id)
    if target[1] != case.color:
        raise RuntimeError(f"{case_id} scene target is {target[1]}, expected {case.color}")
    x, y = scene.goal_xy_cm
    return (
        f'CALVIN reference instruction: "{case.source_instruction}." '
        f"For this RoboArm adaptation, pick up the {case.color} cube "
        f"({target[0]}) and place it at x={x:.1f} cm, y={y:.1f} cm. "
        "The adapted task is complete only after release and stable placement."
    )


def harness_gold(case_id: str) -> dict[str, object]:
    """Return the RoboArm-side gold outcome, distinct from CALVIN's oracle."""
    case = get_case(case_id)
    scene = make_scenario(case.roboarm_scenario, seed=0)
    return {
        "source_benchmark": "CALVIN",
        "source_case": case.case_id,
        "source_success_rule": case.source_success_rule,
        "adapted_success_rule": (
            f"RoboArm verifier confirms target object released within {verification.STRICT_PLACEMENT_TOLERANCE_CM:g} cm of the "
            "drop zone, supported by the table, and stationary."
        ),
        "target_object_id": scene.target_id,
        "goal_xy_cm": scene.goal_xy_cm,
        "official_calvin_score": False,
    }


def run_calvin_agentic_cases(
    *,
    case_ids: Iterable[str] = ("lift_blue_block_table",),
    model_id: str = MODEL,
    seeds: Iterable[int] = (0,),
    artifact_root: str = "artifacts/calvin-agentic",
    variation_cm: float = 2.0,
    max_turns: int = 12,
    include_image: bool = True,
    episode_runner: Callable[..., object] | None = None,
    sim_backend: str | None = None,
) -> LiveMatrixReport:
    """Evaluate converted cases with the normal RoboArm live action loop.

    ``episode_runner`` is injectable for deterministic tests. Without one, the
    callback invokes the shared ``roboarm.harness.run_episode`` interface.
    """
    if not include_image:
        raise ValueError("image input is required for VLA evaluation")
    cases = tuple(get_case(case_id) for case_id in case_ids)
    if not cases:
        raise ValueError("case_ids must not be empty")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("case_ids must not contain duplicates")
    case_by_id = {case.case_id: case for case in cases}
    case_labels = tuple(case.case_id for case in cases)
    modality = IMAGE_INPUT_MODALITY

    if episode_runner is None:
        from roboarm.harness import run_episode

        def episode_runner(**kwargs):
            case = case_by_id[kwargs["scenario"]]
            return run_episode(
                kwargs["task"], gui=False, max_turns=kwargs["max_turns"],
                scenario=case.roboarm_scenario, seed=kwargs["seed"],
                variation_cm=kwargs["variation_cm"], model_id=kwargs["model_id"],
                model_supports_image=kwargs["include_image"],
                structured_output=kwargs["structured_output"],
                session_id=kwargs["session_id"], on_request=kwargs["on_request"],
                on_observation=kwargs["on_observation"],
                on_action_result=kwargs["on_action_result"],
                sim_backend=kwargs.get("sim_backend"),
            )

    report = run_live_matrix(
        models=(model_id,),
        scenarios=case_labels,
        seeds=tuple(seeds),
        artifact_root=artifact_root,
        episode_runner=episode_runner,
        task_factory=lambda case_id, seed: adapted_task(case_id, seed, variation_cm),
        modality_by_model={model_id: modality},
        model_ids_by_label={model_id: model_id},
        variation_cm=variation_cm,
        max_turns=max_turns,
        sim_backend=sim_backend,
    )
    write_golden_sidecars(report, lambda episode: harness_gold(episode.scenario))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CALVIN lift-instruction compatibility probes through RoboArm's LLM harness"
    )
    parser.add_argument("--case", action="append", choices=tuple(CALVIN_AGENTIC_CASES),
                        help="converted CALVIN lift case; repeat to evaluate both colors")
    parser.add_argument("--model", default=MODEL,
                        help=f"image-capable model ID: configured default {MODEL!r} "
                             "or a current free catalog vision model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variation-cm", type=float, default=2.0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--artifact-root", default="artifacts/calvin-agentic")
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS), default=None,
                        help="simulator backend (defaults to ROBOARM_SIM_BACKEND / pybullet)")
    args = parser.parse_args()
    if args.max_turns < 1 or not 0 <= args.variation_cm <= 6:
        parser.error("--max-turns must be positive and --variation-cm in [0, 6]")
    try:
        validate_image_model(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    report = run_calvin_agentic_cases(
        case_ids=args.case or ("lift_blue_block_table",), model_id=args.model,
        seeds=(args.seed,), artifact_root=args.artifact_root,
        variation_cm=args.variation_cm, max_turns=args.max_turns,
        include_image=True,
        sim_backend=args.sim_backend,
    )
    for episode in report.episodes:
        print(f"case={episode.scenario} model={episode.model_id} seed={episode.seed} "
              f"success={episode.success} modality={episode.modality} "
              f"artifact_dir={episode.artifact_dir} error={episode.error}")
    print("score_scope=RoboArm adaptation; not an official CALVIN result")


if __name__ == "__main__":
    main()
