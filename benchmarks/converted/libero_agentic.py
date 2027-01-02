"""Translate a few LIBERO task shapes into RoboArm agentic episodes.

These are harness probes, not official LIBERO evaluations. The upstream VLA
policy loaders and benchmark runtime are deliberately not imported here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import argparse
from pathlib import Path

from benchmarks.converted.common import validate_image_model, write_golden_sidecars
from benchmarks.live_evaluation import IMAGE_INPUT_MODALITY, run_live_matrix
from roboarm.backends import resolve_sim_backend
from roboarm.settings import MODEL, SIM_BACKENDS
from roboarm import verification


@dataclass(frozen=True)
class RoboArmGolden:
    """Expected RoboArm outcome, scored by its independent backend placement oracle."""

    target_id: str = "blue-cube"
    goal_xy_cm: tuple[float, float] = (54.0, 8.0)
    requires_release: bool = True
    requires_on_table: bool = True
    requires_stationary: bool = True
    tolerance_cm: float = field(default_factory=lambda: verification.STRICT_PLACEMENT_TOLERANCE_CM)


@dataclass(frozen=True)
class ConvertedLiberoCase:
    case_id: str
    suite: str
    source_task_id: str
    source_instruction: str
    adapted_instruction: str
    scenario: str = "two_object_sort"
    golden: RoboArmGolden = field(default_factory=RoboArmGolden)


@dataclass(frozen=True)
class UnsupportedLiberoCase:
    case_id: str
    suite: str
    source_task_id: str
    reason: str


# These three canonical task types are translated into RoboArm's actual
# objects and fixed drop zone. The source strings are lineage labels only;
# the model receives adapted_instruction because LIBERO assets are absent.
LIBERO_CASES: tuple[ConvertedLiberoCase, ...] = (
    ConvertedLiberoCase(
        "object_alphabet_soup_basket", "libero_object",
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "Pick up the alphabet soup and place it in the basket.",
        "Pick up the blue cube and place it in the drop zone at x=54 cm, y=8 cm.",
    ),
    ConvertedLiberoCase(
        "spatial_black_bowl_plate", "libero_spatial",
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "Pick up the black bowl between the plate and the ramekin and place it on the plate.",
        "Lift the blue cube and set it down in the marked drop zone centered at x=54 cm, y=8 cm.",
    ),
    ConvertedLiberoCase(
        "goal_bowl_plate", "libero_goal",
        "put_the_bowl_on_the_plate",
        "Put the bowl on the plate.",
        "Transfer the blue cube onto the marked drop zone at (54 cm, 8 cm).",
    ),
)

UNSUPPORTED_CASES: tuple[UnsupportedLiberoCase, ...] = (
    UnsupportedLiberoCase(
        "goal_open_drawer", "libero_goal", "open_the_middle_drawer_of_the_cabinet",
        "RoboArm has no articulated cabinet or open/close action.",
    ),
    UnsupportedLiberoCase(
        "goal_turn_on_stove", "libero_goal", "turn_on_the_stove",
        "RoboArm has no appliance state or switch interaction.",
    ),
    UnsupportedLiberoCase(
        "libero10_two_object_chain", "libero_10",
        "put_both_objects_in_the_basket_then_close_the_drawer",
        "RoboArm's task oracle covers one target object and one placement, not multi-stage articulated tasks.",
    ),
)

_BY_ID = {case.case_id: case for case in LIBERO_CASES}


def get_case(case_id: str) -> ConvertedLiberoCase:
    try:
        return _BY_ID[case_id]
    except KeyError as exc:
        unsupported = next((case for case in UNSUPPORTED_CASES if case.case_id == case_id), None)
        if unsupported is not None:
            raise ValueError(f"{case_id} is unsupported: {unsupported.reason}") from exc
        raise ValueError(f"unknown converted LIBERO case: {case_id}") from exc


def run_case(case_id: str, *, seed: int = 0, variation_cm: float = 2.0,
             max_turns: int = 12, model_id: str = MODEL,
             include_image: bool = True,
             artifact_root: str | Path = "artifacts/libero-agentic",
             episode_runner=None,
             sim_backend: str | None = None):
    """Run one translated case with RoboArm's LLM action loop and oracle."""
    if not include_image:
        raise ValueError("image input is required for VLA evaluation")
    case = get_case(case_id)
    label = f"libero-adapted:{case.case_id}:{model_id}"
    modality = IMAGE_INPUT_MODALITY
    report = run_live_matrix(
        models=(label,), scenarios=(case.scenario,), seeds=(seed,),
        artifact_root=artifact_root, episode_runner=episode_runner,
        task_factory=lambda _scenario, _seed: case.adapted_instruction,
        modality_by_model={label: modality},
        model_ids_by_label={label: model_id},
        variation_cm=variation_cm, max_turns=max_turns,
        sim_backend=sim_backend,
    )
    resolved = resolve_sim_backend(sim_backend)
    scorer = "bullet" if resolved == "pybullet" else resolved
    golden = {
        "case_id": case.case_id,
        "source_suite": case.suite,
        "source_task_id": case.source_task_id,
        "source_instruction": case.source_instruction,
        "official_libero_score": False,
        "scorer": f"RoboArm independent {scorer} placement oracle",
        "expected_target_id": case.golden.target_id,
        "expected_goal_xy_cm": case.golden.goal_xy_cm,
        "requires_release": case.golden.requires_release,
        "requires_on_table": case.golden.requires_on_table,
        "requires_stationary": case.golden.requires_stationary,
        "tolerance_cm": case.golden.tolerance_cm,
    }
    write_golden_sidecars(report, lambda _episode: golden)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one LIBERO-shaped task through the RoboArm agentic harness")
    parser.add_argument("--case", choices=tuple(_BY_ID), default=LIBERO_CASES[0].case_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variation-cm", type=float, default=2.0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--model", default=MODEL,
                        help=f"image-capable model ID: configured default {MODEL!r} "
                             "or a current free catalog vision model")
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/libero-agentic"))
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS), default=None,
                        help="simulator backend (defaults to ROBOARM_SIM_BACKEND / pybullet)")
    args = parser.parse_args()
    if args.max_turns < 1 or not 0 <= args.variation_cm <= 6:
        parser.error("--max-turns must be positive and --variation-cm must be in [0, 6]")
    try:
        validate_image_model(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    case = get_case(args.case)
    resolved = resolve_sim_backend(args.sim_backend)
    scorer = "bullet" if resolved == "pybullet" else resolved
    print(f"translated_case={case.case_id} source_suite={case.suite} model={args.model}")
    print(f"source_instruction={case.source_instruction}")
    print(f"roboarm_instruction={case.adapted_instruction}")
    print(f"score=RoboArm {scorer} release/goal/table/stability oracle; not an official LIBERO score")
    report = run_case(args.case, seed=args.seed, variation_cm=args.variation_cm,
                      max_turns=args.max_turns, model_id=args.model,
                      include_image=True, artifact_root=args.artifact_root,
                      sim_backend=args.sim_backend)
    print(f"success_rate={report.success_rate_by_model}")
    print(f"episodes={len(report.episodes)} artifacts={args.artifact_root / report.run_id}")


if __name__ == "__main__":
    main()
