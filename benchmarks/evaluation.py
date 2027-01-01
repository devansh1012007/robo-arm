"""Repeated-seed reporting for RoboArm's native scripted task suite.

This module evaluates RoboArm scenarios directly. It does not instantiate or
claim compatibility with the upstream LIBERO, CALVIN, or ManiSkill suites.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable

from roboarm.evaluation import TaskOutcome, evaluate_scenario
from roboarm.scenarios import scenario_names


@dataclass(frozen=True)
class TaskSummary:
    scenario: str
    episode_count: int
    success_count: int
    failure_count: int
    success_rate: float
    failure_details: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationReport:
    scenarios: tuple[str, ...]
    seeds: tuple[int, ...]
    episodes: tuple[TaskOutcome, ...]
    tasks: tuple[TaskSummary, ...]
    episode_count: int
    success_count: int
    failure_count: int
    success_rate: float


def _as_nonempty_tuple(values: Iterable, label: str) -> tuple:
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{label} must be an iterable with at least one item") from exc
    if not result:
        raise ValueError(f"{label} must contain at least one item")
    return result


def evaluate_matrix(scenarios: Iterable[str], seeds: Iterable[int], *,
                    variation_cm: float = 0.0, max_actions: int = 6,
                    sim_factory: Callable[..., Any] | None = None) -> EvaluationReport:
    """Run every scenario/seed pair and return per-task and overall rates.

    Episodes are ordered by the caller's scenario order, then seed order. A
    failed episode remains in ``episodes`` and in the denominator; there is no
    filtering for timeout, rejected action, or unreachable target.
    A caller-supplied ``sim_factory`` is forwarded to every
    :func:`evaluate_scenario` call; ``None`` (the default) keeps the default
    PyBullet simulator and the call shape earlier releases used.
    """
    scenario_list = _as_nonempty_tuple(scenarios, "scenarios")
    seed_list = _as_nonempty_tuple(seeds, "seeds")
    known = set(scenario_names())
    if any(not isinstance(name, str) or name not in known for name in scenario_list):
        invalid = tuple(name for name in scenario_list if not isinstance(name, str) or name not in known)
        raise ValueError(f"unknown scenario(s): {invalid!r}")
    if len(set(scenario_list)) != len(scenario_list):
        raise ValueError("scenarios must not contain duplicates")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("seeds must be integers")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must not contain duplicates")
    if isinstance(variation_cm, bool) or not isinstance(variation_cm, (int, float)):
        raise ValueError("variation_cm must be a finite number between 0 and 6")
    variation_cm = float(variation_cm)
    if not math.isfinite(variation_cm) or not 0 <= variation_cm <= 6:
        raise ValueError("variation_cm must be between 0 and 6")
    if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
        raise ValueError("max_actions must be a positive integer")

    # The default path keeps its historical ``evaluate_scenario`` call shape so
    # strict-signature stand-ins patched over ``evaluate_scenario`` keep
    # working; a caller-supplied factory is forwarded explicitly.
    factory_kwargs = {} if sim_factory is None else {"sim_factory": sim_factory}
    episodes = tuple(
        evaluate_scenario(name, seed=seed, variation_cm=variation_cm, max_actions=max_actions,
                          **factory_kwargs)
        for name in scenario_list
        for seed in seed_list
    )
    task_summaries = []
    for name in scenario_list:
        task_episodes = tuple(item for item in episodes if item.scenario == name)
        successes = sum(item.success for item in task_episodes)
        failures = tuple(item.detail for item in task_episodes if not item.success)
        count = len(task_episodes)
        task_summaries.append(TaskSummary(name, count, successes, count - successes,
                                          successes / count, failures))
    success_count = sum(item.success for item in episodes)
    episode_count = len(episodes)
    return EvaluationReport(
        scenarios=scenario_list,
        seeds=seed_list,
        episodes=episodes,
        tasks=tuple(task_summaries),
        episode_count=episode_count,
        success_count=success_count,
        failure_count=episode_count - success_count,
        success_rate=success_count / episode_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Repeated-seed evaluation of native RoboArm scripted scenarios")
    parser.add_argument("--repeats", type=int, default=1, help="number of distinct seeds to run per scenario")
    parser.add_argument("--seed-start", type=int, default=0, help="first seed in the contiguous seed range")
    parser.add_argument("--scenario", action="append", choices=scenario_names(),
                        help="scenario to include; may be repeated (default: all native scenarios)")
    parser.add_argument("--variation-cm", type=float, default=0.0)
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--json-output", type=Path,
                        help="write the full report and replayable action traces to this JSON file")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    selected = tuple(args.scenario) if args.scenario else scenario_names()
    seeds = tuple(range(args.seed_start, args.seed_start + args.repeats))
    report = evaluate_matrix(selected, seeds, variation_cm=args.variation_cm, max_actions=args.max_actions)
    if args.json_output is not None:
        args.json_output.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    for task in report.tasks:
        print(f"scenario={task.scenario} successes={task.success_count}/{task.episode_count} "
              f"failures={task.failure_count} success_rate={task.success_rate:.3f}")
        for episode in report.episodes:
            if episode.scenario == task.scenario and not episode.success:
                print(f"  seed={episode.seed} detail={episode.detail}")
    print(f"overall: successes={report.success_count}/{report.episode_count} "
          f"failures={report.failure_count} success_rate={report.success_rate:.3f}")


if __name__ == "__main__":
    main()
