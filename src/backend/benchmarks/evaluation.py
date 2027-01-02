"""Repeated-seed reporting for RoboArm's native scripted task suite.

This module evaluates RoboArm scenarios directly. It does not instantiate or
claim compatibility with the upstream LIBERO, CALVIN, or ManiSkill suites.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import argparse
from dataclasses import asdict
import json
import math
import platform
from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from roboarm.backends import package_version, resolve_sim_backend, sim_factory_for, simulator_metadata
from roboarm.evaluation import TaskOutcome, evaluate_scenario
from roboarm.scenarios import scenario_names
from roboarm.settings import SIM_BACKENDS, SIM_BACKEND_DEFAULT, SIM_BACKEND_ENV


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
    # Version dimension of the measurement (design spec section 7.14): the
    # simulator keys (``roboarm.backends.SIMULATOR_METADATA_KEYS``) plus the
    # python/numpy/pybullet the report was produced with, so a JSON report
    # carries the baseline it belongs to. Additive; reports built by hand
    # default to an empty mapping. The mapping is compared but excluded from
    # the hash (``hash=False``), keeping the frozen report hashable as before
    # the field was added; equal reports therefore hash equal.
    environment: dict[str, Any] = field(default_factory=dict, hash=False)


def environment_metadata(backend: str) -> dict[str, Any]:
    """``EvaluationReport.environment`` for ``backend`` (validates the name)."""
    return {
        **simulator_metadata(backend),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pybullet": package_version("pybullet"),
    }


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
                    sim_factory: Callable[..., Any] | None = None,
                    sim_backend: str | None = None) -> EvaluationReport:
    """Run every scenario/seed pair and return per-task and overall rates.

    Episodes are ordered by the caller's scenario order, then seed order. A
    failed episode remains in ``episodes`` and in the denominator; there is no
    filtering for timeout, rejected action, or unreachable target.
    ``sim_factory`` and ``sim_backend`` are forwarded to every
    :func:`evaluate_scenario` call; both ``None`` (the default) keeps the
    default PyBullet simulator. ``environment`` records the resolved
    backend's static version metadata before any episode runs (an unknown
    backend is rejected first): for ``coppeliasim`` that starts with the
    configured engine, remote API client version, and ``simulator_version``
    ``None``, and is augmented with the first non-empty live
    ``simulator_version`` and ``physics_engine`` observed during episode
    construction.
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
    custom_factory = sim_factory is not None and sim_backend is None
    resolved_backend = None if custom_factory else resolve_sim_backend(sim_backend)
    environment = (
        {
            "sim_backend": "custom",
            "physics_engine": None,
            "simulator_version": None,
            "remote_api_version": None,
        }
        if custom_factory
        else environment_metadata(resolved_backend)
    )
    observed: dict[str, str | None] = {}
    effective_factory = sim_factory
    if environment.get("simulator_version") is None or custom_factory:
        base_factory = sim_factory if sim_factory is not None else sim_factory_for(resolved_backend)

        def _recording_factory(scene, *, gui: bool = False):
            sim = base_factory(scene, gui=gui)
            if custom_factory:
                backend_attr = getattr(sim, "backend", None)
                if backend_attr and not observed.get("sim_backend"):
                    observed["sim_backend"] = str(backend_attr)
            version = getattr(sim, "simulator_version", None)
            if version and not observed.get("simulator_version"):
                observed["simulator_version"] = str(version)
            engine = getattr(sim, "physics_engine", None)
            if engine and not observed.get("physics_engine"):
                observed["physics_engine"] = str(engine)
            return sim

        effective_factory = _recording_factory

    episodes = tuple(
        evaluate_scenario(name, seed=seed, variation_cm=variation_cm, max_actions=max_actions,
                          sim_factory=effective_factory, sim_backend=sim_backend)
        for name in scenario_list
        for seed in seed_list
    )
    if observed:
        environment = {**environment, **observed}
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
        environment=environment,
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
    parser.add_argument("--sim-backend", choices=list(SIM_BACKENDS),
                        help=f"simulator backend for every episode (default: {SIM_BACKEND_DEFAULT}, "
                             f"or the {SIM_BACKEND_ENV} environment variable when set)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    selected = tuple(args.scenario) if args.scenario else scenario_names()
    seeds = tuple(range(args.seed_start, args.seed_start + args.repeats))
    report = evaluate_matrix(selected, seeds, variation_cm=args.variation_cm, max_actions=args.max_actions,
                             sim_backend=args.sim_backend)
    if args.json_output is not None:
        args.json_output.write_text(json.dumps(asdict(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    environment = report.environment
    print(f"simulator={environment.get('sim_backend')} engine={environment.get('physics_engine')} "
          f"version={environment.get('simulator_version')}")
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
