#!/usr/bin/env python3
"""Inspect, build, export (.ttt), or run scripted pre-made-asset CoppeliaSim scenarios."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from roboarm.backends.coppelia.scenarios import (
    ARM_CATALOG,
    CoppeliaScenarioRunner,
    make_scenario,
    resolve_coppeliasim_root,
    scenario_names,
    validate_scenario,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available pre-made-asset scenarios.")
    parser.add_argument("--describe", metavar="SCENARIO", help="Validate and print JSON spec of a scenario offline.")
    parser.add_argument(
        "--scenario",
        default="single_arm_robotics_lab",
        choices=scenario_names(),
        help="Scenario to load and run scripted IK waypoints for.",
    )
    parser.add_argument("--all", action="store_true", help="Run all built-in scenarios sequentially.")
    parser.add_argument("--host", default="127.0.0.1", help="CoppeliaSim ZeroMQ host.")
    parser.add_argument("--port", type=int, default=23000, help="CoppeliaSim ZeroMQ port.")
    parser.add_argument("--engine", default="mujoco", help="Physics engine (mujoco, bullet, ode, newton).")
    parser.add_argument("--coppeliasim-root", default=None, help="Optional CoppeliaSim installation directory.")
    parser.add_argument("--save-scene", default=None, help="Optional output .ttt path (or directory with --all).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for name in scenario_names():
            spec = make_scenario(name)
            arms_str = ", ".join(f"{a.name}({a.arm_key})" for a in spec.arms)
            print(f"{name} [{spec.category}] arms=[{arms_str}] base={spec.base_scene_rel_path}")
            print(f"  {spec.description}")
        return 0

    if args.describe:
        spec = make_scenario(args.describe)
        root = resolve_coppeliasim_root(args.coppeliasim_root)
        errors = validate_scenario(spec, coppeliasim_root=root)
        payload = {
            "name": spec.name,
            "category": spec.category,
            "description": spec.description,
            "base_scene_rel_path": spec.base_scene_rel_path,
            "arms": [
                {
                    "name": a.name,
                    "arm_key": a.arm_key,
                    "display_name": ARM_CATALOG[a.arm_key].display_name,
                    "is_franka": ARM_CATALOG[a.arm_key].is_franka,
                    "model_rel_path": ARM_CATALOG[a.arm_key].model_rel_path,
                }
                for a in spec.arms
            ],
            "props": [p.model_rel_path for p in spec.props],
            "waypoints": [w.label for w in spec.waypoints],
            "valid": not errors,
            "errors": errors,
        }
        print(json.dumps(payload, indent=2))
        return 0 if not errors else 1

    targets = list(scenario_names()) if args.all else [args.scenario]
    reports = []
    for name in targets:
        runner = CoppeliaScenarioRunner(
            name,
            host=args.host,
            port=args.port,
            physics_engine=args.engine,
            coppeliasim_root=args.coppeliasim_root,
        )
        try:
            waypoints = runner.run_scripted()
            saved_path = None
            if args.save_scene:
                out = Path(args.save_scene)
                if args.all or out.is_dir() or not str(out).endswith(".ttt"):
                    out = out / f"{name}.ttt"
                saved_path = runner.save_scene(out)
            reports.append({
                "summary": runner.summary(),
                "waypoints": waypoints,
                "saved_scene": saved_path,
            })
        finally:
            runner.close()

    print(json.dumps(reports if args.all else reports[0], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
