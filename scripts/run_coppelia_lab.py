#!/usr/bin/env python3
"""Inspect or launch a complex dual-arm lab environment in CoppeliaSim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from roboarm.backends.coppelia.labs import (
    CoppeliaLabEnvironment,
    arm_base_separation_m,
    lab_names,
    make_lab,
    shared_workspace_overlap,
    validate_lab,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available dual-arm lab environments.")
    parser.add_argument("--describe", metavar="LAB", help="Validate and print JSON description of a lab offline.")
    parser.add_argument("--lab", default="dual_arm_handoff_lab", choices=lab_names(), help="Lab to build in CoppeliaSim.")
    parser.add_argument("--host", default="127.0.0.1", help="CoppeliaSim ZeroMQ host.")
    parser.add_argument("--port", type=int, default=23000, help="CoppeliaSim ZeroMQ port.")
    parser.add_argument("--engine", default="mujoco", help="Physics engine (mujoco, bullet, ode, newton).")
    parser.add_argument("--steps", type=int, default=20, help="Simulation steps to advance after building.")
    parser.add_argument("--no-arms", action="store_true", help="Build fixtures and objects without loading Panda .ttm models.")
    parser.add_argument("--hold", action="store_true", help="Keep the scene alive until Ctrl+C.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for name in lab_names():
            spec = make_lab(name)
            print(f"{name}: {spec.description}")
        return 0

    if args.describe:
        spec = make_lab(args.describe)
        errors = validate_lab(spec)
        payload = {
            "name": spec.name,
            "description": spec.description,
            "arms": [a.name for a in spec.arms],
            "fixtures": len(spec.fixtures),
            "objects": len(spec.objects),
            "arm_separation_m": round(arm_base_separation_m(spec), 3),
            "shared_workspace_overlap": shared_workspace_overlap(spec),
            "handoff_zone_m": spec.handoff_zone_m,
            "valid": not errors,
            "errors": errors,
        }
        print(json.dumps(payload, indent=2))
        return 0 if not errors else 1

    env = CoppeliaLabEnvironment(
        args.lab,
        host=args.host,
        port=args.port,
        physics_engine=args.engine,
        load_arms=not args.no_arms,
    )
    try:
        env.step(args.steps)
        print(json.dumps(env.summary(), indent=2))
        if args.hold:
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
