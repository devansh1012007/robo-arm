# Repository Guidelines

## Project Structure

`src/backend/roboarm/` contains the Python package: simulation, virtual camera, perception, intent/model handling, verification, scenarios, settings, and CLI. `tests/backend/` contains `unittest` coverage for those modules and evaluation flows (mirroring the `src/backend/` service). `src/backend/benchmarks/` holds native evaluation runners and lightweight adapters; benchmark-specific upstream checkouts are local references and are git-ignored. `src/frontend/` holds the standalone static landing page HTML. `docker/` holds the single compose file and backend Dockerfile; `ppt/ppt.md` and `demo/demo.md` hold the (owner-supplied) slides and demo-video links. `docs/` contains model evaluation notes. Runtime outputs belong in `artifacts/` (also ignored). All Python code lives under `src/` or `tests/` — do not add code files elsewhere (the root `pyproject.toml` is packaging config, not code).

## Build, Test, and Development

Use Python 3.12 and install dependencies into a virtual environment:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m roboarm.cli --scenario four_object_clutter --seed 4 --variation-cm 2
```

Before opening a PR, run every gate under Testing Guidelines below. Model inference is opt-in through the CLI's `--model` flag; configure credentials in a local `.env` based on `.env.example`, and do not commit secrets.

## Coding Style and Naming

Follow standard Python style: four spaces per indent, descriptive `snake_case` functions and variables, `PascalCase` classes, and uppercase constants. Keep simulation, camera, perception, and evaluation responsibilities in their existing modules. There is no configured formatter or linter, so keep changes consistent with nearby code and use type hints where existing interfaces do.

## Testing Guidelines

Tests use Python's built-in `unittest` framework and are named `test_*.py`; test classes end in `Tests`. Add focused tests for behavior changes, especially simulator bounds, sensor output, verification, seeded repeatability, and mocked model requests. The suite runs headlessly with PyBullet DIRECT and needs no live credentials. It also runs `tests/test_coppelia_sim.py` against a fake remote client (no application, no ZeroMQ client); `tests/test_coppelia_live.py` is opt-in and skips unless `ROBOARM_COPPELIA_TEST=1` is set and a running application passes the capture health check.

`.github/workflows/ci.yml` is canonical for gates, commands, and numbers; if it disagrees with this file, ci.yml wins and this file is updated in the same PR. Reproduce every gate locally (`.venv/bin/python` is this file's prefix for CI's `python`):

```sh
.venv/bin/pip install "coverage>=7,<8"
.venv/bin/pip install -e .
.venv/bin/python -m compileall -q src/backend tests
git diff --check origin/master...HEAD
.venv/bin/python -m coverage run --source=roboarm,benchmarks -m unittest discover -s tests -v
.venv/bin/python -m roboarm.cli --help
.venv/bin/python -m benchmarks.evaluation --help
.venv/bin/python -m benchmarks.live_evaluation --help
.venv/bin/python -m coverage run --append --source=roboarm,benchmarks -m benchmarks.smoke
.venv/bin/python -m coverage report -m
.venv/bin/python -m coverage report --fail-under=85
```

- **Coverage install/floor:** `coverage>=7,<8` is CI-only — deliberately absent from `requirements.txt`, so install it locally only to reproduce this gate. `--fail-under=85` snapshots ci.yml's floor as landed by G11/#44 (up from 80%, with `benchmarks.smoke` now under coverage via `--append`), not an independent policy: ratchet it up as coverage improves, never lower it silently (a drop means lost tests or new untested code), and change it only together with ci.yml. CI's `coverage-report.txt`/`coverage.xml` outputs are upload artifacts, not gates.
- **Whitespace:** CI runs `git diff --check <base>...HEAD` over changed lines (PR base SHA or push-before SHA; skipped if no usable base). Bare `git diff --check` checks only unstaged working-tree changes, so use the branch form above.
- **Not a gate:** `.venv/bin/python -m benchmarks.evaluation --repeats 5` is optional repeated deterministic evaluation for evaluation changes; it is not a CI step.
- **Parity fixtures:** `tests/backend/fixtures/parity/*.json` freeze the PyBullet scripted baseline (seven scenarios × seeds 0, 1, 2 recorded with `--variation-cm 2`, so each seed is a distinct seeded scene and the set keeps its honest failures: `edge_to_edge` seeds 0 and 2 end with a rejected move and no placement) and `tests/backend/test_parity.py` re-records and replays them on every run. The fixture test is a *build-stable* gate, because pybullet is not bit-reproducible across builds and CI's pip-built pybullet differs from the one that recorded the fixtures: it gates the recorded action list (same kinds/states; move targets within 0.5 cm), the accepted flag and held object per action, the final oracle booleans (outcome and placement), and the end-effector trajectory within the characterization tolerances, and it only prints object XY/Z/orientation deltas (one summary line per fixture) -- on the runner a bystander cube touched by the target rests 14.2 cm away in `tall_and_short-2` and is knocked off the table in `dense_cluster-0`, while the arm, target, and verdicts agree. The strict comparison (every object pose gated, nothing exempted but the initial state) is what `python -m roboarm.parity compare`/`replay` apply; use it when both traces come from one build. `compare` and `replay` exit 0 within tolerance, 1 on any gated divergence and 2 on usage or data errors (missing file, unsupported schema version, a `variation_cm` mismatch), so scripts can tell divergence from a bad invocation. `compare`/`replay` report the initial state (before action 0) but never gate it, because the home joint configuration and the settle legitimately differ between backends -- gating them would fail every cross-backend report regardless of the actions (the per-action and settled snapshots stay gated). Regenerate only when the default backend's behaviour intentionally changes, with `python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2 --out-dir tests/backend/fixtures/parity` -- always with `--variation-cm 2`, because the default of 0 would replace the set with the base layout and `compare`/`replay` refuse traces whose `variation_cm` differs -- and quote the diff in the PR (wall time is not stored, so an unchanged regeneration differs only in each file's `recorded_at` line).

## Commits and Pull Requests

Recent commits use short, imperative summaries (for example, “Harden action loop and expand evaluation”). Keep commits focused and describe the user-visible or evaluation change. In pull requests, include the purpose, key behavior changes, and the test command/results. For CLI or report changes, include a representative command or output when useful; link related issues if available.

Every change lands through a pull request; do not push directly to `master`. Each PR gets at least one round of independent review by a reviewer who did not write the change (a different subagent/agent). The author addresses the findings and re-review repeats until the review is clean — only minor nits or documented residuals remain — and only then is the PR merged (squash). Keep local and upstream synced throughout: fetch/pull before starting work and after every merge, and push branches and PR updates promptly.

A subagent that makes changes to this repository almost always launches a PR for its change — a branch that is never pushed as a PR is not a landed change. The only exception is when the owner explicitly directs a branch-only/hold workflow for that specific task. The coding/authoring subagent does not self-merge: the orchestrator routes the PR through independent review subagent(s), sends the review feedback back to the same coding subagent session that authored the change for fixes, and repeats the rounds until the review is clean (only minor nits or documented residuals remain) before merge.

The reviewer posts the full detailed review as a comment on the PR itself and files each BLOCKING/MINOR finding as its own GitHub issue (searching for duplicates first) for human TODO triage per `.opencode/skills/code-review` — the reviewer proposes, a human disposes in `docs/TODO.md` (accepted entries linked from the issue; rejected items marked won't-do with a one-line rationale). The reviewer returns only a concise summary (verdict, finding counts, links to the PR comment and filed issues) to the orchestrator, never the full finding list.

## Configuration and Scope

RoboArm is a software-only PyBullet simulation; changes should not imply real-robot control or sensor-grade camera behavior. Keep `.env`, generated artifacts, and local upstream checkouts out of commits.

## Simulator Backends

`src/backend/roboarm/backends/pybullet/sim.py` (`TableSim`, re-exported via the `src/backend/roboarm/sim.py` compatibility shim) is the default PyBullet backend and the CI reference; `src/backend/roboarm/backends/coppelia/sim.py` (re-exported via `src/backend/roboarm/coppelia_sim.py`) is an additive, optional backend. New simulator work must implement the shared surface (`from_scenario`/`capture`/`execute`/`close`, declaring `backend`/`physics_engine` and, once known, `simulator_version`) and go through the factory in the `src/backend/roboarm/backends/` package (`sim_factory_for`, `resolve_sim_backend`, `simulator_metadata`) rather than constructing a simulator directly; never make Coppelia (or its ZeroMQ client) a required import for the default suite, and never make PyBullet a required import for `src/backend/roboarm/backends/coppelia/`. Preserve the `harness.TableSim` and `evaluation.TableSim` module globals (tests patch them) and keep the PyBullet default late-bound. Record simulator, engine, and version in every report (manifest, summary, evaluation report; PyBullet reports the installed `pybullet` package version while CoppeliaSim reports `None` until connected and its live application version thereafter), and treat CoppeliaSim results as a separate baseline.

## Model Evaluation Eligibility

VLA evaluation matrices must include RGB image input. Exclude text-only OpenCode models from capability rankings, even if they can parse RoboArm's structured sensor summary. Label input modality in every report. Muse Ember 1.1 is image-capable and may consume paid OpenCode Go allowance; check the current catalog and report the model ID and modality before running a campaign.

## Shared Agentic Harness

`src/backend/roboarm/harness.py` owns model and simulator episode I/O. The CLI and benchmark adapters should call `roboarm.harness.run_episode`; keep model defaults in `src/backend/roboarm/settings.py` rather than duplicating model IDs in benchmark code.
