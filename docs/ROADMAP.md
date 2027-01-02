# RoboArm Backend & Simulator Roadmap

This roadmap tracks backend, evaluation, and multi-simulator engineering milestones
for RoboArm (software-only simulation; no real-hardware claims).

## Completed

- **Core PyBullet Tabletop Simulator & Shared Placement Oracle (`roboarm/backends/pybullet/sim.py` [shim `roboarm/sim.py`], `roboarm/verification.py`):**
  7-scenario deterministic catalog, two-view RGB-D perception (fixed + wrist fusion),
  shared strict (3 cm) and catalog (5 cm) placement verification, and backend-neutral
  state/pose/velocity/AABB seams (`get_body_pose`, `get_body_velocity`, `get_body_aabb`,
  `grasp_constraint_active`, `read_state`).
- **Additive CoppeliaSim Backend (`roboarm/backends/coppelia/sim.py` [shim `roboarm/coppelia_sim.py`], PRs #1–#28):**
  - Phase 0 feasibility spike & perspective camera calibration (`0.001 mm` table plane, `0.07 cm` cube-centre).
  - Backend wiring (`roboarm/backends/`, `roboarm/settings.py`) keeping PyBullet as the default CI reference with lazy optional imports.
  - Multi-seed IK, corrected Panda root placement, home-pose settle, PyBullet-aligned EE frame reporting, and lift-first transport (PR #10).
  - Live `simulator_version` capture across `CoppeliaTableSim`, `RecordingSim`, and `benchmarks.evaluation.evaluate_matrix`, plus teardown/release hardening (PR #11).
  - Optional headless auto-launch (`ROBOARM_COPPELIA_AUTO_LAUNCH`, `ROBOARM_COPPELIA_BIN`) with safe owned-process-group cleanup and backend-neutral `verify_placement` (PR #13).
- **Cross-Backend Parity & Three-Way Verification (`roboarm/parity.py`, `docs/SIM_BACKEND_COMPARISON.md`):**
  - 21 PyBullet golden reference traces under `tests/fixtures/parity/`.
  - Post-PR #10–#13 three-way scripted catalog verified live on CoppeliaSim Edu 4.10.0 rev0:
    **19/21** (PyBullet/Bullet), **21/21** (CoppeliaSim/Bullet), **21/21** (CoppeliaSim/MuJoCo) under unchanged thresholds.

## Next (Open)

- **Model-in-the-loop live evaluation on CoppeliaSim:** run `benchmarks.live_evaluation --sim-backend coppeliasim` (requires live model API key) and publish as a separate baseline alongside the PyBullet model baseline.
- **Additional physics engines:** evaluate ODE (`1`) and Newton (`3`) in CoppeliaSim before widening `settings.COPPELIA_ENGINES`.
- **Remaining audit hygiene (`docs/TODO.md`):** address remaining good-to-have items (perception top-height diagnostics, live-evaluation artifact sanitization, enrollment budget caps).
