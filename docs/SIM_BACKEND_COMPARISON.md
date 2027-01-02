# Simulator backend comparison: PyBullet and CoppeliaSim

## Purpose and non-claims

This document records how RoboArm's two simulator backends compare. PyBullet
(`roboarm/sim.py`) is the default; CoppeliaSim is an additive, optional backend
selected with `--sim-backend coppeliasim` (`roboarm/coppelia_sim.py`). The
comparison is an **engineering
parity check**, not a leaderboard:

- Numbers from different simulators or physics engines are different
  baselines. A Coppelia result is never a delta against a PyBullet result.
- Nothing here is a real-robot, sensor-grade camera, or official LIBERO,
  CALVIN, or SIMPLER result. Both backends are software-only simulation.
- No threshold was relaxed to make either backend pass.

Setup instructions live in [`COPPELIASIM_SETUP.md`](COPPELIASIM_SETUP.md); the
design decision is
[`adr/0001-additive-simulator-backend.md`](adr/0001-additive-simulator-backend.md).

## Status

| Part | State |
| --- | --- |
| Phase-0 feasibility spike (connection, vision, IK, grasp, engines) and camera calibration | **Measured 2027-01-02**; numbers below are copied from the spike scorecard and logs, with rows 9, 11 and 13 updated from the backend measurements of the same day. |
| Golden action-trace parity test | **Measured 2027-01-02**: `roboarm.parity` replayed the 21 PyBullet golden traces on tracks B and C (42 replays). 0 of 42 are within the characterization tolerances; the replay succeeds on 7 (B) and 10 (C) of 21 and stops at the same action index as PyBullet on 9 (B) and 12 (C). Raw traces: `parity/2027-01-02/`. |
| Seven-scenario three-way scripted catalog | **Re-measured 2027-01-02 post-PR #10/#11/#12/#13** (commit `360d394`), unchanged 5 cm oracle, seeds 0-2 at variation 2 cm: **19/21** (track A), **21/21** (track B), **21/21** (track C) with live `simulator_version: 4.10.0 rev0` recorded in JSON. Pre-PR #10 baseline was 7/21 (B) and 10/21 (C). Tables below. |
| Model runs on CoppeliaSim | **PENDING**: not run. |

The model-run row is the only cell without a measurement. Do not fill it
from the scripted catalog: the catalog runs the fixed six-action baseline,
not a model.

## Methodology

### Golden action-trace replay (as run on 2027-01-02)

1. **Freeze a trace on PyBullet.** The 21 golden traces under
   `tests/fixtures/parity/` are the scripted six-action baseline recorded
   with `python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2`:
   seven scenarios x seeds 0, 1, 2, each seed a distinct seeded scene. Every
   trace stores each `Action` as issued, the backend-neutral `SimState`
   before and after every action and after the release settle (end-effector,
   joints, every object's pose and velocity), each `ActionResult`, the held
   object, the verification result, and sha256 hashes (never pixels) of every
   camera frame. Wall time is measured but not written, so a regenerated
   fixture differs only in `recorded_at`.
2. **Replay the identical `Action` list on CoppeliaSim** with
   `python -m roboarm.parity replay --reference <fixture> --sim-backend
   coppeliasim --engine <mujoco|bullet> --out <trace>`. Stepping is duration
   based there (`sim.step()` until simulation time advances by the requested
   seconds), not step counted. The replay stops at the first rejected action
   exactly as the evaluator does, so a move one backend rejects ends the
   comparison there.
3. **Compare with the characterization tolerances** in
   `roboarm.parity.DEFAULT_TOLERANCES` (next section). The comparison is
   strict: every object pose at every snapshot, the end-effector pose, the
   accepted flag and held object of every action, and the five outcome
   booleans. Objects are matched by `object_id`, never by body id: PyBullet
   ids are body indices, CoppeliaSim ids are object handles. `replay` and
   `compare` exit 1 on any violation.
4. **Report divergence.** Divergence is expected between physics engines;
   silent divergence is the failure. Every violation is printed with its
   numbers and kept in the raw traces.
5. **Run the same policy too.** A replay removes perception from the
   candidate, so it cannot say whether CoppeliaSim's own camera and
   perception steer the arm to the same place. `python -m roboarm.parity
   catalog --seeds 0,1,2 --variation-cm 2 --sim-backend coppeliasim --engine
   <engine>` records the same 21 episodes with the backend's own perception
   (a `record` trace); its first action target is compared with PyBullet's
   within 0.5 cm.

### Three-way design

The first Coppelia track uses MuJoCo, which changes both the simulator and the
physics engine relative to PyBullet's Bullet. Recording a Coppelia-Bullet
control run on the same scenarios and seeds separates the simulator effect
from the engine effect:

| Track | Simulator | Physics engine |
| --- | --- | --- |
| A (default) | PyBullet 3.2.7 | Bullet |
| B | CoppeliaSim 4.10.0 rev0 | Bullet |
| C | CoppeliaSim 4.10.0 rev0 | MuJoCo 3.2.6 |

A against B isolates the simulator (renderer, API, rig, stepping); B against
C isolates the engine.

### What is compared

Per scenario, seed and backend: final object-to-goal XY distance, grasp and
release stage, the verification boolean, camera calibration (table-plane and
object-centre unprojection error), and timing (simulation seconds and wall
seconds). For the catalog: successes over denominators per scenario, with
Wilson 95% intervals, and the failure detail of every failed episode.

### Threshold policy

- **Comparability track (run first):** keep the task oracle and motion gates
  exactly as on PyBullet so the rule is unchanged, and report that the
  simulator and engine changed. This answers "what would the same agent score
  under the same judge on another simulator?".
- **Fairness track (optional, later):** recalibrate thresholds only with a
  documented justification, version them, and never mix the two tracks in one
  table.
- Never relax a threshold mid-campaign. If CoppeliaSim fails a gate, record
  the failing stage and distance.

## Tolerances

Two kinds of tolerance exist and must not be confused.

**Task thresholds** belong to the oracle and the motion gates. They are
identical on every backend in the comparability track and live in code:

| Threshold | Value | Source |
| --- | --- | --- |
| Move acceptance | position error <= 2 cm and orientation error <= 10 degrees | `TableSim.move_tolerance_m`, `move_orientation_tolerance_deg` (`roboarm/sim.py`) |
| Move effort | up to 4 IK rounds, each with up to 3 settle blocks of 180 steps; a round stalls below 0.1 cm improvement | `roboarm/sim.py` |
| Fingertip clearance | at least 0.2 cm above the table | `TableSim.min_tip_clearance_cm` |
| Stationarity | at most 0.03 m/s linear and 0.5 rad/s angular after a 120-step settle | `roboarm/verification.py` |
| Placement XY distance | 3 cm (`strict`, harness) or 5 cm (`catalog`, scripted baseline) | `STRICT_PLACEMENT_TOLERANCE_CM`, `CATALOG_PLACEMENT_TOLERANCE_CM` |
| Placement height | object bottom within 1.5 cm of the table surface | `height_tolerance_cm` in `roboarm/verification.py` |
| Time step | 1/240 s | `roboarm/sim.py`; `roboarm/coppelia_sim.py` sets `floatparam_simulation_time_step` to the same value |

**Characterization tolerances** belong to the parity test. They describe how
far two backends may drift before the difference is worth investigating; they
never decide task success. They are fixed in `roboarm.parity.DEFAULT_TOLERANCES`
and were not changed for the run below:

| Quantity | Tolerance |
| --- | --- |
| Object position, XY | 1.5 cm |
| Object position, Z | 1.0 cm |
| Object orientation | 12 degrees |
| End-effector position | 2.0 cm |
| End-effector orientation | 12 degrees |
| Accepted flag, held object, outcome booleans | exact |

A trace is "within tolerance" only when there is no violation at any
snapshot: the initial state, after every action either trace issued, and the
settled state after release.

## Environment and versions

All measurements below come from one Debian 13 sandbox (x86_64, Python 3.12,
numpy 2.6.0; CPU model not recorded).

| Dimension | PyBullet backend (default) | CoppeliaSim backend |
| --- | --- | --- |
| Simulator | pybullet 3.2.7 | CoppeliaSim Edu 4.10.0 rev0, `Ubuntu22_04` build |
| Physics engine | Bullet 2.x | MuJoCo 3.2.6 (default) or Bullet; both verified. ODE and Newton not verified. |
| Process model | in-process, DIRECT | external application over the ZeroMQ remote API, port 23000 |
| Client | none | `coppeliasim-zmqremoteapi-client` 2.0.4 (`pyzmq` + `cbor`) |
| Robot model | `franka_panda/panda.urdf` from `pybullet_data`: arm joints 0-6, finger joints 9-10, EE link 11 | native `FrankaEmikaPanda.ttm` (7 revolute joints) plus a gripper built in code |
| Renderer | TinyRenderer through `getCameraImage` | application renderer for RGB and depth; legacy colour-coded render mode 2 for handle masks. OpenGL3 modes 9 and 10 did not render in offscreen mode. |
| Segmentation | object-and-link mask, scheme `pybullet_body_link` | coded handles `r + g*256 + b*65536`, scheme `coded_handle`, background 16777215 |
| Depth | z-buffer inverted to camera-Z metres; background equals the far plane | `getVisionSensorDepth(h, 1)` in metres, planar camera-Z; background equals the far plane (2.0) |
| Display | none | Qt `offscreen` platform plus `-h` |

Every result row and manifest must carry the simulator, its version, the
physics engine and, for CoppeliaSim, the client version.

Where the version is recorded in the 2027-01-02 outputs:

- A constructed `CoppeliaTableSim` reports `simulator_version` as
  `4.10.0 rev0` (`sim.getInt32Param(intparam_program_version)` 41000,
  revision 0); read back on both engines in the throughput run below and
  asserted by `tests/test_coppelia_live.py`.
- After PR #11 (`a62f249`), `CoppeliaTableSim` preserves `simulator_version`
  across `reset()` and `close()`, `RecordingSim` snapshots it on construction,
  and `benchmarks.evaluation.evaluate_matrix()` captures the first non-empty
  live `simulator_version` and `physics_engine` into `environment`. The
  refreshed `docs/parity/2027-01-02/catalog-coppelia-*.json` reports therefore
  record `"simulator_version": "4.10.0 rev0"`, `"physics_engine": "bullet"` or
  `"mujoco"`, and `"remote_api_version": "2.0.4"`.
- The pre-PR #10 parity trace files (`replay-*.json`, `record-*/`) committed
  before PR #11 still show `"simulator_version": null` and are retained as the
  historical pre-IK-hardening record.

## Phase-0 scorecard (measured 2027-01-02)

The spike was a throwaway feasibility check, run once per engine with the
application started as `QT_QPA_PLATFORM=offscreen ./coppeliaSim.sh -h`. The
PyBullet column was measured in the same sandbox with the default backend.
The task was one pick-and-place: grasp a 5 cm cube at workspace (35, 16) cm,
carry it, and release it at (54, 8) cm.

| # | Capability | Metric | PyBullet reference | CoppeliaSim result | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | Connection | connect ms, version, stepping | n/a (in-process) | `RemoteAPIClient()` then `require('sim')` in 107 ms; version int `41000` = 4.10.0 rev0; start, step and stop worked; time step set to 1/240 s (application default 0.05 s) | PASS |
| 2 | Remote-API latency | ms per `sim.step()`, ms per trivial call | n/a | about 6.5 ms per step in an empty scene (240 steps = 1.0 s of simulation); 0.23 ms round trip for a trivial call | PASS (slow) |
| 3 | RGB capture | shape, dtype, ms per read | 320 x 240 uint8; 82.1 ms per `capture()` (primary and wrist views) | 320 x 240 x 3 uint8 through `getVisionSensorImg` and `unpackUInt8Table`; 3-32 ms per read | PASS |
| 4 | Depth | metres against a known plane, ms per read, background | camera-Z metres float32, background = far | `getVisionSensorDepth(h, 1)` and `unpackFloatTable` give float metres, planar camera-Z; cube top 0.7750 m (= 1.45 - 0.675), table 0.8250 m, both within 0.1 mm; background = far (2.0); 6-12 ms per read | PASS |
| 5 | Segmentation | mask to object accuracy, render mode | body id, exact (int32) | render mode 2 (legacy colour-coded): `handleVisionSensor` packet 1 = `[43, 44, 45]`; pixel decode `r + g*256 + b*65536` gives exactly {43, 44, 45, 16777215}; background 16777215 equals `BACKGROUND_SEGMENTATION_ID`. Modes 9 (`oglimg`) and 10 (`codedimg`) returned an empty packet offscreen. | PASS (mode 2) |
| 6 | Camera calibration | table-plane and object-centre unprojection error | about 0 (synthetic); perception tests localize within 1.5 cm | Depth matches the table plane within 0.1 mm. Image axes measured: row 0 is the bottom row, image right is sensor -X, image up is sensor +Y (sensor Euler `[pi, 0, 0]`). The first spike's sensor was orthographic (options 0); the later run (scorecard row 6b) used a perspective sensor (options 2) at the PyBullet-equivalent pose (Euler `[0, pi, 0]`, run in the first spike as the equivalent `[pi, 0, pi]` and in the calibration run as quaternion `(0, 1, 0, 0)`, plus a row flip): table-plane unprojection error 0.001 mm over 22 688 pixels, cube-centre error 0.07 cm. | PASS (row 6b) |
| 7 | Robot rig | joints, hand and EE frame | URDF indices 0-6 arm, 9-10 fingers, EE link 11 | The native `FrankaEmikaPanda.ttm` has 7 revolute joints only, with no fingers and no hand; the flange is the force sensor `/Franka/connection`. Its child script `/Franka/Script` overrides external joint targets and must be removed after loading. The shipped `Franka gripper.ttm` is script-driven and not PyBullet-equivalent. Decision: native arm plus a gripper built in code (two prismatic finger joints, 0 to 0.04 m, pads, EE dummy 0.105 m from the hand) attached at the flange force sensor. | PASS (adjusted) |
| 8 | IK move | EE error, ms per solve | 0.0 cm in 12 ms (one settle block) | `simIK` solve about 2 ms; settled EE error 0.03-0.30 cm and at most 0.66 degrees on 4 of the 5 moves under MuJoCo (Bullet: 0.13-0.47 cm, at most 7.86 degrees). The first move from the home pose reached 1.21 cm and 10.60 degrees on MuJoCo (0.47 cm, 7.86 degrees on Bullet) because joint 7 saturated; a second IK round is needed. Position control with default gains tracks the target once the model script is removed. | PASS |
| 9 | Grasp | contact to carry, n = 10 | 10/10 (fixed constraint) | Both pads contact the cube (`getContactInfo(handle_all, pad, i)`). Attaching the cube to a force sensor (`createForceSensor(0, [0]*5, [0.0]*5)`, then `setObjectParent(cube, fs, True)`) carries it as a dynamic body through lift and transport. Spike: MuJoCo 1/1, Bullet 1/1. Backend measurement 2027-01-02 (`sim.execute` hover, descend, close on ten fresh `two_object_sort` seed-0 scenes, PyBullet's recorded action targets): 10/10 held the target under MuJoCo and 10/10 under Bullet. Finger positions when closed: (-0.0022, 0.0350) m under MuJoCo (sum 3.28 cm, narrower than the 5 cm cube, as in the spike) and 0.0114-0.0242 / 0.0258-0.0386 m under Bullet (sum 5.0 cm). | PASS |
| 10 | Release settle | residual speed after 0.5 s | 0.0009 m/s, 0.032 rad/s (gates 0.03 and 0.5) | `setObjectParent(cube, -1, True)` then open: 0.000 m/s and 0.000 rad/s under both engines, with no freezing and no velocity zeroing. | PASS |
| 11 | Episode time | six scripted actions, wall seconds | 0.41 s per episode (21-episode catalog in 8.6 s including start-up; the spike measured 0.34-0.36 s) | About 11-13 ms per step with the robot and a dynamic scene, so the spike estimated 25-30 s per episode. Measured 2027-01-02: a six-action episode takes 14.0 s of wall time on MuJoCo (13.0-15.1 s over 10 replays) and 13.7 s on Bullet (12.5-14.3 s over 7 replays); the 21-episode scripted catalog ran in 297 s (MuJoCo) and 279 s (Bullet) including start-up, 14.1 and 13.3 s per episode. An episode that ends in a rejected move spends 3.0 s of simulation and 6-9 s of wall time on that move. | PASS (slow) |
| 12 | Headless | capture without a display | DIRECT: yes | Qt `offscreen` plus `-h` renders RGB, depth and coded images (modes 9 and 10 excepted). `-H` is unavailable in this build. Xvfb and `xcb` were not needed. | PASS |
| 13 | Cleanup | handles left after 2 episodes | n/a | Measured 2027-01-02: `ROBOARM_COPPELIA_TEST=1 .venv/bin/python -m unittest tests.test_coppelia_live -v` ran 6 tests in 106.9 s, OK, including `test_two_sequential_episodes_leave_no_handles` (the scene object count is the same before and after two scripted episodes and after a build/close cycle while still holding an object; PR #7 records the count as 15 before and 15 after each episode). | PASS |
| 14 | Engines | selectable, grasp under both | Bullet 2.x | `setInt32Param(intparam_dynamic_engine, 4 or 0)` while stopped, with readback; grasp and release verified under MuJoCo 3.2.6 and Bullet. | PASS |

Rows 1, 2 and 14 (Bullet readback) and the quirks marked in the setup
troubleshooting table are copied from the Phase-0 scorecard; their raw logs
are not part of the bundle.

**Decision: GO** for the additive backend. Coded handles are exact, depth
calibrates to the table plane within 0.1 mm (0.001 mm with the perspective
sensor of row 6b), the grasp carries and releases
within the velocity gate under both engines, and headless capture works.
Two scope reductions were recorded: the OpenGL3 coded mode is unavailable
headless (legacy mode 2 is used instead), and the gripper pads must sit so the
fingertips are 1.1 cm below the EE plane as on PyBullet; the spike pads
reached 1 cm below the table at grasp depth and must be raised in the backend.

### IK move detail

Settled end-effector error after each move, from the spike logs. The move
target is the workspace coordinate in cm; every move settled for 0.75 s.

| Move (target, cm) | MuJoCo 3.2.6: IK ms / position error / orientation error | Bullet: IK ms / position error / orientation error |
| --- | --- | --- |
| hover (35, 16, 15) | 2.2 / 1.21 cm / 10.60 degrees | 1.9 / 0.47 cm / 7.86 degrees |
| descend (35, 16, 5.6) | 1.8 / 0.04 cm / 0.00 degrees | 1.7 / 0.26 cm / 0.24 degrees |
| lift (35, 16, 15) | 2.4 / 0.03 cm / 0.10 degrees | 1.6 / 0.26 cm / 0.24 degrees |
| to goal (54, 8, 15) | 2.1 / 0.05 cm / 0.05 degrees | 5.3 / 0.40 cm / 0.31 degrees |
| place (54, 8, 5.0) | 2.1 / 0.30 cm / 0.66 degrees | 1.7 / 0.13 cm / 0.16 degrees |

The home settle (120 steps) took 1348 ms on MuJoCo and 1393 ms on Bullet.
Note that the first hover move exceeded the current 10-degree orientation
gate on MuJoCo (10.60 degrees) while staying inside the 2 cm position bound;
the spike did not apply the gate. The backend's repeated IK rounds exist for
this case and the parity test must measure it.

### Grasp and release detail

| Quantity | PyBullet reference | MuJoCo 3.2.6 | Bullet |
| --- | --- | --- | --- |
| Finger positions when closed (m) | not recorded | 0.0112, 0.0213 (sum 3.25 cm, narrower than the 5 cm cube: the pads penetrated or displaced it; not investigated) | 0.0189, 0.0297 |
| Cube height after lift (m) | not recorded | 0.7436 | not recorded |
| Released cube XY (cm); goal (54, 8) | scripted episodes ended 1.41 cm and 1.54 cm from the goal | (53.88, 7.78) | (53.26, 7.35) |
| Released cube height above the table | not recorded | 2.48 cm | 2.50 cm |
| Residual speed 0.5 s after release | 0.0009 m/s, 0.032 rad/s | 0.000 m/s, 0.000 rad/s | 0.000 m/s, 0.000 rad/s |

### Camera calibration detail (scorecard row 6b)

Measured 2027-01-02 with a perspective sensor (options 2) against the PyBullet
camera matrices; the calls are in "Camera calibration" in
[`COPPELIASIM_SETUP.md`](COPPELIASIM_SETUP.md).

| Quantity | PyBullet reference | CoppeliaSim (perspective, options 2) |
| --- | --- | --- |
| Lens | vertical field of view 60 (workspace) and 75 (wrist) on 320 x 240 | the perspective angle is the field of view of the larger axis: 75.178 and 91.309 degrees reproduce the PyBullet lenses |
| Workspace pose | eye (0.45, 0, 1.45), target (0.45, 0, 0.625), up (0, 1, 0) | position (0.45, 0, 1.45), quaternion (0, 1, 0, 0), the same rotation as Euler [0, pi, 0]; rows flipped `[::-1]` |
| Wrist pose | eye (0.05, 0, -0.105) in the hand frame, up = hand +X | parented to the hand, local position (0.05, 0, -0.105), quaternion (0, 0, -0.7071, 0.7071), the same rotation as Euler [0, 0, -pi/2]; the optical axis equals the hand +Z axis to 1e-15 |
| Matrices | `computeViewMatrix`, `computeProjectionMatrixFOV` | numpy `lookAt` and `perspective` equal the PyBullet matrices to 2.3e-7 |
| Table-plane unprojection error | about 0 (synthetic) | 0.001 mm at most over 22 688 pixels (tolerance 3 mm) |
| Cube-centre error | perception tests localize within 1.5 cm | 0.07 cm for both cubes (tolerance 1 cm) |
| Segmentation strategy | one TinyRenderer call for RGB, depth and segmentation | two co-located sensors (normal and coded mode 2): 7.2 ms per full RGB + depth + segmentation capture; coded ids equal the object handles, background 16777215 |

## Parity results (measured 2027-01-02)

Each of the 21 PyBullet golden traces was replayed on both CoppeliaSim tracks
(42 replays) and compared with the strict comparison and the tolerances above.
Raw traces: `parity/2027-01-02/replay-<scenario>-<seed>-<engine>.json` (the
replayed episode) next to the fixtures under `tests/fixtures/parity/`.

**Verdict: 0 of 42 replays are within tolerance** (`compare` exits 1 for
every pair; MuJoCo 0/21, Bullet 0/21). The replayed episode itself succeeds
under the unchanged oracle on 10 of 21 seeds on MuJoCo and 7 of 21 on Bullet,
and stops at the same action index as PyBullet on 12 (MuJoCo) and 9 (Bullet).

Cells read "track B / track C" (B = CoppeliaSim/Bullet, C =
CoppeliaSim/MuJoCo) unless a column names A. "Placed" is the placement
oracle's `success`, the verify boolean of the harness. The end-effector
columns exclude the home pose, which differs in every row (see below). Wall
seconds per action are the candidate's mean over its actions, read from the
`replay` output; the trace files do not store wall time.

| Scenario | Seed | Final XY to goal A / B / C (cm) | Grasped A/B/C | Released A/B/C | Placed (verify) A/B/C | Actions run A / B / C | Replay stopped at the same action index B / C | Largest object delta vs A, XY / Z / angle: B | C | EE position / angle delta: B | C | Within tolerance B / C | Mean sim s per action A / B / C | Wall s per action B / C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `two_object_sort` | 0 | 1.42 / 1.30 / 1.71 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 1.58 / 0.17 / 2.7 | 4.08 / 0.39 / 6.3 | 1.40 / 179.7 | 1.33 / 179.0 | no (10 violations) / no (14 violations) | 0.667 / 0.792 / 0.917 | 2.22 / 2.51 |
| `two_object_sort` | 1 | 1.06 / 0.89 / 1.67 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 2.95 / 0.18 / 3.6 | 3.82 / 0.37 / 2.2 | 1.51 / 179.6 | 1.43 / 179.2 | no (13 violations) / no (14 violations) | 0.667 / 0.792 / 0.917 | 2.32 / 2.52 |
| `two_object_sort` | 2 | 1.42 / 1.26 / 1.32 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 0.39 / 0.14 / 4.3 | 2.63 / 0.14 / 4.4 | 0.43 / 180.0 | 0.35 / 179.2 | no (9 violations) / no (14 violations) | 0.667 / 0.792 / 0.792 | 2.24 / 2.33 |
| `four_object_clutter` | 0 | 1.03 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 2 / 2 | no (A 6, B 2) / no (A 6, C 2) | 0.96 / 0.00 / 1.4 | 0.87 / 0.03 / 3.1 | 3.15 / 179.3 | 3.10 / 179.3 | no (14 violations) / no (14 violations) | 0.667 / 2.250 / 2.250 | 6.62 / 6.60 |
| `four_object_clutter` | 1 | 1.45 / 0.76 / 1.71 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 4.42 / 0.25 / 49.9 | 4.42 / 0.69 / 49.9 | 1.02 / 179.8 | 1.37 / 179.6 | no (22 violations) / no (17 violations) | 0.667 / 0.792 / 0.792 | 2.37 / 2.33 |
| `four_object_clutter` | 2 | 1.39 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 2 / 2 | no (A 6, B 2) / no (A 6, C 2) | 0.19 / 0.00 / 0.1 | 0.08 / 0.02 / 0.5 | 2.46 / 179.4 | 2.41 / 179.4 | no (14 violations) / no (14 violations) | 0.667 / 2.250 / 2.250 | 6.30 / 6.06 |
| `tall_and_short` | 0 | 1.04 / 1.40 / 0.96 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 82.16 / 62.50 / 72.0 | 82.16 / 62.48 / 72.0 | 0.35 / 178.8 | 0.46 / 178.9 | no (26 violations) / no (24 violations) | 0.667 / 0.792 / 0.792 | 2.38 / 2.25 |
| `tall_and_short` | 1 | 1.02 / 1.46 / 1.44 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 51.35 / 61.50 / 98.7 | 51.35 / 61.48 / 98.7 | 0.68 / 175.5 | 0.18 / 177.8 | no (21 violations) / no (21 violations) | 0.667 / 0.792 / 0.792 | 2.08 / 2.34 |
| `tall_and_short` | 2 | 0.84 / 0.87 / 1.00 | yes/yes/yes | yes/yes/yes | yes/yes/yes | 6 / 6 / 6 | yes / yes | 69.82 / 62.50 / 180.0 | 69.82 / 62.48 / 180.0 | 0.59 / 175.5 | 0.42 / 177.3 | no (21 violations) / no (21 violations) | 0.667 / 0.792 / 0.792 | 2.32 / 2.19 |
| `occluded_pair` | 0 | 0.84 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 1 / 1 | no (A 6, B 1) / no (A 6, C 1) | 0.00 / 0.00 / 0.0 | 0.00 / 0.02 / 0.0 | 9.46 / 177.6 | 9.45 / 177.6 | no (14 violations) / no (14 violations) | 0.667 / 3.000 / 3.000 | 8.58 / 8.09 |
| `occluded_pair` | 1 | 0.49 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 1 / 1 | no (A 6, B 1) / no (A 6, C 1) | 0.00 / 0.00 / 0.0 | 0.00 / 0.02 / 0.0 | 9.45 / 177.6 | 9.44 / 177.6 | no (14 violations) / no (14 violations) | 0.667 / 3.000 / 3.000 | 8.81 / 7.96 |
| `occluded_pair` | 2 | 0.84 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 1 / 1 | no (A 6, B 1) / no (A 6, C 1) | 0.00 / 0.00 / 0.0 | 0.00 / 0.02 / 0.0 | 8.03 / 178.0 | 8.02 / 177.9 | no (14 violations) / no (14 violations) | 0.667 / 3.000 / 3.000 | 8.77 / 8.06 |
| `edge_to_edge` | 0 | None / None / None | no/no/no | no/no/no | no/no/no | 2 / 2 / 2 | yes / yes | 1.33 / 0.00 / 0.7 | 2.49 / 0.02 / 15.3 | 5.16 / 179.4 | 5.12 / 179.5 | no (5 violations) / no (7 violations) | 3.375 / 2.250 / 2.250 | 6.73 / 6.61 |
| `edge_to_edge` | 1 | 1.34 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 2 / 2 | no (A 6, B 2) / no (A 6, C 2) | 0.68 / 0.00 / 3.1 | 0.57 / 0.02 / 2.7 | 3.84 / 179.5 | 3.79 / 179.5 | no (14 violations) / no (14 violations) | 1.292 / 2.250 / 2.250 | 6.81 / 6.65 |
| `edge_to_edge` | 2 | None / None / None | no/no/no | no/no/no | no/no/no | 2 / 2 / 2 | yes / yes | 0.01 / 0.00 / 0.2 | 0.01 / 0.02 / 0.2 | 7.51 / 179.5 | 7.58 / 179.5 | no (5 violations) / no (5 violations) | 3.375 / 0.750 / 0.750 | 2.27 / 2.21 |
| `dense_cluster` | 0 | 0.88 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 1 / 1 | no (A 6, B 1) / no (A 6, C 1) | 0.00 / 0.00 / 0.0 | 0.00 / 0.02 / 0.0 | 5.00 / 178.7 | 4.99 / 178.7 | no (14 violations) / no (14 violations) | 0.667 / 3.000 / 3.000 | 8.74 / 7.51 |
| `dense_cluster` | 1 | 0.87 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 1 / 1 | no (A 6, B 1) / no (A 6, C 1) | 0.00 / 0.00 / 0.0 | 0.00 / 0.02 / 0.0 | 2.86 / 179.3 | 2.86 / 179.2 | no (14 violations) / no (14 violations) | 0.667 / 3.000 / 3.000 | 8.76 / 8.01 |
| `dense_cluster` | 2 | 0.84 / None / None | yes/no/no | yes/no/no | yes/no/no | 6 / 1 / 1 | no (A 6, B 1) / no (A 6, C 1) | 0.00 / 0.00 / 0.0 | 0.00 / 0.02 / 0.0 | 3.28 / 179.2 | 3.26 / 179.1 | no (14 violations) / no (14 violations) | 0.667 / 3.000 / 3.000 | 8.06 / 8.79 |
| `height_variety` | 0 | 0.94 / None / 0.44 | yes/no/yes | yes/no/yes | yes/no/yes | 6 / 1 / 6 | no (A 6, B 1) / yes | 0.00 / 0.00 / 0.0 | 3.02 / 0.26 / 90.0 | 16.40 / 177.7 | 0.16 / 178.2 | no (14 violations) / no (17 violations) | 0.667 / 3.000 / 0.792 | 8.76 / 2.42 |
| `height_variety` | 1 | 0.88 / None / 1.06 | yes/no/yes | yes/no/yes | yes/no/yes | 6 / 1 / 6 | no (A 6, B 1) / yes | 0.00 / 0.00 / 0.0 | 31.59 / 64.98 / 163.8 | 14.96 / 176.8 | 0.56 / 179.4 | no (14 violations) / no (25 violations) | 0.667 / 3.000 / 0.792 | 7.99 / 2.23 |
| `height_variety` | 2 | 0.29 / None / 0.78 | yes/no/yes | yes/no/yes | yes/no/yes | 6 / 1 / 6 | no (A 6, B 1) / yes | 0.00 / 0.00 / 0.0 | 48.61 / 62.48 / 180.0 | 15.14 / 176.9 | 0.39 / 179.3 | no (14 violations) / no (21 violations) | 0.667 / 3.000 / 0.792 | 8.31 / 2.17 |

### Where the tracks agree

- **The completed episodes succeed under the unchanged oracle.** The 10
  (MuJoCo) and 7 (Bullet) replays that run all six actions all grasp, release
  and place: the target ends 0.44-1.71 cm (MuJoCo) and 0.76-1.46 cm (Bullet)
  from the goal, against 0.29-1.45 cm for PyBullet on the corresponding
  seeds. The two engines complete the same seeds except in `height_variety`
  (see below).
- **The arm reaches the same places.** At every accepted move target the
  end-effector position agrees with PyBullet's within 0.16-1.51 cm in the
  completed episodes, and after the release settle within 0.003-0.055 cm on
  MuJoCo and 0.34-0.43 cm on Bullet. PyBullet steps 4.0 s of simulation per
  six-action episode; CoppeliaSim steps 4.75 s, because its first hover move
  needs a second IK round, and 5.5 s in `two_object_sort` seeds 0 and 1 on
  MuJoCo, where the move to the goal needs one too.
- **Objects nobody touches stay put.** In every completed replay the objects
  neither arm touches agree within 0.01 cm and 0.1 degrees, and before the
  first rejected move in `occluded_pair` and `dense_cluster` every object
  agrees within 0.02 cm in Z and 0.00 cm in XY.

### Where the tracks diverge

- **Stage: rejected moves end 9 (MuJoCo) and 12 (Bullet) replays early.** A
  move PyBullet accepts is rejected on CoppeliaSim, so the replay stops
  before the grasp. Both engines reject the same moves with the same detail
  strings in `four_object_clutter` (seeds 0, 2), `occluded_pair` (0, 1, 2),
  `dense_cluster` (0, 1, 2) and `edge_to_edge` (1), all
  `move failed: end-effector position error X cm exceeds 2.0 cm` with X
  between 2.4 and 9.5. The engine changes the outcome only in
  `height_variety`, where Bullet rejects the first hover move of all three
  seeds (15.0-16.5 cm) and MuJoCo completes them. Exact strings:

| Scenario | Seed | Replay detail on stopping, track B (Bullet) | track C (MuJoCo) |
| --- | --- | --- | --- |
| `four_object_clutter` | 0 | move failed: end-effector position error 3.2 cm exceeds 2.0 cm | move failed: end-effector position error 3.1 cm exceeds 2.0 cm |
| `four_object_clutter` | 2 | move failed: end-effector position error 2.5 cm exceeds 2.0 cm | move failed: end-effector position error 2.4 cm exceeds 2.0 cm |
| `occluded_pair` | 0 | move failed: end-effector position error 9.5 cm exceeds 2.0 cm | move failed: end-effector position error 9.5 cm exceeds 2.0 cm |
| `occluded_pair` | 1 | move failed: end-effector position error 9.5 cm exceeds 2.0 cm | move failed: end-effector position error 9.5 cm exceeds 2.0 cm |
| `occluded_pair` | 2 | move failed: end-effector position error 8.1 cm exceeds 2.0 cm | move failed: end-effector position error 8.0 cm exceeds 2.0 cm |
| `edge_to_edge` | 0 | move failed: end-effector position error 3.9 cm exceeds 2.0 cm | move failed: end-effector position error 3.9 cm exceeds 2.0 cm |
| `edge_to_edge` | 1 | move failed: end-effector position error 3.3 cm exceeds 2.0 cm | move failed: end-effector position error 3.3 cm exceeds 2.0 cm |
| `edge_to_edge` | 2 | move rejected before execution: predicted fingertip height -0.11 cm above the table (minimum 0.20 cm); increase z_cm | move rejected before execution: predicted fingertip height -0.11 cm above the table (minimum 0.20 cm); increase z_cm |
| `dense_cluster` | 0 | move failed: end-effector position error 5.0 cm exceeds 2.0 cm | move failed: end-effector position error 5.0 cm exceeds 2.0 cm |
| `dense_cluster` | 1 | move failed: end-effector position error 2.9 cm exceeds 2.0 cm | move failed: end-effector position error 2.9 cm exceeds 2.0 cm |
| `dense_cluster` | 2 | move failed: end-effector position error 3.3 cm exceeds 2.0 cm | move failed: end-effector position error 3.3 cm exceeds 2.0 cm |
| `height_variety` | 0 | move failed: end-effector position error 16.5 cm exceeds 2.0 cm | grasped, released, and placed within tolerance |
| `height_variety` | 1 | move failed: end-effector position error 15.0 cm exceeds 2.0 cm | grasped, released, and placed within tolerance |
| `height_variety` | 2 | move failed: end-effector position error 15.2 cm exceeds 2.0 cm | grasped, released, and placed within tolerance |

  In `edge_to_edge` seeds 0 and 2 both simulators stop at the same action (the
  descend move). PyBullet's own two catalog failures there are the same kind
  of IK rejection (`2.2 cm` and `2.0 cm exceeds 2.0 cm`), so the difference is
  the residual, not the gate. Seed 2 is the one replay where CoppeliaSim
  refuses the move before execution (fingertip guard, predicted -0.11 cm)
  where PyBullet refuses it afterwards.
- **The held object sits elsewhere in the gripper.** While held and after
  release the target is 0.10-4.08 cm from PyBullet's position on MuJoCo and
  0.03-2.95 cm on Bullet, most in `two_object_sort` (2.4-4.1 cm on MuJoCo
  against 0.25-2.95 cm on Bullet); in seed 0 it is placed 2.8 cm from
  PyBullet's placement and still 1.71 cm from the goal. The grasp itself
  never fails: every replay and every same-policy record that reached the
  grasp action held the target (10/10 on MuJoCo, 7/7 on Bullet).
- **Bystanders move differently.** In `tall_and_short` (seeds 0-2) and
  `height_variety` (seeds 1, 2) the PyBullet reference ends with the tall
  yellow cube knocked off the table (60-61 cm below the table surface) while
  the CoppeliaSim replay leaves it on the table (1.5-5.0 cm above it):
  51-82 cm XY, 61-65 cm Z and 72-180 degree deltas on both tracks, with the
  target placed within 1.46 cm of the goal either way. In `height_variety`
  seed 0 the same cube stays on the table on both simulators (3.0 cm apart)
  but is turned 90 degrees on MuJoCo. In `four_object_clutter` seed 1 a red
  cube beside the goal is pushed 4.4 cm and rotated 49.9 degrees differently
  from PyBullet on both engines.
- **The end-effector frame is not the same frame.** At the home pose the
  end-effector position differs by 9.06 cm (MuJoCo) and 7.89 cm (Bullet) in
  every row. After the first move the orientation differs by 175.5-180.0
  degrees in every row, a rotation about a horizontal world axis halfway
  between X and Y, while the position agrees as stated above. PyBullet
  reports link 11 of its URDF (`panda_grasptarget`); CoppeliaSim reports a
  dummy the backend places 0.105 m from the hand with the hand's own
  orientation. These two violations are in every replay and are the reason
  the tolerance column reads "no" even where the episodes agree.

### Same-policy check (CoppeliaSim's own perception)

`python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2
--sim-backend coppeliasim --engine <engine>` recorded the 21 episodes with
CoppeliaSim's camera and perception choosing the actions
(`parity/2027-01-02/record-<engine>/`). Compared with the fixtures:

- The first action target is within 0.5 cm of PyBullet's in 19 of 21
  episodes on each engine; `two_object_sort` seeds 0 and 2 sit just outside
  (0.51-0.53 cm). No action list is identical to PyBullet's, because the
  lower decimals of every move target follow the perceived object position.
- Outcomes match the replays: 10/21 successes on MuJoCo and 7/21 on Bullet,
  the same seeds, with the same outcome booleans and action count as the
  replay for 20 of 21 seeds on each engine. The exception is `edge_to_edge`
  seed 2, where the record's own hover move is rejected for orientation
  (`end-effector orientation error 10.1 deg exceeds 10.0 deg (position error
  1.2 cm)`) before any descend is attempted; both fail.
- The rejected-move detail strings differ from the replay's by the residual
  only (`dense_cluster` seed 0: 5.1 cm in the record against 5.0 cm in the
  replay), so the stage divergences above are properties of the arm and its
  IK on CoppeliaSim, not of its perception.

## Post-PR #10–#13 three-way results (measured 2027-01-02, commit `360d394`)

After landing multi-seed IK, corrected Panda root placement, home-pose settle,
PyBullet-aligned EE frame reporting, lift-first transport (PR #10), live
`simulator_version` capture and teardown hardening (PR #11), backend review
follow-ups (PR #12), and backend-neutral placement verification + optional
headless auto-launch (PR #13), the seven-scenario three-way scripted catalog
was re-run on the exact same protocol (`--repeats 3 --variation-cm 2`,
unchanged 5 cm catalog oracle and unchanged motion gates, Python `3.11.2`,
numpy `2.4.6`, headless CoppeliaSim Edu 4.10.0 rev0 under
`LIBGL_ALWAYS_SOFTWARE=1 xvfb-run`).

| Scenario | PyBullet 3.2.7 / Bullet (track A) | CoppeliaSim 4.10.0 rev0 / Bullet (track B) | CoppeliaSim 4.10.0 rev0 / MuJoCo (track C) |
| --- | --- | --- | --- |
| `two_object_sort` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `four_object_clutter` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `tall_and_short` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `occluded_pair` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `edge_to_edge` | 1/3 (0.061-0.792) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `dense_cluster` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `height_variety` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| Overall (successes/episodes, Wilson 95%) | 19/21 (0.711-0.973) | 21/21 (0.845-1.000) | 21/21 (0.845-1.000) |

- **Placement accuracy (mean / max XY distance to goal):** track A `0.99 cm`
  mean (`1.45 cm` max over 19 successes); track B `0.41 cm` mean (`1.64 cm`
  max over 21 successes); track C `0.82 cm` mean (`1.55 cm` max over 21
  successes).
- **Wall time (21 episodes):** track A `7.8 s` (`0.37 s`/ep); track B `472.8 s`
  (`22.5 s`/ep); track C `541.7 s` (`25.8 s`/ep, software-rendered Xvfb).
- **Failures:** track A has 2 IK position rejections on `edge_to_edge` seeds 0
  and 2 (`2.2 cm` and `2.0 cm` > `2.0 cm`); tracks B and C have **0 failures**.
- **Live integration tests (`tests.test_coppelia_live`):** `6/6 OK` in
  `155.6 s` on commit `360d394`.
- **Refreshed JSON reports:** `docs/parity/2027-01-02/catalog-pybullet-bullet.json`,
  `catalog-coppelia-bullet.json`, and `catalog-coppelia-mujoco.json` (the latter
  two record `"simulator_version": "4.10.0 rev0"`).

The historical pre-PR #10 screening table (7/21 Bullet, 10/21 MuJoCo) is
preserved below for traceability.

## Seven-scenario three-way results (pre-PR #10 baseline, measured 2027-01-02)

Protocol: the same seven scenarios and seeds 0, 1, 2 on all three tracks,
recorded at `--variation-cm 2` so the scenes are the fixture scenes, with the
unchanged catalog oracle (5 cm) and the unchanged motion gates. Three seeds
per scenario is a screening run (n = 3), not a basis for a close call between
backends. The commands, run from the repository root with the application
answering for tracks B and C:

```sh
.venv/bin/python -m benchmarks.evaluation --sim-backend pybullet --repeats 3 --variation-cm 2 --json-output docs/parity/2027-01-02/catalog-pybullet-bullet.json
ROBOARM_COPPELIA_ENGINE=bullet .venv/bin/python -m benchmarks.evaluation --sim-backend coppeliasim --repeats 3 --variation-cm 2 --json-output docs/parity/2027-01-02/catalog-coppelia-bullet.json
ROBOARM_COPPELIA_ENGINE=mujoco .venv/bin/python -m benchmarks.evaluation --sim-backend coppeliasim --repeats 3 --variation-cm 2 --json-output docs/parity/2027-01-02/catalog-coppelia-mujoco.json
```

Each command prints successes over episodes per scenario and overall; note
that the committed `docs/parity/2027-01-02/catalog-*.json` files now hold
the refreshed post-PR #10–#13 (`21/21`) re-run above rather than this
historical pre-PR #10 baseline. Wall time
for the 21 episodes including start-up: 8.6 s on track A, 279 s on track B
and 297 s on track C.

Wilson 95% intervals are derived from the printed counts with
`centre = (p + z^2/2n) / (1 + z^2/n)` and
`half = z * sqrt(p(1-p)/n + z^2/4n^2) / (1 + z^2/n)`, `p = k/n`,
`z = 1.959964`; for example 19/21 gives `p = 0.905`, centre 0.842 and
half-width 0.131, so 0.711-0.973, and 0/3 or 3/3 give 0.000-0.561 and
0.439-1.000. Model runs on CoppeliaSim come after the scripted catalog and
use `benchmarks.live_evaluation` with the same `--sim-backend` flag; they are
reported separately with the model id and input modality, and none has been
run.

| Scenario | PyBullet 3.2.7 / Bullet (track A) | CoppeliaSim / Bullet (track B) | CoppeliaSim / MuJoCo 3.2.6 (track C) |
| --- | --- | --- | --- |
| `two_object_sort` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `four_object_clutter` | 3/3 (0.439-1.000) | 1/3 (0.061-0.792) | 1/3 (0.061-0.792) |
| `tall_and_short` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `occluded_pair` | 3/3 (0.439-1.000) | 0/3 (0.000-0.561) | 0/3 (0.000-0.561) |
| `edge_to_edge` | 1/3 (0.061-0.792) | 0/3 (0.000-0.561) | 0/3 (0.000-0.561) |
| `dense_cluster` | 3/3 (0.439-1.000) | 0/3 (0.000-0.561) | 0/3 (0.000-0.561) |
| `height_variety` | 3/3 (0.439-1.000) | 0/3 (0.000-0.561) | 3/3 (0.439-1.000) |
| Overall (successes/episodes, Wilson 95%) | 19/21 (0.711-0.973) | 7/21 (0.172-0.546) | 10/21 (0.283-0.676) |

Cells read "successes/episodes (Wilson 95% interval)". Successful
placements ended 0.29-1.45 cm from the goal on track A (19 episodes,
median 0.94 cm), 0.19-0.77 cm on track B (7 episodes, median 0.62 cm) and
0.42-3.66 cm on track C (10 episodes, median 0.74 cm).

Failure detail of every failed episode, as printed:

- **Track A (PyBullet), 2 failures.** `edge_to_edge` seed 0: `move failed:
  end-effector position error 2.2 cm exceeds 2.0 cm`; seed 2: `move failed:
  end-effector position error 2.0 cm exceeds 2.0 cm`.
- **Track B (CoppeliaSim/Bullet), 14 failures.** `four_object_clutter` seed
  0: `move failed: end-effector position error 3.2 cm exceeds 2.0 cm`; seed
  2: `... 2.2 cm exceeds 2.0 cm`. `occluded_pair` seeds 0 and 1: `... 9.3 cm
  exceeds 2.0 cm`; seed 2: `... 7.9 cm exceeds 2.0 cm`. `edge_to_edge` seed
  0: `move rejected before execution: predicted fingertip height 0.12 cm
  above the table (minimum 0.20 cm); increase z_cm`; seed 1: `move failed:
  end-effector position error 3.6 cm exceeds 2.0 cm`; seed 2: `move failed:
  end-effector orientation error 10.1 deg exceeds 10.0 deg (position error
  1.3 cm)`. `dense_cluster` seeds 0, 1, 2: `... 4.9 cm`, `... 2.8 cm`,
  `... 3.2 cm exceeds 2.0 cm`. `height_variety` seeds 0, 1, 2: `... 16.2 cm`,
  `... 14.8 cm`, `... 15.2 cm exceeds 2.0 cm`.
- **Track C (CoppeliaSim/MuJoCo), 11 failures.** `four_object_clutter` seed
  0: `move failed: end-effector position error 3.1 cm exceeds 2.0 cm`; seed
  2: `... 2.2 cm exceeds 2.0 cm`. `occluded_pair` seeds 0 and 1: `... 9.3 cm
  exceeds 2.0 cm`; seed 2: `... 7.9 cm exceeds 2.0 cm`. `edge_to_edge` seed
  0: `move rejected before execution: predicted fingertip height 0.11 cm
  above the table (minimum 0.20 cm); increase z_cm`; seed 1: `move failed:
  end-effector position error 3.5 cm exceeds 2.0 cm`; seed 2: `move failed:
  end-effector orientation error 10.1 deg exceeds 10.0 deg (position error
  1.2 cm)`. `dense_cluster` seeds 0, 1, 2: `... 5.1 cm`, `... 2.8 cm`,
  `... 3.2 cm exceeds 2.0 cm`.

Every failure on every track is a rejected move before the grasp: 12 IK
position rejections, 1 orientation rejection and 1 fingertip-guard rejection
on track B; 9, 1 and 1 on track C; 2 IK position rejections on track A. No
episode that reached the grasp action failed to grasp, release or place on
any track (19/19, 7/7 and 10/10).

## Known differences

Observed in the spike or fixed by the design; the parity run quantifies them.

- **IK solver.** PyBullet uses `calculateInverseKinematics`; CoppeliaSim uses
  the `simIK` plugin (`simIK.addElementFromScene`, `syncFromSim`,
  `setObjectPose`, `handleGroup` without scene sync). Residuals differ: the
  first move from the home pose saturated joint 7 on MuJoCo (10.60 degrees).
  Measured in the catalog: moves that PyBullet accepts are rejected on
  CoppeliaSim in 9 (MuJoCo) and 12 (Bullet) of 21 episodes, with position
  residuals of 2.2-16.5 cm against the unchanged 2 cm gate; the worst are the
  `occluded_pair` hover (7.9-9.5 cm) and the `height_variety` hover on Bullet
  (14.8-16.5 cm). Accepted moves land within 0.16-1.51 cm of PyBullet's
  end-effector position and need a second IK round for the first hover.
- **End-effector frame.** PyBullet reports link 11 of its URDF
  (`panda_grasptarget`); the CoppeliaSim backend reports a dummy 0.105 m from
  the hand with the hand's orientation. The home-pose position differs by
  9.06 cm (MuJoCo) and 7.89 cm (Bullet), and the orientation by about 180
  degrees at every move target. This is why every replay fails the
  characterization tolerance whatever the episode does.
- **Rig.** PyBullet loads the Panda URDF with its two finger joints. The
  CoppeliaSim arm is the native 7-joint model with a parallel-jaw gripper
  built in code; the model's child script `/Franka/Script` must be removed.
- **Grasp model.** PyBullet detects finger contact, then fixes the object to
  the end-effector with a `JOINT_FIXED` constraint. CoppeliaSim attaches the
  object to a force sensor on the hand with `setObjectParent(cube, fs, True)`;
  the object stays a dynamic body. Both release without zeroing velocities.
- **Render modes.** PyBullet renders RGB, depth and segmentation in one
  TinyRenderer call. CoppeliaSim needs a separate legacy colour-coded pass
  (render mode 2) for handle masks; the OpenGL3 coded modes 9 and 10 do not
  render in offscreen mode, and POV-Ray was not tried. The calibration run
  used two co-located sensors per view (normal and coded mode 2).
- **Depth and rows.** Both return camera-Z metres with the far plane as
  background, but CoppeliaSim buffers arrive bottom-up (row 0 is the bottom
  row) and need the same row flip on RGB, depth and segmentation. Vision
  sensor `floatParams` are ordered `[near, far, perspective_angle, ...]`.
  The sensor must be created with options 2 (perspective; options 0 is
  orthographic), and its perspective angle is the field of view of the larger
  resolution axis: 75.178 degrees reproduces the 60 degree vertical PyBullet
  lens on 320 x 240 (91.309 degrees for the 75 degree wrist lens).
- **Held object.** Both backends keep the object's pose relative to the hand
  as it was when the fingers closed, but the fingers close on it
  differently: after the grasp the target is 0.10-4.08 cm from PyBullet's
  position on MuJoCo (finger positions -0.0022 and 0.0350 m, sum 3.28 cm
  against the 5 cm cube: the pads penetrate or displace it, not investigated)
  and 0.03-2.95 cm on Bullet (finger positions 0.0114-0.0242 and
  0.0258-0.0386 m, sum 5.0 cm, the cube's width).
- **Timing.** PyBullet steps in process; CoppeliaSim pays a remote call per
  step, about 6.5 ms in an empty scene and 11.1-11.8 ms with the robot scene
  on MuJoCo (84.7-89.9 steps/s) and 11.7-12.6 ms on Bullet (79.2-85.8
  steps/s), measured as 480 steps in 5.3-6.1 s; PyBullet steps the same
  480 steps in 0.024-0.027 s in process (17 700-20 000 steps/s). A
  six-action episode takes 14.0 s of wall time on MuJoCo and 13.7 s on Bullet
  against 0.41 s on PyBullet (whose episode time goes to rendering and IK,
  not stepping); a rejected move adds 6-9 s. CoppeliaSim stepping is duration
  based instead of step counted.
- **Lifecycle.** Objects created during a running CoppeliaSim simulation
  vanish when it stops, so the scene is built while stopped and rebuilt per
  episode. PyBullet creates a fresh physics client per episode.

## How to reproduce

All commands run from the repository root. Tracks B and C need the headless
application with its ZeroMQ remote API answering (see
`COPPELIASIM_SETUP.md`); only one client may use it at a time, so run the
CoppeliaSim commands one after another. Check the application first and
restart it when the port is open but the API is silent; it went silent three
times during the 2027-01-02 run (after about 5-15 minutes of continuous
stepping), and the interrupted command was simply run again:

```sh
scripts/coppelia_launch.sh status   # exit 0: answering; 3: silent; 1: down
scripts/coppelia_launch.sh restart  # sandbox helper, not committed; see COPPELIASIM_SETUP.md for the foreground form
.venv/bin/python -m benchmarks.coppelia_smoke
```

- **Three-way catalog** (tracks A, B, C): the three `benchmarks.evaluation`
  commands in the section above, each about 10 s, 280 s and 300 s.
- **Golden action-trace replay** (tracks B and C), one process per trace and
  engine, 5-50 s each; exit 0 within tolerance, 1 on divergence:

  ```sh
  for f in tests/fixtures/parity/*.json; do b=$(basename "$f" .json)
    for e in mujoco bullet; do
      .venv/bin/python -m roboarm.parity replay --reference "$f" --sim-backend coppeliasim --engine "$e" \
        --out "docs/parity/2027-01-02/replay-$b-$e.json"; echo "$b $e exit=$?"
    done
  done
  .venv/bin/python -m roboarm.parity compare --reference tests/fixtures/parity/two_object_sort-0.json \
    --candidate docs/parity/2027-01-02/replay-two_object_sort-0-mujoco.json
  ```

- **Same-policy records** (tracks B and C), about 280 s each, then the
  comparison with the fixture of the same episode:

  ```sh
  ROBOARM_COPPELIA_ENGINE=mujoco .venv/bin/python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2 \
    --out-dir docs/parity/2027-01-02/record-mujoco --sim-backend coppeliasim --engine mujoco
  ROBOARM_COPPELIA_ENGINE=bullet .venv/bin/python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2 \
    --out-dir docs/parity/2027-01-02/record-bullet --sim-backend coppeliasim --engine bullet
  .venv/bin/python -m roboarm.parity compare --reference docs/parity/2027-01-02/record-mujoco/two_object_sort-0.json \
    --candidate tests/fixtures/parity/two_object_sort-0.json
  ```

- **Throughput and grasp count** (scorecard rows 9 and 11): build a simulator
  through `roboarm.backends.sim_factory_for("coppeliasim")`, time
  `sim._advance(2.0)` against the `step_count` of `sim.read_state()`, and run
  `sim.execute` with PyBullet's hover, descend and close actions on ten
  fresh scenes, reading `sim.held` and `simulator_version`. The PyBullet
  figure is `TableSim._step(480)` timed the same way.
- **Live module** (scorecard row 13 and the version read-back), about 107 s:
  `ROBOARM_COPPELIA_TEST=1 .venv/bin/python -m unittest tests.test_coppelia_live -v`.
- **PyBullet catalog alone** (track A without a JSON file):
  `.venv/bin/python -m benchmarks.evaluation --repeats 3`. Add
  `--scenario <name>` to restrict the run and `--variation-cm 2` to get the
  fixture scenes.
- **Phase-0 numbers:** the spike scripts were throwaway and are not
  committed, so the values in this document are the record. Their logs and
  scorecard are dated 2027-01-02.

## Decision log

| Date | Decision | Basis |
| --- | --- | --- |
| 2027-01-01 | PyBullet stays the default backend; CoppeliaSim is added side by side. MuJoCo is the first CoppeliaSim engine, with a Bullet control run. | Design spec, decisions locked 2027-01-01; see ADR 0001. |
| 2027-01-01 | Edu licence accepted for local research only; no binaries or Edu-authored scenes committed; no public CI job for CoppeliaSim. | Design spec, licensing decision. |
| 2027-01-02 | Phase-0 spike: GO. Legacy coded mode 2 replaces the unavailable OpenGL3 coded mode; the gripper is built in code; pad geometry is raised in the backend. | Scorecard above. |
| 2027-01-02 | Camera: perspective sensor (options 2) with the larger-axis angle, two co-located sensors per view, wrist sensor parented to the hand. | Scorecard row 6b; 0.001 mm table-plane and 0.07 cm cube-centre errors. |
| 2027-01-02 | Three-way run recorded; the default is not reconsidered. Under the unchanged oracle the scripted catalog scores 19/21 on PyBullet against 10/21 on CoppeliaSim/MuJoCo and 7/21 on CoppeliaSim/Bullet. Every CoppeliaSim failure is a rejected move before the grasp (9 and 12 IK position rejections per 21 episodes against 2 on PyBullet); no episode that reached the grasp failed on any track, and the grasp held in 10/10 trials on each engine. Throughput is 80-90 steps/s against 17 700-20 000 steps/s for PyBullet in process, 14 s against 0.41 s per six-action episode. The evidence does not support reconsidering the default: the simulator change costs 9-12 IK failures per 21 episodes and a 35x slower episode, and removes no failure. The open question below stays open and now also requires an IK fix on the CoppeliaSim side. | Sections "Parity results" and "Seven-scenario three-way results"; raw files under `parity/2027-01-02/`. |
| 2027-01-02 | Post-PR #10–#13 three-way re-run recorded (commit `360d394`): **21/21** on CoppeliaSim/Bullet and **21/21** on CoppeliaSim/MuJoCo against **19/21** on PyBullet/Bullet under unchanged thresholds, with live `simulator_version: 4.10.0 rev0` in JSON reports. PyBullet **stays the default** because CoppeliaSim requires an external Edu-licensed binary and runs ~60–70x slower in software-rendered headless mode (`473–542 s` vs `7.8 s` for 21 episodes). | Section "Post-PR #10–#13 three-way results"; `docs/parity/2027-01-02/catalog-*.json`. |
| open | Whether CoppeliaSim ever becomes the default. PyBullet remains the CI and default backend until throughput and licensing constraints permit otherwise; CoppeliaSim is supported as a verified additive backend for cross-engine validation. | Post-PR #10–#13 run eliminates all IK/grasp failures (21/21 on both engines), but 60–70x wall-time cost and Edu licensing keep PyBullet as default. |

Rollback is always "omit the flag": without `--sim-backend coppeliasim` (or
`ROBOARM_SIM_BACKEND=coppeliasim`) every entry point builds the PyBullet
backend.
