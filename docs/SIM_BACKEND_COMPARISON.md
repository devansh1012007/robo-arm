# Simulator backend comparison: PyBullet and CoppeliaSim

## Purpose and non-claims

This document records how RoboArm's two simulator backends compare. PyBullet
(`roboarm/sim.py`) is the default; CoppeliaSim is an additive, optional backend
selected with `--sim-backend coppeliasim` (planned in the wiring pull
request). The comparison is an **engineering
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
| Phase-0 feasibility spike (connection, vision, IK, grasp, engines) and camera calibration | **Measured 2027-01-02**; numbers below are copied from the spike scorecard and logs. |
| Golden action-trace parity test | **PENDING**: not built. |
| Seven-scenario three-way scripted catalog | **PENDING**: commands below; the table is an empty skeleton. |
| Model runs on CoppeliaSim | **PENDING**: not run. |

Cells marked PENDING contain no measurement on purpose. Do not fill them from
the spike: the spike ran one hand-written pick-and-place, not the scenario
catalog.

## Methodology

### Golden action-trace replay (planned)

1. **Freeze a trace on PyBullet.** For each of the seven scenarios and a few
   seeds, run the scripted six-action baseline (optionally also a recorded
   model trace from an artifact `events.jsonl`) and record, after every action
   and at fixed sub-steps: end-effector position and quaternion, joint
   positions, every object's position, quaternion and velocity, the contact
   set, the held object id, image hashes, each `ActionResult`, and the
   verification result. Store the traces under `tests/fixtures/parity/`.
2. **Replay the identical `Action` list on CoppeliaSim** with the same
   scenario and seed. Stepping is duration based there (`sim.step()` until
   simulation time advances by the requested seconds), not step counted.
3. **Compare with explicit characterization tolerances** (next section). The
   segmentation masks are compared through object name or colour, never by
   id: PyBullet ids are body indices, CoppeliaSim ids are object handles.
4. **Report divergence.** Divergence is expected between physics engines;
   silent divergence is the failure.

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
| Time step | 1/240 s | `roboarm/sim.py`; the CoppeliaSim backend (planned in the wiring pull request) sets `floatparam_simulation_time_step` to the same value |

**Characterization tolerances** belong to the parity test. They describe how
far two backends may drift before the difference is worth investigating; they
never decide task success. **They are not fixed yet.** The design addendum
gives illustrative magnitudes only: end-effector and object XY within 1-2 cm,
Z within 1 cm, quaternion angle within about 10-15 degrees, table-plane
unprojection error within a few millimetres, and the same grasp and release
stage and verification boolean on the easy scenario. The final values will be
committed with the golden-trace fixtures.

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
| 9 | Grasp | contact to carry, n = 10 | 10/10 (fixed constraint) | Both pads contact the cube (`getContactInfo(handle_all, pad, i)`). Attaching the cube to a force sensor (`createForceSensor(0, [0]*5, [0.0]*5)`, then `setObjectParent(cube, fs, True)`) carries it as a dynamic body through lift and transport. MuJoCo 1/1, Bullet 1/1; the n = 10 run is pending in the backend tests. | PASS |
| 10 | Release settle | residual speed after 0.5 s | 0.0009 m/s, 0.032 rad/s (gates 0.03 and 0.5) | `setObjectParent(cube, -1, True)` then open: 0.000 m/s and 0.000 rad/s under both engines, with no freezing and no velocity zeroing. | PASS |
| 11 | Episode time | six scripted actions, wall seconds | 0.34 s for `two_object_sort` (success, 1.41 cm) and 0.36 s for `four_object_clutter` (success, 1.54 cm) | About 11 ms per step with the robot and a dynamic scene on MuJoCo, so a six-action episode is estimated at 25-30 s of wall time (0.35 s on PyBullet). The scripted episode itself was not run on CoppeliaSim. | PASS (slow) |
| 12 | Headless | capture without a display | DIRECT: yes | Qt `offscreen` plus `-h` renders RGB, depth and coded images (modes 9 and 10 excepted). `-H` is unavailable in this build. Xvfb and `xcb` were not needed. | PASS |
| 13 | Cleanup | handles left after 2 episodes | n/a | Not measured. One `removeObjects` call over the scene's shapes and vision sensors was exercised and returned without error; the two-episode leak check is pending in the backend tests. | pending |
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

## Parity results (PENDING)

Golden action-trace replay has not been built. One row per scenario and seed
once it has; the three backends are the tracks A, B and C above.

| Scenario | Seed | Track | Final XY distance (cm) | Grasped | Released | Verify | Sim seconds | Wall seconds | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PENDING | | | | | | | | | |

## Seven-scenario three-way results (PENDING)

No scripted catalog run exists on CoppeliaSim. The table below is a skeleton;
every cell is filled only by the commands in this section.

Protocol: the same seven scenarios and the same seeds on all three tracks,
with the unchanged catalog oracle (5 cm). Three seeds per scenario is a
screening run (n = 3), not a basis for a close call between backends. Create
the `artifacts/` directory if it does not exist; `--json-output` does not
create parent directories. These commands need the `--sim-backend` flag from
the backend wiring pull request.

```sh
.venv/bin/python -m benchmarks.evaluation --sim-backend pybullet --repeats 3 --json-output artifacts/parity-pybullet-bullet.json
ROBOARM_COPPELIA_ENGINE=bullet .venv/bin/python -m benchmarks.evaluation --sim-backend coppeliasim --repeats 3 --json-output artifacts/parity-coppelia-bullet.json
ROBOARM_COPPELIA_ENGINE=mujoco .venv/bin/python -m benchmarks.evaluation --sim-backend coppeliasim --repeats 3 --json-output artifacts/parity-coppelia-mujoco.json
```

Each command prints successes over episodes per scenario and overall. Derive
the Wilson 95% intervals from those counts; the scripted runner does not
print them. Each JSON report carries the backend and version fields under
`environment` (landed with the wiring pull request): `sim_backend`,
`simulator_version` (the installed pybullet version; `null` for CoppeliaSim
until its backend reports the application version), `physics_engine` (lower
case for CoppeliaSim: `mujoco` or `bullet`) and `remote_api_version`; the
live manifest records the same four keys next to Python, numpy and pybullet
under `versions`. Model runs on CoppeliaSim come after the
scripted catalog and
use `benchmarks.live_evaluation` with the same `--sim-backend` flag; they are
reported separately with the model id and input modality.

| Scenario | PyBullet 3.2.7 / Bullet (track A) | CoppeliaSim / Bullet (track B) | CoppeliaSim / MuJoCo 3.2.6 (track C) |
| --- | --- | --- | --- |
| `two_object_sort` | PENDING | PENDING | PENDING |
| `four_object_clutter` | PENDING | PENDING | PENDING |
| `tall_and_short` | PENDING | PENDING | PENDING |
| `occluded_pair` | PENDING | PENDING | PENDING |
| `edge_to_edge` | PENDING | PENDING | PENDING |
| `dense_cluster` | PENDING | PENDING | PENDING |
| `height_variety` | PENDING | PENDING | PENDING |
| Overall (successes/episodes, Wilson 95%) | PENDING | PENDING | PENDING |

Cells read "successes/episodes (Wilson 95% interval)"; add the failure detail
of every failed episode beneath the table.

## Known differences

Observed in the spike or fixed by the design; the parity test quantifies them.

- **IK solver.** PyBullet uses `calculateInverseKinematics`; CoppeliaSim uses
  the `simIK` plugin (`simIK.addElementFromScene`, `syncFromSim`,
  `setObjectPose`, `handleGroup` without scene sync). Residuals differ: the
  first move from the home pose saturated joint 7 on MuJoCo (10.60 degrees).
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
- **Timing.** PyBullet steps in process; CoppeliaSim pays a remote call per
  step, about 6.5 ms in an empty scene and 11 ms with the robot scene, so a
  six-action episode is estimated at 25-30 s against 0.35 s. CoppeliaSim
  stepping is duration based instead of step counted.
- **Lifecycle.** Objects created during a running CoppeliaSim simulation
  vanish when it stops, so the scene is built while stopped and rebuilt per
  episode. PyBullet creates a fresh physics client per episode.

## How to reproduce

- **PyBullet catalog (track A)**, runnable today from the repository root:

  ```sh
  .venv/bin/python -m benchmarks.evaluation --repeats 3
  ```

  Add `--scenario <name>` to restrict the run and `--json-output <file>` to
  keep per-episode distances.
- **CoppeliaSim health check** (needs a running application; see
  `COPPELIASIM_SETUP.md`): `.venv/bin/python -m benchmarks.coppelia_smoke`.
- **Three-way catalog:** the three commands in the section above.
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
| open | Whether CoppeliaSim ever becomes the default. No switch before the seven-scenario three-way run exists and shows fewer IK and grasp failures at acceptable throughput with unchanged thresholds. | Pending the sections marked PENDING above. |

Rollback is always "omit the flag": without `--sim-backend coppeliasim` (or
`ROBOARM_SIM_BACKEND=coppeliasim`; both planned in the wiring pull request)
every entry point builds the PyBullet backend.
