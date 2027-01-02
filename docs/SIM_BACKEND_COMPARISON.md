# Simulator backend comparison: PyBullet and CoppeliaSim

## Purpose and non-claims

This document records how RoboArm's two simulator backends compare. PyBullet
(`src/backend/roboarm/backends/pybullet/sim.py`, shim `src/backend/roboarm/sim.py`) is the default;
CoppeliaSim is an additive, optional backend selected with `--sim-backend
coppeliasim` (`src/backend/roboarm/backends/coppelia/sim.py`, shim `src/backend/roboarm/coppelia_sim.py`). The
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

Every number below was measured on 2027-01-02 in one sandbox. The Phase-0
scorecard is the morning's feasibility spike; the parity and catalog rows were
re-measured in the afternoon on the final backend, master `360d394` (PRs #9
parity harness reports the initial state without gating it, #10 IK hardening,
#11 `simulator_version` preserved and teardown hardened, #12 review follow-ups,
#13 backend-neutral verification seam and optional headless auto-launch),
after a first run on master `3c1ebf3` had shown 0/42 replays within tolerance
and a 7/21 (Bullet) and 10/21 (MuJoCo) catalog.

| Part | State |
| --- | --- |
| Phase-0 feasibility spike (connection, vision, IK, grasp, engines) and camera calibration | **Measured 2027-01-02**; numbers below are copied from the spike scorecard and logs, with rows 9, 11 and 13 updated from the backend measurements of the same day. |
| Golden action-trace parity test | **Measured 2027-01-02 on `360d394`**: `roboarm.parity` replayed the 21 PyBullet golden traces on tracks B and C (42 replays). 6 of 42 are within the characterization tolerances (`two_object_sort` seeds 0-2 on both engines); every other replay diverges only in object poses (the held target in 5 MuJoCo replays, a touched bystander cube in 16 replays per engine) or in the stage of `edge_to_edge` seeds 0 and 2, where CoppeliaSim accepts a descent PyBullet rejects and then runs out of recorded actions. No replay rejects an action PyBullet accepts, and the replayed episode places the target in 19 of 21 seeds on each engine. Raw traces: `parity/2027-01-02/`. |
| Same-policy records (CoppeliaSim's own camera and perception) | **Measured 2027-01-02 on `360d394`**: 21/21 placed on each engine with the unchanged oracle; the first move target is within 0.5 cm of PyBullet's in 19 of 21 episodes per engine. |
| Seven-scenario three-way scripted catalog | **Measured 2027-01-02 on `360d394`**, unchanged 5 cm oracle, seeds 0-2 at variation 2 cm: 19/21 (track A), 21/21 (track B), 21/21 (track C). The CoppeliaSim results are a divergence to record, not a win (section below). |
| Model runs on CoppeliaSim | **PENDING**: not run. |

The model-run row is the only cell without a measurement. Do not fill it
from the scripted catalog: the catalog runs the fixed six-action baseline,
not a model.

## Methodology

### Golden action-trace replay (as run on 2027-01-02)

1. **Freeze a trace on PyBullet.** The 21 golden traces under
   `tests/backend/fixtures/parity/` are the scripted six-action baseline recorded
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
   exactly as the evaluator does, and also when the recorded actions run out:
   a reference that stopped at a rejected move has no further actions to
   replay, so a candidate that accepts that move ends with
   `action budget exhausted`. A replay captures no frames, so frame hashes
   are not comparable.
3. **Compare with the characterization tolerances** in
   `roboarm.parity.DEFAULT_TOLERANCES` (next section). The comparison is
   strict: every object pose at every snapshot, the end-effector pose, the
   accepted flag and held object of every action, and the five outcome
   booleans. Objects are matched by `object_id`, never by body id: PyBullet
   ids are body indices, CoppeliaSim ids are object handles. The initial
   state is printed but never gated. `replay` and `compare` exit 1 on any
   violation and 2 on a usage or data error.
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
| Move acceptance | position error <= 2 cm and orientation error <= 10 degrees | `TableSim.move_tolerance_m`, `move_orientation_tolerance_deg` (`src/backend/roboarm/backends/pybullet/sim.py`, shim `src/backend/roboarm/sim.py`); the same values in `src/backend/roboarm/backends/coppelia/sim.py` |
| Move effort | up to 4 IK rounds, each with up to 3 settle blocks of 180 steps; a round stalls below 0.1 cm improvement. Per commanded move on every backend; CoppeliaSim executes a lateral move that raises a held object as two such moves (see "Known differences"), so that action's worst case is 24 blocks / 18 s against 12 blocks / 9 s | `src/backend/roboarm/backends/pybullet/sim.py`, `src/backend/roboarm/backends/coppelia/sim.py` |
| Fingertip clearance | at least 0.2 cm above the table | `TableSim.min_tip_clearance_cm` |
| Stationarity | at most 0.03 m/s linear and 0.5 rad/s angular after a 120-step settle | `src/backend/roboarm/verification.py` |
| Placement XY distance | 3 cm (`strict`, harness) or 5 cm (`catalog`, scripted baseline) | `STRICT_PLACEMENT_TOLERANCE_CM`, `CATALOG_PLACEMENT_TOLERANCE_CM` |
| Placement height | object bottom within 1.5 cm of the table surface | `height_tolerance_cm` in `src/backend/roboarm/verification.py` |
| Time step | 1/240 s | `src/backend/roboarm/backends/pybullet/sim.py`; `src/backend/roboarm/backends/coppelia/sim.py` sets `floatparam_simulation_time_step` to the same value |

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

A trace is "within tolerance" only when there is no violation at any gated
snapshot: after every action either trace issued and the settled state after
release. The initial state (before action 0) is compared and printed with the
same tolerances but never counts as a violation, because the home joint
configuration and the settle legitimately differ between backends.

## Environment and versions

All measurements below come from one Debian 13 sandbox (x86_64, Python 3.12,
numpy 2.6.0; CPU model not recorded).

| Dimension | PyBullet backend (default) | CoppeliaSim backend |
| --- | --- | --- |
| Simulator | pybullet 3.2.7 | CoppeliaSim Edu 4.10.0 rev0, `Ubuntu22_04` build |
| Physics engine | Bullet 2.x | MuJoCo 3.2.6 (default) or Bullet; both verified. ODE and Newton not verified. |
| Process model | in-process, DIRECT | external application over the ZeroMQ remote API, port 23000 |
| Client | none | `coppeliasim-zmqremoteapi-client` 2.0.4 (`pyzmq` + `cbor`) |
| Robot model | `franka_panda/panda.urdf` from `pybullet_data`: arm joints 0-6, finger joints 9-10, EE link 11 | native `FrankaEmikaPanda.ttm` (7 revolute joints) plus a gripper built in code; the model root is placed at URDF base + (-0.0413, 0, 0.070) (`ROBOT_ROOT_M`) so joint 2 sits where `panda.urdf` puts it (PR #10) |
| Renderer | TinyRenderer through `getCameraImage` | application renderer for RGB and depth; legacy colour-coded render mode 2 for handle masks. OpenGL3 modes 9 and 10 did not render in offscreen mode. |
| Segmentation | object-and-link mask, scheme `pybullet_body_link` | coded handles `r + g*256 + b*65536`, scheme `coded_handle`, background 16777215 |
| Depth | z-buffer inverted to camera-Z metres; background equals the far plane | `getVisionSensorDepth(h, 1)` in metres, planar camera-Z; background equals the far plane (2.0) |
| Display | none | Qt `offscreen` platform plus `-h` |

Every result row and manifest must carry the simulator, its version, the
physics engine and, for CoppeliaSim, the client version. Since PR #11 every
committed output of the 2027-01-02 run does: the parity traces (`record`,
`replay`) read `simulator_version` from the live simulator before it is
torn down and the three catalog reports read it from the constructed backend,
so the CoppeliaSim files under `parity/2027-01-02/` say `4.10.0 rev0` and the
PyBullet report says `3.2.7`. The static metadata `simulator_metadata("coppeliasim")`
still reports `None`, because it contacts no application.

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
| 9 | Grasp | contact to carry, n = 10 | 10/10 (fixed constraint) | Both pads contact the cube (`getContactInfo(handle_all, pad, i)`). Attaching the cube to a force sensor (`createForceSensor(0, [0]*5, [0.0]*5)`, then `setObjectParent(cube, fs, True)`) carries it as a dynamic body through lift and transport. Spike: MuJoCo 1/1, Bullet 1/1. Backend measurement 2027-01-02 on master `3c1ebf3`, before the IK hardening (`sim.execute` hover, descend, close on ten fresh `two_object_sort` seed-0 scenes, PyBullet's recorded action targets; the grasp model is unchanged since): 10/10 held the target under MuJoCo and 10/10 under Bullet. Finger positions when closed: (-0.0022, 0.0350) m under MuJoCo (sum 3.28 cm, narrower than the 5 cm cube, as in the spike) and 0.0114-0.0242 / 0.0258-0.0386 m under Bullet (sum 5.0 cm). The live module runs one grasp cycle (`test_contact_enumeration_and_one_grasp_cycle`); the 21-episode catalog per engine is the larger sample (21/21 held on each engine in the final run). | PASS |
| 10 | Release settle | residual speed after 0.5 s | 0.0009 m/s, 0.032 rad/s (gates 0.03 and 0.5) | `setObjectParent(cube, -1, True)` then open: 0.000 m/s and 0.000 rad/s under both engines, with no freezing and no velocity zeroing. | PASS |
| 11 | Episode time | six scripted actions, wall seconds | 0.38-0.41 s per episode (21-episode catalog in 8.0-8.6 s including start-up over three runs on this sandbox; the spike measured 0.34-0.36 s) | About 11-13 ms per step with the robot and a dynamic scene, so the spike estimated 25-30 s per episode. Measured 2027-01-02 on `360d394`: a six-action replay takes 16.6 s of wall time on MuJoCo (14.2-20.9 s over 19 replays) and 16.7 s on Bullet (15.0-17.9 s over 19); the 21-episode scripted catalog ran in 428 s (MuJoCo) and 419 s (Bullet) including start-up and perception, 20.4 and 20.0 s per episode, against 8.0 s for the 21 PyBullet episodes of the same run (0.38 s each; 8.4 s and 8.6 s in two earlier runs). The two-action `edge_to_edge` replays take about 9 s. | PASS (slow) |
| 12 | Headless | capture without a display | DIRECT: yes | Qt `offscreen` plus `-h` renders RGB, depth and coded images (modes 9 and 10 excepted). `-H` is unavailable in this build. Xvfb and `xcb` were not needed. | PASS |
| 13 | Cleanup | handles left after 2 episodes | n/a | Measured 2027-01-02 on `360d394`: `ROBOARM_COPPELIA_TEST=1 .venv/bin/python -m unittest tests.test_coppelia_live -v` ran 6 tests in 122.2 s, OK, including `test_two_sequential_episodes_leave_no_handles` (the scene object count is the same before and after two scripted episodes and after a build/close cycle while still holding an object; PR #7 records the count as 15 before and 15 after each episode). | PASS (live module) |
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
The spike solved every move from a single seed and applied no gate, which is
why its first hover exceeded the current 10-degree orientation gate on
MuJoCo (10.60 degrees). The backend now solves every IK round from several
seeds ranked by convergence and joint-limit margin (PR #10, see "Known
differences"), and the parity harness measures the result: on the final
backend the end-effector at accepted moves is within 1.51 cm (Bullet) and
1.42 cm (MuJoCo) of PyBullet's, and within 0.60 and 2.71 degrees -- the
maximum is the `edge_to_edge` seed-1 descend, where PyBullet itself stopped
1.4 cm short of its target -- and within 0.46 / 0.56 cm and 0.37 / 2.41
degrees after the final action. Every value is inside the 2 cm / 12 degree
characterization tolerances.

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

## Parity results (measured 2027-01-02 on `360d394`)

Each of the 21 PyBullet golden traces was replayed on both CoppeliaSim tracks
(42 replays) and compared with the strict comparison and the tolerances above.
Raw traces: `parity/2027-01-02/replay-<scenario>-<seed>-<engine>.json` (the
replayed episode) next to the fixtures under `tests/fixtures/parity/`.

**Verdict: 6 of 42 replays are within tolerance** (`compare` exits 0 for
`two_object_sort` seeds 0, 1 and 2 on MuJoCo and on Bullet, 1 for the other
36). The replayed episode grasps, releases and places the target in 19 of 21
seeds on each engine, which is every seed PyBullet itself places; the other
two are the `edge_to_edge` seeds whose two-action reference ends at a move
PyBullet rejects. No replay rejects an action PyBullet accepts. The first
run, on master `3c1ebf3` before the IK hardening, had 0 of 42 within tolerance
and 9 (MuJoCo) and 12 (Bullet) replays stopped by a rejected move.

Cells read "track B / track C" (B = CoppeliaSim/Bullet, C =
CoppeliaSim/MuJoCo) unless a column names A. The end-effector column gives,
per engine, the largest position difference over the accepted moves after the
first one and the difference after the final action; the home pose is excluded
(see below). Wall
seconds per action are the candidate's mean over its actions, read from the
`replay` output; the trace files do not store wall time. "Held target at
settle" and "bystander" are the candidate's largest distance from PyBullet's
pose for that object after the release settle.

| Scenario | Seed | Final XY to goal A / B / C (cm) | Outcome A / B / C | Actions A / B / C | Same accepted flags B / C | Held target at settle, XY delta B / C (cm) | Largest bystander delta at settle, XY / Z / angle: B | C | EE position delta after the first move, largest over accepted moves / after the final action B / C (cm) | Within tolerance B / C | Sim s per episode A / B / C | Wall s per action B / C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `two_object_sort` | 0 | 1.42 / 0.32 / 1.45 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 1.10 / 0.24 | 0.01 / +0.00 / 0.1 | 0.01 / -0.02 / 0.1 | 0.41 / 0.38 ; 0.51 / 0.38 | yes / yes | 4.00 / 5.50 / 5.50 | 2.83 / 2.62 |
| `two_object_sort` | 1 | 1.06 / 0.70 / 0.38 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.58 / 1.15 | 0.01 / +0.00 / 0.1 | 0.01 / -0.02 / 0.1 | 0.41 / 0.30 ; 0.43 / 0.42 | yes / yes | 4.00 / 5.50 / 5.50 | 2.91 / 2.43 |
| `two_object_sort` | 2 | 1.42 / 1.20 / 0.65 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.40 / 1.10 | 0.01 / +0.00 / 0.1 | 0.01 / -0.02 / 0.1 | 0.40 / 0.35 ; 0.46 / 0.43 | yes / yes | 4.00 / 5.50 / 5.50 | 2.88 / 2.68 |
| `four_object_clutter` | 0 | 1.03 / 0.35 / 0.50 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.86 / 1.20 | 9.31 / -0.50 / 154.2 | 10.39 / -0.02 / 147.9 | 0.43 / 0.43 ; 0.34 / 0.20 | no (8 violations) / no (8 violations) | 4.00 / 5.50 / 7.00 | 2.67 / 3.46 |
| `four_object_clutter` | 1 | 1.45 / 0.12 / 0.40 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 1.34 / 1.28 | 4.42 / +0.00 / 49.9 | 4.42 / -0.02 / 49.9 | 0.45 / 0.45 ; 0.51 / 0.25 | no (9 violations) / no (8 violations) | 4.00 / 5.50 / 6.25 | 2.83 / 3.12 |
| `four_object_clutter` | 2 | 1.39 / 0.23 / 1.53 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 1.16 / 0.15 | 20.44 / -62.50 / 169.0 | 48.07 / -63.02 / 174.6 | 0.43 / 0.43 ; 0.53 / 0.25 | no (11 violations) / no (12 violations) | 4.00 / 5.50 / 6.25 | 2.51 / 3.10 |
| `tall_and_short` | 0 | 1.04 / 0.89 / 1.12 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.26 / 1.71 | 41.05 / +0.00 / 180.0 | 55.53 / +0.98 / 90.3 | 0.41 / 0.28 ; 0.16 / 0.05 | no (8 violations) / no (10 violations) | 4.00 / 5.50 / 5.50 | 2.83 / 2.64 |
| `tall_and_short` | 1 | 1.02 / 0.64 / 0.71 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.49 / 0.70 | 102.55 / -1.00 / 92.9 | 35.42 / +61.49 / 90.2 | 0.41 / 0.26 ; 0.15 / 0.03 | no (8 violations) / no (12 violations) | 4.00 / 5.50 / 5.50 | 2.81 / 2.59 |
| `tall_and_short` | 2 | 0.84 / 1.18 / 1.68 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.66 / 1.86 | 21.66 / +0.00 / 180.0 | 29.34 / -0.02 / 180.0 | 0.41 / 0.25 ; 0.55 / 0.05 | no (8 violations) / no (13 violations) | 4.00 / 5.50 / 5.50 | 2.74 / 2.59 |
| `occluded_pair` | 0 | 0.84 / 0.75 / 0.28 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.99 / 0.60 | 26.17 / +0.00 / 17.8 | 25.58 / -0.52 / 90.0 | 0.41 / 0.19 ; 0.28 / 0.06 | no (8 violations) / no (8 violations) | 4.00 / 5.50 / 5.50 | 2.72 / 2.72 |
| `occluded_pair` | 1 | 0.49 / 0.25 / 0.92 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.38 / 0.43 | 22.28 / +62.50 / 61.7 | 27.20 / +62.48 / 180.0 | 0.41 / 0.19 ; 0.20 / 0.06 | no (12 violations) / no (12 violations) | 4.00 / 5.50 / 5.50 | 2.71 / 2.53 |
| `occluded_pair` | 2 | 0.84 / 0.29 / 1.22 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.76 / 0.38 | 22.80 / +0.00 / 7.1 | 22.89 / -0.52 / 93.3 | 0.41 / 0.17 ; 0.36 / 0.05 | no (4 violations) / no (8 violations) | 4.00 / 5.50 / 5.50 | 2.77 / 2.56 |
| `edge_to_edge` | 0 | None / None / None | no grasp / no grasp (2 actions, budget exhausted) / no grasp (2 actions, budget exhausted) | 2 / 2 / 2 | no (accepts action 1) / no (accepts action 1) | 0.00 / 0.00 | 0.01 / +0.00 / 0.1 | 0.01 / -0.02 / 0.1 | 0.28 / 0.28 ; 0.25 / 0.25 (only the hover is commonly accepted; at the descend PyBullet rejected, the arms rest 2.28 / 2.21 cm apart) | no (3 violations) / no (3 violations) | 6.75 / 2.25 / 2.25 | 3.34 / 3.28 |
| `edge_to_edge` | 1 | 1.34 / 0.79 / 1.09 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.73 / 1.79 | 17.25 / -62.50 / 114.8 | 1.76 / -0.01 / 2.1 | 1.51 / 0.04 ; 1.42 / 0.03 | no (12 violations) / no (8 violations) | 7.75 / 6.25 / 7.00 | 2.98 / 3.49 |
| `edge_to_edge` | 2 | None / None / None | no grasp / no grasp (2 actions, budget exhausted) / no grasp (2 actions, budget exhausted) | 2 / 2 / 2 | no (accepts action 1) / no (accepts action 1) | 0.00 / 0.00 | 0.01 / +0.00 / 0.1 | 0.01 / -0.02 / 0.1 | 0.29 / 0.29 ; 0.26 / 0.26 (only the hover is commonly accepted; at the descend PyBullet rejected, the arms rest 2.06 / 1.99 cm apart) | no (3 violations) / no (2 violations) | 6.75 / 2.25 / 2.25 | 3.41 / 3.37 |
| `dense_cluster` | 0 | 0.88 / 0.14 / 1.10 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.83 / 1.79 | 17.74 / +0.00 / 75.8 | 2.68 / -0.01 / 180.0 | 0.41 / 0.38 ; 0.48 / 0.36 | no (8 violations) / no (12 violations) | 4.00 / 5.50 / 5.50 | 2.63 / 2.37 |
| `dense_cluster` | 1 | 0.87 / 0.26 / 0.49 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.64 / 1.15 | 9.59 / +0.00 / 172.9 | 8.57 / -1.52 / 90.3 | 0.41 / 0.29 ; 0.56 / 0.56 | no (8 violations) / no (12 violations) | 4.00 / 5.50 / 5.50 | 2.56 / 2.78 |
| `dense_cluster` | 2 | 0.84 / 0.35 / 0.58 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.59 / 0.77 | 19.94 / +1.50 / 147.3 | 21.66 / +1.48 / 90.4 | 0.41 / 0.36 ; 0.24 / 0.24 | no (20 violations) / no (30 violations) | 4.00 / 5.50 / 5.50 | 2.76 / 2.71 |
| `height_variety` | 0 | 0.94 / 0.44 / 1.50 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.90 / 0.60 | 91.42 / -62.50 / 101.9 | 119.22 / -62.52 / 111.9 | 0.46 / 0.46 ; 0.35 / 0.01 | no (12 violations) / no (12 violations) | 4.00 / 5.50 / 5.50 | 2.85 / 2.68 |
| `height_variety` | 1 | 0.88 / 0.73 / 0.88 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.17 / 1.70 | 59.37 / +0.00 / 180.0 | 54.48 / -0.02 / 122.9 | 0.46 / 0.46 ; 0.47 / 0.01 | no (9 violations) / no (13 violations) | 4.00 / 5.50 / 5.50 | 2.85 / 2.77 |
| `height_variety` | 2 | 0.29 / 0.44 / 0.71 | placed / placed / placed | 6 / 6 / 6 | yes / yes | 0.18 / 0.62 | 36.18 / +0.00 / 161.4 | 53.78 / -0.02 / 7.2 | 0.46 / 0.46 ; 0.38 / 0.01 | no (9 violations) / no (6 violations) | 4.00 / 5.50 / 5.50 | 2.91 / 2.75 |

### Where the tracks agree

- **Every action PyBullet accepts, CoppeliaSim accepts.** In 19 of 21
  replays per engine the candidate accepts the same six actions in the same
  order and holds the same object at the same steps; the other two are
  discussed below. Every replay that reaches the grasp holds the target
  (19/19 per engine), releases and places it: the target ends 0.28-1.68 cm
  from the goal on MuJoCo and 0.12-1.20 cm on Bullet, against 0.29-1.45 cm
  for PyBullet on the same 19 seeds.
- **The arm reaches the same places.** After the first move the
  end-effector position at accepted moves is within 1.51 cm of PyBullet's
  on Bullet and 1.42 cm on MuJoCo, and the orientation within 0.60 and 2.71
  degrees; the maximum is the `edge_to_edge` seed-1 descend (action 1),
  where PyBullet's own move was accepted with a 1.4 cm residual and the two
  arms ended 1.5 cm apart. After the final action the position agrees
  within 0.04-0.46 cm (Bullet) and 0.01-0.56 cm (MuJoCo) and the orientation
  within 0.06-0.37 and 0.00-2.41 degrees, and after the release settle the
  position within 0.007-0.038 cm on MuJoCo and 0.45 cm on Bullet. All of
  these are inside the 2 cm / 12 degree characterization tolerances. At the
  home pose the position agrees within 0.084 cm (MuJoCo) and 0.057 cm
  (Bullet) and every object within 0.001 cm in XY, 0.02 cm in Z and 0.01
  degrees.
- **Objects that neither the arm nor the carried or released target touches
  stay put.** In every completed replay such objects agree within 0.01 cm
  and 0.1 degrees from the initial state to the settled state (for example
  the red cube in `two_object_sort`, whose three replays are within
  tolerance on both engines); the cubes the target touches are the
  bystanders that move, in the next section.
- **Simulation time has the same shape.** PyBullet steps 4.0 s per six-action
  episode in 18 of the 19 completed fixtures: hover 0.75 s, descend 0.75 s,
  close 0.5 s, transport 0.75 s,
  place 0.75 s, open 0.5 s; the exception is `edge_to_edge` seed 1, where
  PyBullet's descend took 3.75 s and its transport 1.50 s (7.75 s). CoppeliaSim
  steps the descend, close, place and
  open actions in the same 0.75, 0.5, 0.75 and 0.5 s, but 1.50 s for the
  hover from the home pose (360 steps), so an episode steps 5.5 s when the
  transport takes 1.50 s and 6.25 or 7.0 s when it takes 2.25 or 3.0 s.

### Where the tracks diverge

- **Stage: `edge_to_edge` seeds 0 and 2 (both engines).** PyBullet rejects
  the descend move (action 1) with `move failed: end-effector position error
  2.2 cm exceeds 2.0 cm` (seed 0) and `... 2.0 cm exceeds 2.0 cm` (seed 2)
  and the episode ends there, `terminated: True`. CoppeliaSim reaches the
  same target (`Panda arm reached target (position error 0.0 cm,
  orientation error 0.0 deg)`), but the reference has no third action to
  replay, so the replay ends with `action budget exhausted (6)` and
  `terminated: False`. The `compare` report names the stage divergence
  first and then lists the accepted-flag and terminated-flag violations and
  the 2.0-2.3 cm end-effector difference at that move (PyBullet's arm stopped
  short, CoppeliaSim's did not). The same-policy records below show what the
  backend does when it chooses its own actions on these seeds: it places
  the target.
- **The held target sits elsewhere in the gripper.** While held, the target
  is 0.34-1.95 cm from PyBullet's position for it on MuJoCo and 0.19-1.53 cm
  on Bullet. After release it is within the 1.5 cm object tolerance in all
  19 completed Bullet replays (0.17-1.34 cm) and in 16 of 19 MuJoCo replays;
  the five exceptions are 1.70-1.86 cm away (`tall_and_short` 0 and 2,
  `edge_to_edge` 1, `dense_cluster` 0, `height_variety` 1), all still within
  1.7 cm of the goal.
- **Bystanders move differently.** In 16 of the 19 completed replays per
  engine a bystander cube that the carried or released target touches ends
  more than 1.5 cm from PyBullet's pose for it: 1.8-119 cm in XY, up to 1.5 cm
  in Z while both stay on the table, and 2-180 degrees in orientation. The
  largest cases are the tall yellow cube in `tall_and_short` and
  `height_variety`: PyBullet's reference ends with it off the table (its
  centre 60-61 cm below the surface) in `tall_and_short` 0-2, `height_variety`
  1-2 and
  `occluded_pair` 1, and the CoppeliaSim replay usually knocks it off too,
  but it comes to rest 22-103 cm away. In `tall_and_short` 1 (MuJoCo) and
  `occluded_pair` 1 (both engines) PyBullet knocks it off while CoppeliaSim
  leaves it on the table; in `height_variety` 0 (both engines),
  `four_object_clutter` 2 (both engines, the red cube beside the goal) and
  `edge_to_edge` 1 (Bullet, the blue cube) the reverse happens. These contacts
  are the same ones the PyBullet fixture test documents as chaotic across
  pybullet builds, so they are reported, not gated as a backend defect.
- **The home pose is not the same wrist pose.** `HOME_JOINTS` is PyBullet's
  joint vector on both backends, but the native model's joint zeros differ
  from the URDF's, so at home the end-effector orientation reported in
  `read_state()` is 135.07 degrees (MuJoCo) and 135.04 degrees (Bullet) from
  PyBullet's. The parity harness prints this on the initial-state line and
  does not gate it; at every pose reached through the IK the reported
  orientation is in PyBullet's EE-link convention (within 2.71 and 0.60
  degrees of PyBullet's at accepted moves after the first, 2.41 and 0.37
  degrees after the final action).
- **Timing.** A six-action episode takes 16.6 s of wall time on MuJoCo and
  16.7 s on Bullet as a replay (19 completed replays each; 14.2-20.9 and
  15.0-17.9 s), against 0.41 s on PyBullet. Section "Known differences" has
  the per-action numbers.

### Same-policy check (CoppeliaSim's own perception)

`python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2
--sim-backend coppeliasim --engine <engine>` recorded the 21 episodes with
CoppeliaSim's camera and perception choosing the actions
(`parity/2027-01-02/record-<scenario>-<seed>-<engine>.json`). Compared with
the fixtures and the replays:

- **Outcomes: 21/21 placed on each engine**, every episode six actions,
  placements 0.12-1.55 cm from the goal (MuJoCo) and 0.02-1.21 cm (Bullet).
  This includes the two `edge_to_edge` seeds PyBullet fails and the two
  replays above could not finish.
- The first action target is within 0.5 cm of PyBullet's in 19 of 21
  episodes on each engine; `two_object_sort` seeds 0 and 2 sit just outside
  (0.51-0.53 cm). No action list is identical to PyBullet's, because the
  lower decimals of every move target follow the perceived object position.
- The record's outcome booleans and action count equal the replay's for 19
  of 21 seeds on each engine; the exceptions are the two `edge_to_edge`
  seeds whose reference script ends early (record: six actions, placed;
  replay: two actions, budget exhausted).
- The per-action simulation times equal the replays' (section "Known
  differences") in 19 of 19 completed seeds on Bullet and 18 of 19 on
  MuJoCo; the exception is `four_object_clutter` seed 2 on MuJoCo, whose
  transport took 1.50 s in the record and 2.25 s in the replay (one more
  settle block). So the arm's behaviour, not its perception, is what the
  replay measures.

## Seven-scenario three-way results (measured 2027-01-02 on `360d394`)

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

Each command prints successes over episodes per scenario and overall; the
three JSON reports are committed under `parity/2027-01-02/` and carry
`environment` (see "Environment and versions" for what it records). Wall time
for the 21 episodes including start-up: 8.0 s on track A, 419 s on track B
and 428 s on track C.

Wilson 95% intervals are derived from the printed counts with
`centre = (p + z^2/2n) / (1 + z^2/n)` and
`half = z * sqrt(p(1-p)/n + z^2/4n^2) / (1 + z^2/n)`, `p = k/n`,
`z = 1.959964`; for example 19/21 gives `p = 0.905`, centre 0.842 and
half-width 0.131, so 0.711-0.973, 21/21 gives 0.845-1.000, and 0/3 or 3/3
give 0.000-0.561 and 0.439-1.000. Model runs on CoppeliaSim come after the
scripted catalog and use `benchmarks.live_evaluation` with the same
`--sim-backend` flag; they are reported separately with the model id and
input modality, and none has been run.

| Scenario | PyBullet 3.2.7 / Bullet (track A) | CoppeliaSim / Bullet (track B) | CoppeliaSim / MuJoCo 3.2.6 (track C) |
| --- | --- | --- | --- |
| `two_object_sort` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `four_object_clutter` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `tall_and_short` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `occluded_pair` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `edge_to_edge` | 1/3 (0.061-0.792) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `dense_cluster` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| `height_variety` | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) | 3/3 (0.439-1.000) |
| Overall (successes/episodes, Wilson 95%) | 19/21 (0.711-0.973) | 21/21 (0.845-1.000) | 21/21 (0.845-1.000) |

Cells read "successes/episodes (Wilson 95% interval)". Successful
placements ended 0.29-1.45 cm from the goal on track A (19 episodes,
median 0.94 cm), 0.08-1.46 cm on track B (21 episodes, median 0.51 cm) and
0.12-1.55 cm on track C (21 episodes, median 0.79 cm).

Failure detail of every failed episode, as printed:

- **Track A (PyBullet), 2 failures.** `edge_to_edge` seed 0: `move failed:
  end-effector position error 2.2 cm exceeds 2.0 cm`; seed 2: `move failed:
  end-effector position error 2.0 cm exceeds 2.0 cm`. Both are the descend
  move (action 1), rejected before any grasp; the other 19 episodes grasp,
  release and place.
- **Tracks B and C (CoppeliaSim), 0 failures.** No episode failed on any
  stage; 21/21 reached the grasp, held, released and placed on each engine.

**Reading the table.** The 21/21 against 19/21 is a divergence between two
different stacks, not a CoppeliaSim improvement over PyBullet: the two
episodes that differ are `edge_to_edge` seeds 0 and 2, where PyBullet's own
IK leaves its end-effector 2.0-2.2 cm short of the descend target and its
2 cm gate rejects the move, while the CoppeliaSim backend's multi-seed IK
reaches the target. Different simulator, engine, IK and motion path; the
same oracle. With three seeds per scenario the intervals of 19/21 and 21/21
overlap (0.711-0.973 against 0.845-1.000), and the parity replays show the
two backends still differ in where touched bystander objects come to rest.

## Known differences

Observed in the spike or fixed by the design; the parity run quantifies them.

- **IK solver and seeding (PR #10).** PyBullet uses
  `calculateInverseKinematics`; CoppeliaSim uses the `simIK` plugin
  (`simIK.addElementFromScene`, `syncFromSim`, `setObjectPose`,
  `handleGroup` without scene sync). A damped-least-squares solve seeded only
  from the current joints converges to a branch with the wrist joints pinned
  at their limits, 3-16 cm short of most catalog targets (the spike's
  10.60-degree first move; the first run's 9 and 12 rejected moves per 21
  episodes). Every IK round on the CoppeliaSim backend therefore solves from
  several seeds (the current joints, the previous accepted solution, the
  home pose and two fixed wrist postures, `IK_SEEDS`) and keeps the candidate
  that converged, stays clear of the joint limits (every joint at least 2
  degrees inside its interval) and moves the arm least from its current
  joints, taking the widest limit margin while an object is held
  (`IKCandidate.rank`). Measured: no replay rejects an action PyBullet
  accepts, and the end-effector at accepted moves is within 1.51 cm (Bullet)
  and 1.42 cm (MuJoCo) of PyBullet's and within 0.60 and 2.71 degrees -- the
  maximum is the `edge_to_edge` seed-1 descend, where PyBullet itself
  stopped 1.4 cm short of its target -- and within 0.46 / 0.56 cm and
  0.37 / 2.41 degrees after the final action.
- **Robot placement (PR #10).** The native model's root is the centre of its
  base pedestal, not the URDF base frame, so the model is placed at URDF
  base (0, -0.40, 0.625) + (-0.0413, 0, 0.070) (`ROBOT_ROOT_M`), which puts
  joint 2 where `panda.urdf` puts it; forward kinematics at the home pose
  then gives PyBullet's end-effector position (0.402, -0.400, 1.056) to
  within 0.1 cm. The parity replays measure 0.084 cm (MuJoCo) and 0.057 cm
  (Bullet) at the initial state.
- **Home settle (PR #10, #12).** PyBullet writes the home pose and steps
  60 x 1/240 s; the CoppeliaSim backend drives the arm there with the
  position controller in 0.25 s blocks until every arm joint is within 0.02
  rad of the home pose (at most 0.75 s, about 0.5 s in practice). Since PR
  #12 the outcome is recorded in `home_settle_converged` and a
  `RuntimeWarning` names the residual error when the cap is hit.
- **End-effector frame in `read_state()` (PR #10).** `SimState.ee_quaternion_xyzw`
  is in PyBullet's EE-link convention on both backends at every pose reached
  through the IK: the CoppeliaSim backend composes the EE dummy's orientation
  with a 180 degree turn about the approach axis
  (`EE_PYBULLET_FRAME_QUATERNION`), so a reached move target reads
  (1, 0, 0, 0) under either backend, and the parity replays measure at most
  2.71 degrees (MuJoCo) and 0.60 degrees (Bullet) between the two over all
  accepted moves (2.41 and 0.37 degrees after the final action). The convention does not hold at the home pose, where the two
  models' joint zeros put the wrist about 45 degrees apart and the reported
  quaternion is about 135 degrees from PyBullet's; `joint_positions_rad` is
  likewise the native model's. The move gate and the fingertip guard judge
  the EE dummy's own orientation throughout.
- **Transport path while holding (PR #10, #12).** PyBullet executes every
  move as one joint-space move. On CoppeliaSim a move while an object is
  held that raises the end-effector by at least 1 cm and also moves it
  sideways by more than 0.5 cm is executed as an in-place lift to the
  target height followed by the lateral move, because a joint-space path
  from a grasp pose can drag the object along the table and stall the arm on
  MuJoCo (`edge_to_edge` seeds 0 and 2 ended 40 cm short before the change).
  Straight-up lifts while holding are a single move (PR #12: the commanded
  move already is the lift), and descents and moves with an empty gripper
  are never split. This is an outcome-preserving motion-path difference: the
  lift target passes the same 2 cm / 10 degree gate and fingertip guard, a
  failed lift fails the move with the same detail string, and no threshold
  changes. Its cost is simulation time. The scripted baseline's transport
  (action 3) rises and moves 27-48 cm sideways on every seed, so it is
  always split: PyBullet takes 0.75 s (1.50 s in `edge_to_edge` seed 1,
  whose descend also took it 3.75 s), CoppeliaSim 1.50 s in 33 of the 38
  six-action replays (lift 0.75 s + transport 0.75 s), 2.25 s in 3 and
  3.0 s in 2 (a stage needing a second or third settle block). The same-policy
  records show the same split (MuJoCo 1.50 s in 16, 2.25 s in 1, 3.0 s in 4
  of 21; Bullet 1.50 s in 18, 2.25 s in 3). The worst case per transport is
  two full moves, 24 settle blocks or 18 s against PyBullet's 12 blocks or
  9 s. The end-effector trajectory of a transport therefore differs from
  PyBullet's, which `replay` reports.
- **First move from home.** The hover (action 0) takes two settle blocks
  (1.50 s, 360 steps) on CoppeliaSim against one (0.75 s) on PyBullet in
  every episode, so a six-action episode steps 5.5 s against 4.0 s before any
  transport surcharge.
- **Rig.** PyBullet loads the Panda URDF with its two finger joints. The
  CoppeliaSim arm is the native 7-joint model with a parallel-jaw gripper
  built in code; the model's child script `/Franka/Script` must be removed.
- **Grasp model.** PyBullet detects finger contact, then fixes the object to
  the end-effector with a `JOINT_FIXED` constraint. CoppeliaSim attaches the
  object to a force sensor on the hand with `setObjectParent(cube, fs, True)`;
  the object stays a dynamic body. Both release without zeroing velocities.
- **Held object.** Both backends keep the object's pose relative to the hand
  as it was when the fingers closed, but the fingers close on it
  differently: while held it is 0.34-1.95 cm from PyBullet's position on
  MuJoCo (finger positions -0.0022 and 0.0350 m, sum 3.28 cm against the
  5 cm cube: the pads penetrate or displace it, not investigated) and
  0.19-1.53 cm on Bullet (finger positions 0.0114-0.0242 and 0.0258-0.0386 m,
  sum 5.0 cm, the cube's width). After release the target is within 1.5 cm
  of PyBullet's placement in 19 of 19 Bullet and 16 of 19 MuJoCo replays.
- **Bystander contacts.** A cube the carried or released target touches
  comes to rest somewhere else in 16 of 19 completed replays per engine
  (1.8-119 cm, up to 180 degrees), including cases where one simulator
  knocks it off the table and the other does not. The same contacts are
  chaotic across pybullet builds (the fixture test gates around them), so
  this is reported as divergence rather than treated as a backend defect.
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
  step, about 6.5 ms in an empty scene and 11-13 ms with the robot scene
  (80-90 steps/s, measured 2027-01-02 on master `3c1ebf3` as 480 steps in
  5.3-6.1 s); PyBullet steps the same 480 steps in 0.024-0.027 s in process
  (17 700-20 000 steps/s). On the final backend a six-action episode takes
  16.6 s of wall time on MuJoCo and 16.7 s on Bullet as a replay (14.2-20.9
  and 15.0-17.9 s), 20.4 and 20.0 s per episode in the scripted catalog with
  perception, against 0.38-0.41 s on PyBullet (whose episode time goes to
  rendering and IK, not stepping): about 50x per catalog episode.
  CoppeliaSim stepping is duration based instead of step counted.
- **Lifecycle.** Objects created during a running CoppeliaSim simulation
  vanish when it stops, so the scene is built while stopped and rebuilt per
  episode. PyBullet creates a fresh physics client per episode.

## How to reproduce

All commands run from the repository root. Tracks B and C need the headless
application with its ZeroMQ remote API answering (see
`COPPELIASIM_SETUP.md`); only one client may use it at a time, so run the
CoppeliaSim commands one after another. Check the application first and
restart it when the port is open but the API is silent; during the
2027-01-02 re-run it went silent once after 33 replays on one instance and
once after idling, so each catalog-length run below was started on a fresh
instance, and the interrupted command was simply run again:

```sh
scripts/coppelia_launch.sh status   # exit 0: answering; 3: silent; 1: down (sandbox helper, not committed)
scripts/coppelia_launch.sh restart  # see COPPELIASIM_SETUP.md for the foreground form
.venv/bin/python -m benchmarks.coppelia_smoke
```

- **Three-way catalog** (tracks A, B, C): the three `benchmarks.evaluation`
  commands in the section above, about 8 s, 420 s and 430 s.
- **Golden action-trace replay** (tracks B and C), one process per trace and
  engine, 8-25 s each; exit 0 within tolerance, 1 on divergence:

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

- **Same-policy records** (tracks B and C), about 420 s each, then the
  comparison with the fixture of the same episode:

  ```sh
  ROBOARM_COPPELIA_ENGINE=mujoco .venv/bin/python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2 \
    --out-dir /tmp/record-mujoco --sim-backend coppeliasim --engine mujoco
  for f in /tmp/record-mujoco/*.json; do cp "$f" "docs/parity/2027-01-02/record-$(basename "$f" .json)-mujoco.json"; done
  .venv/bin/python -m roboarm.parity compare --reference docs/parity/2027-01-02/record-two_object_sort-0-mujoco.json \
    --candidate tests/fixtures/parity/two_object_sort-0.json
  ```

- **Throughput and grasp count** (scorecard rows 9 and 11): build a
  simulator through `roboarm.backends.sim_factory_for("coppeliasim")`, time
  `sim._advance(2.0)` against the `step_count` of `sim.read_state()`, and run
  `sim.execute` with PyBullet's hover, descend and close actions on ten
  fresh scenes, reading `sim.held` and `simulator_version`. The PyBullet
  figure is `TableSim._step(480)` timed the same way.
- **Live module** (scorecard row 13 and the version read-back), about 122 s:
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
| 2027-01-02 | First three-way run recorded on master `3c1ebf3` (before the IK hardening): 19/21 on PyBullet against 10/21 on CoppeliaSim/MuJoCo and 7/21 on CoppeliaSim/Bullet; 0/42 replays within tolerance; every CoppeliaSim failure a rejected move before the grasp. Follow-up: harden the CoppeliaSim arm (PR #10). | Sections "Parity results" and "Seven-scenario three-way results" of that run; raw files replaced by the final run. |
| 2027-01-02 | Final three-way run on master `360d394`; the default is not reconsidered. Under the unchanged oracle the scripted catalog scores 19/21 on PyBullet against 21/21 on CoppeliaSim/MuJoCo and 21/21 on CoppeliaSim/Bullet, the two extra episodes being `edge_to_edge` seeds 0 and 2, where PyBullet's own descend move is rejected at 2.0-2.2 cm; no episode that reached the grasp failed on any track. Parity: 6/42 replays within tolerance, no replay rejects an action PyBullet accepts, the end-effector at accepted moves within 1.51 cm (Bullet) / 1.42 cm (MuJoCo) and 0.60 / 2.71 degrees of PyBullet's (0.46 / 0.56 cm and 0.37 / 2.41 degrees after the final action), and the remaining divergence in touched bystander objects. The default stays PyBullet on throughput: a six-action episode costs 20.0-20.4 s of wall time on CoppeliaSim (16.6-16.7 s as a replay) against 0.38 s on PyBullet, about 50x, and a rising transport costs 1.50-3.0 s of simulation against 0.75 s. The catalog result is a divergence between two stacks, not evidence that CoppeliaSim is the better simulator, and the model runs that would test that question have not been made. | Sections "Parity results", "Seven-scenario three-way results" and "Known differences"; raw files under `parity/2027-01-02/`. |
| open | Whether CoppeliaSim ever becomes the default. No switch before the seven-scenario three-way run shows fewer IK and grasp failures at acceptable throughput with unchanged thresholds, and model runs on both backends exist. | The scripted catalog now shows 21/21 against PyBullet's 19/21 at unchanged thresholds, but a six-action episode costs about 50x the wall time and no model run on CoppeliaSim exists, so the condition is not met. |

Rollback is always "omit the flag": without `--sim-backend coppeliasim` (or
`ROBOARM_SIM_BACKEND=coppeliasim`) every entry point builds the PyBullet
backend.
