# ADR 0001: Additive simulator backend, PyBullet stays the default

- **Status:** Accepted
- **Date:** 2027-01-01 (decisions locked); recorded 2027-01-02 after the
  Phase-0 spike
- **Related:** [`../COPPELIASIM_SETUP.md`](../COPPELIASIM_SETUP.md),
  [`../SIM_BACKEND_COMPARISON.md`](../SIM_BACKEND_COMPARISON.md),
  [`../superpowers/specs/2027-01-01-coppeliasim-backend-design.md`](../superpowers/specs/2027-01-01-coppeliasim-backend-design.md)
  (sections 6 and 11)

## Context

- RoboArm runs all simulation, rendering and physics through PyBullet in
  process (`roboarm/sim.py`): `TableSim`, TinyRenderer cameras, Bullet
  contacts, `calculateInverseKinematics`, and a grasp that fixes the object to
  the end-effector with a `JOINT_FIXED` constraint. The harness, evaluators,
  verification, scenarios and tests read this contract directly; tests patch
  `harness.TableSim.from_scenario` and `roboarm.evaluation.TableSim.execute`.
- CoppeliaSim is being evaluated for better simulation and visual quality, a
  wider choice of arms, and more control (selectable physics engines, built-in
  IK/FK and planning, sensors, a scene editor).
- Constraints: the default `unittest` suite and the public headless CI must
  stay green with no CoppeliaSim install or process; the installed application
  is the Edu edition, which is for education and non-commercial use; a model
  score measured on a different simulator is uninterpretable without a parity
  harness.
- The Phase-0 spike on 2027-01-02 returned GO with two scope reductions: the
  OpenGL3 coded render mode is unavailable headless (legacy mode 2 is used),
  and the native Panda model has no gripper, so one is built in code.

## Decision

Add CoppeliaSim as an additive second backend. PyBullet remains the default
for every entry point.

1. **One construction seam.** `roboarm/backends.py` builds simulators for the
   scripted evaluators. `default_sim_factory` resolves
   `TableSim.from_scenario` at call time, so the existing class-level patches
   keep intercepting the default path. The backend selector returns that
   factory for `pybullet` and imports the CoppeliaSim backend lazily, inside
   the `coppeliasim` branch only.
2. **A separate module.** `roboarm/coppelia_sim.py` provides
   `CoppeliaTableSim` with the same duck-typed surface as `TableSim`
   (`from_scenario`, `capture`, `execute`, `close`). It connects to a local
   application over the ZeroMQ remote API (client 2.0.4, default port 23000)
   and is never imported by the default path.
3. **Module globals untouched.** `harness.TableSim` and
   `evaluation.TableSim` stay the PyBullet class, so the existing patches and
   tests pass unchanged.
4. **Explicit selection.** `--sim-backend {pybullet,coppeliasim}` (default
   `pybullet`) and the matching `ROBOARM_SIM_BACKEND` setting choose the
   backend; `ROBOARM_COPPELIA_ENGINE` chooses the CoppeliaSim physics engine
   (`mujoco` by default, also `bullet`, `ode`, `newton`; the value is
   lower-cased before lookup).
5. **Additive camera contract.** `CameraInfo.segmentation_scheme` names the
   mask semantics: `pybullet_body_link` (default, current behaviour) or
   `coded_handle`, where the mask carries CoppeliaSim object handles and
   `instance_colors` maps them to scene colours. Perception branches on the
   scheme; the 11-argument constructor and the default behaviour are
   unchanged.
6. **CoppeliaSim rig and grasp.** The native seven-joint
   `FrankaEmikaPanda.ttm` is loaded, its child script `/Franka/Script` is
   removed because it overrides joint targets, and a parallel-jaw gripper is
   built in code and attached at the flange force sensor. A grasp attaches the
   object to a force sensor on the hand; the object stays a dynamic body and
   no velocity is ever zeroed.
7. **Versioned reporting.** Every report and manifest records the simulator,
   its version, the physics engine and, for CoppeliaSim, the remote API client
   version. These fields arrive with the backend wiring pull requests; until
   then manifests record the Python, numpy and pybullet versions under
   `versions`. CoppeliaSim results are a separate baseline and are never
   ranked against PyBullet results without the parity caveat.
8. **Licensing and CI.** No CoppeliaSim binary and no Edu-authored `.ttt`
   scene is committed; the scene is built in code at run time. No public CI
   job runs CoppeliaSim; its live tests are opt-in through
   `ROBOARM_COPPELIA_TEST=1`, and the module's unit tests run against a fake
   remote client.

Implementation status at 0df4595: decisions 1 (default factory only), 3 and 5
landed in PR #2; decisions 2, 4, 6, 7 and 8 and the backend selector land
with the backend and wiring pull requests.

Implementation status after the wiring pull request (PR #5): decision 4 landed
(`--sim-backend` / `ROBOARM_SIM_BACKEND` everywhere, `ROBOARM_COPPELIA_ENGINE`
lower-cased before lookup) together with the `pybullet` half of the selector
and the simulator keys of decision 7 (`sim_backend`, `physics_engine`,
`remote_api_version`, and `simulator_version` where a backend reports it:
the installed pybullet version, `null` for CoppeliaSim until its backend
declares the application version). The wiring accepts `mujoco` and `bullet`,
the two engines the backend implements, and rejects `ode` and `newton` until
the backend supports them; decisions 2 and 6, the `coppeliasim` half of the
selector and decision 8 land with the backend pull request.

Implementation status after the backend pull request (PR #7): decisions 2
and 6, the `coppeliasim` half of the selector and decision 8 landed in
`roboarm/coppelia_sim.py` (`CoppeliaTableSim`, unit-tested against a fake
remote client, with the opt-in live module). A constructed `CoppeliaTableSim`
declares the application version it reads from the running application (for
example `"4.10.0 rev0"`) as `simulator_version`, so decision 7's
`simulator_version` is recorded for CoppeliaSim harness runs as well; the
static `simulator_metadata("coppeliasim")` keeps `None` because it contacts
no application.

## Consequences

- **The default path is unchanged.** The zero-install test suite, CI and the
  PyBullet benchmark numbers keep working, and the two backends can be
  compared on the same seven scenarios before any default switch.
- **Rollback is trivial.** Omit `--sim-backend coppeliasim` (or leave
  `ROBOARM_SIM_BACKEND` unset) and every entry point builds PyBullet. The
  CoppeliaSim module can be deleted without touching the default path.
- **Duplication.** Two simulators implement one contract (scene build,
  cameras, depth, segmentation, grasp, stepping). Every change to the contract
  must be made in both and checked by the parity test.
- **Parity burden.** The oracle and motion thresholds were tuned on PyBullet.
  The comparability track keeps them unchanged on CoppeliaSim and reports the
  engine change; a golden action-trace parity harness still has to be built,
  and divergence between engines is expected and must be reported, not hidden.
- **Throughput.** Stepping a remote application costs about 6.5-11 ms per
  step, so a six-action episode takes an estimated 25-30 s of wall time
  against 0.35 s on PyBullet. CoppeliaSim runs are slower and need a running
  application.
- **Operational quirks.** Headless use needs the Qt `offscreen` platform with
  `-h` (`-H` is unavailable in the 4.10.0 rev0 build); the OpenGL3 coded
  render modes do not work in that mode; objects created during a running
  simulation vanish when it stops, so scenes are built while stopped and
  rebuilt per episode.
- **Licensing.** The Edu edition is accepted for local research only. Revisit
  a Pro licence before any commercial or redistributed use; CoppeliaSim
  cannot become a public CI dependency under this decision.

## Alternatives rejected

- **Big-bang rewrite (replace PyBullet with CoppeliaSim everywhere).**
  Highest risk; it loses the zero-install headless gate and the working
  evaluation harness, exposes CI to the Edu licensing question, and allows no
  A/B comparison. Revisit only after the additive track has produced parity
  and seven-scenario evidence.
- **MuJoCo-only standalone backend.** MuJoCo has the better contact model and
  runs naturally headless, but it is an embeddable library with no scene
  editor, no engine switching and more code to write. CoppeliaSim 4.10 already
  bundles MuJoCo 3.2.6 as a selectable engine, so MuJoCo-style contacts can be
  sampled without a third backend.
- **Shipping a binary `.ttt` scene.** An Edu-authored binary scene cannot be
  committed under the licensing decision, and it would hide the scene
  construction that the parity test needs to mirror. The scene is built in
  code at run time instead.
- **Full abstraction threaded through every module at once.** Deferred: too
  broad before CoppeliaSim has proven itself. The seam is designed so that
  threading a backend flag through the remaining entry points is mechanical.
