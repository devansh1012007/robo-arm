# Design: Additive CoppeliaSim Backend for RoboArm

> **Companion docs (same folder):** `2027-01-01-00-master-documentation-index.md` (start here), `2027-01-01-02-first-principles-and-gap-analysis.md` (v3 gaps, parity gates, Phase-0 scorecard), `2027-01-01-04-repo-documentation-manifest.md` (in-repo docs to write). This spec is v2.1; the addendum in file 02 extends it.

- **Status:** DRAFT v2.1 — user decisions locked 2027-01-01 (§11). Committed in `docs/superpowers/specs/`; next step is the Phase 0 spike then Phase 1.
- **Date:** 2027-01-01
- **Verified against repo HEAD:** `326e487` ("Remount wrist camera beside hand along approach axis (#4)").
- **Verified against this machine:** CoppeliaSim Edu **4.10.0 rev0** installed at `~/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04`; function client **2.0.4** bundled; no Coppelia process running, port 23000 closed at review time.
- **v2 changes:** independent builder review + direct verification — native color-coded **handle segmentation** (§7.8), episode/scene **lifecycle & cleanup** (§7.2), **weld-based grasp** (§7.7), the minimal **test-preserving seam** to run the real baseline in Phase 1 (§8), pinned **4.10 + client 2.0.4 + native Panda TTM** (§4/§7.5), depth/row-order conventions (§7.8), capability-aware skip guard (§7.13), and concrete Edu licensing (§11).

---

## 1. Intent and why

RoboArm currently runs all simulation, rendering, and physics through PyBullet in-process. The user wants to evaluate **CoppeliaSim** (formerly V-REP) for:

1. **Better simulation / visual quality** than PyBullet's TinyRenderer and Bullet defaults.
2. **More diverse arm selection** — Coppelia ships many robot arms and grippers (one is already on this machine).
3. **More control** — swappable physics engines, built-in IK/FK, path planning, sensors, and a scene editor.

The chosen strategy is **side-by-side additive**: keep PyBullet as the default and add a separate `roboarm/coppelia_sim.py`. The existing PyBullet path, tests, CI, and benchmark numbers must not break. The two backends can later be compared on the same seven scenarios before any default switch.

This document captures **every issue and finding from the planning conversation and the independent review**, the proposed interface, the phased build, and the decisions that remain with the user.

---

## 2. Goals, non-goals, anti-goals

### Goals
- Add `roboarm/coppelia_sim.py` with a `CoppeliaTableSim` class matching the `TableSim` surface used by the harness, evaluation, verification, and scenarios.
- Connect to a **local** CoppeliaSim over the ZeroMQ function API. The only internet traffic remains LLM inference to OpenCode Go.
- Preserve the data contract: `CameraFrame` (RGB + metric depth + segmentation), `Action`/`ActionResult`, object IDs `body-N`, cm workspace coordinates, and the placement oracle.
- Reuse the seven scenarios and their exact world coordinates.
- Keep the existing `unittest` suite green with no Coppelia install/process required.
- Run the **real** `roboarm.evaluation.evaluate_scenario` scripted baseline against Coppelia as the Phase 1 acceptance (not a copied script).
- Document setup, behavior differences, licensing, and the future web GUI (separate doc).

### Non-goals (this phase)
- Removing or deprecating PyBullet.
- Bit-identical physics or pixels between backends.
- Real-robot control or sensor-grade camera claims (AGENTS.md scope).
- Rewriting the model/intent layer.
- Building the web GUI here (see `2027-01-01-web-gui-design.md`), though the neutral `read_state()` seam is shared.

### Anti-goals
- Do not relax the 2 cm motion bound or the 3 cm/1.5 cm/velocity verification thresholds to force a pass.
- Do not freeze objects or zero velocities to make the "stationary/on-table" checks vacuous.
- Do not add a hard Coppelia dependency that breaks headless CI.
- Do not commit Edu-authored binary scenes/models or Coppelia binaries.
- Do not claim official LIBERO/CALVIN/SIMPLER results.

---

## 3. Current-state contract (PyBullet, verified at HEAD `326e487`)

### 3.1 World coordinates (replicate exactly)
From `roboarm/sim.py`:

- `table_z = 0.625` m; table box half-extents `(0.30, 0.30, 0.025)`, center `(0.45, 0, table_z - 0.025)` → top z = 0.625, spans x `[0.15, 0.75]`, y `[-0.30, 0.30]`.
- Robot base `(0, -0.40, 0.625)` (near table edge).
- Object spawn: `world = (0.15 + x_cm/100, -0.30 + y_cm/100, table_z + height_cm/200)`.
- Workspace cm origin `(0,0)` ↔ world `(0.15, -0.30)`; 60 cm ↔ 0.60 m.
- Move target: `(0.15 + x/100, -0.30 + y/100, table_z + z/100 - 0.02)`, fixed EE orientation from Euler `(π, 0, 0)`.
- Verification inverse mapping: `x_cm = (pos[0]-0.15)*100`, `y_cm = (pos[1]+0.30)*100`.
- Bounds: x,y ∈ [0,60] cm, z ∈ [0,30] cm.

### 3.2 Robot rig (Panda-specific hardcoded indices)
- URDF `franka_panda/panda.urdf` from `pybullet_data`.
- `ee_link = 11`; arm joints `[0..6]`; finger joints `[9,10]`.
- Initial arm q `[0,-0.5,0,-2.3,0,1.8,0.8]`; fingers reset to 0.04.
- Arm motors POSITION_CONTROL `force=120`, `maxVelocity=1.5`; fingers `force=40`.

### 3.3 Stepping / timing
- `fixedTimeStep=1/240`, `numSolverIterations=100`, gravity `(0,0,-9.81)`.
- Reset settles 60 steps; move 180; gripper 120.
- Move acceptance: measured EE error ≤ `move_tolerance_m = 0.02`.

### 3.4 Grasp
- Close fingers → `getContactPoints(bodyA=robot)` → touching body in `body_colors` becomes `held`.
- Create `JOINT_FIXED` constraint EE↔object with measured relative transform; `changeConstraint(maxForce=100)`.
- Open removes constraint, clears `held`.
- **Identity requirement:** `roboarm/evaluation.py:91` does `grasped = sim.held is target` — `held` must be the exact `SimObject` instance from `sim.objects`, not a reconstructed copy. Verification requires `sim.held is None` **and** `sim._grasp_constraint is None`.

### 3.5 Cameras (current code — read from `CameraInfo` at runtime; values below are a reference)
- **Workspace:** eye `(0.45,0,1.45)`, target `(0.45,0,0.625)`, 320×240, fov 60°, near 0.05, far 2.0.
- **Wrist (`auxiliary_0`, remounted in PR #4):** **320×240**, fov **75°**, near 0.015, far 0.8. Constructor placeholder `(0,0,0)→(0,0,-0.1)` is overwritten each `capture()`; live mount eye local `(0.05,0,-0.105)`, target local `(0.05,0,0.095)`, up local `(1,0,0)` (robosuite-style eye-in-hand).
- One `getCameraImage` call (TinyRenderer + `ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX`) returns RGBA, z-buffer, segmentation.
- Depth: `depth_m = f*n / (f - (f-n)*zbuf)` (positive camera-space Z).
- `CameraInfo` stores flat column-major OpenGL view/projection matrices; `perception.py` reshapes with `order="F"`.

### 3.6 Perception coupling
- Unprojects with `inverse(projection @ view)` and the clip mapping.
- Instance id `seg & ((1<<24)-1)` (low 24 bits = body id).
- Color from median RGB vs `COLORS`, squared-distance threshold 12000; drops table/robot/background.
- Emits `ObjectEstimate(object_id=f"body-{body_id}", ..., segmentation_id=int(body_id))`.

### 3.7 Other direct PyBullet touches (the required compatibility surface)
- `verification.py`: `sim.p.getBasePositionAndOrientation(body_id, physicsClientId=...)`, `sim.p.getBaseVelocity(...)`, `sim.held`, `sim._grasp_constraint`, `sim.table_z`, `sim.objects`.
- `scenarios.py:evaluate_placement`: `sim.p.getBasePositionAndOrientation(...)`.
- `evaluation.py`: `TableSim.from_scenario`, `sim.capture()`, `sim.execute()`, `sim.held is target`, `evaluate_placement`.
- `harness.py`: `TableSim.from_scenario`; prints backend; completion check expects `body-{target.body_id}`.
- **Test patch targets that must keep working:** `tests/test_cli_live.py` patches `harness.TableSim.from_scenario` (~7 tests); `tests/test_evaluation_suite.py` patches `roboarm.evaluation.TableSim.execute`. Therefore the module-level names `harness.TableSim` and `evaluation.TableSim` must remain the PyBullet class and the default.
- `benchmarks/live_evaluation.py` records the `pybullet` version in the manifest.

---

## 4. Environment facts verified on this machine

- **App:** `~/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04/coppeliaSim.sh` (Edu 4.10.0 rev0). Libraries present: `libsimZMQ`, `libsimURDF`, `libsimOpenGL3`, `libsimPovRay`, `libsimBullet-2-78`, `libsimBullet-2-83`, `libsimODE`, `libsimMujoco` (MuJoCo 3.2.6), `libsimNewton`, `libsimVortex`, `libsimIK`, `libsimOMPL`, `libsimROS2`, `libsimGLTF`.
- **Native robot:** `models/robots/non-mobile/FrankaEmikaPanda.ttm` exists.
- **Python client:** bundled `programming/zmqRemoteApi/clients/python` is `coppeliasim_zmqremoteapi_client` **2.0.4** (requires Python ≥3.8; deps `pyzmq` + **`cbor`** — not `cbor2`). PyPI latest is also 2.0.4. Default endpoint `localhost:23000`; `RemoteAPIClient()` → `client.require('sim')`; stepping via `sim.setStepping(True)`, `sim.startSimulation()`, `sim.step()`, `sim.stopSimulation()`.
- **New OOP client:** `coppeliasim-python` (the 4.11.x line per the review, published 2026-12) targets zmqRemoteApi-2 and may require a newer app/server addon. **Do not use for Phase 1** against the installed 4.10; confirm the exact version on PyPI if it is ever adopted.
- **Vision API (4.10 local manual/headers):**
  - `sim.getVisionSensorImg(handle)` → image buffer + resolution.
  - `sim.getVisionSensorDepth(handle, options=0)` → bytes; **bit0=1 returns meters**, else normalized 0..1; decode with `sim.unpackFloatTable`; requires a prior `sim.handleVisionSensor`.
  - Render-mode constants in `programming/include/simLib/simConst.h`: `sim_rendermode_opengl=0`, `sim_rendermode_colorcoded=2`, `sim_rendermode_povray=3`, `sim_rendermode_opengl3=6`, `sim_rendermode_oglimg=8`, `sim_rendermode_codedimg=9`.
  - Manual: *"Legacy OpenGL, color coded handles: renders the objects by coding their handles into the colors. The first data packet returned by `sim.readVisionSensor`/`sim.handleVisionSensor` ... represent the detected object handles (round the values down)."*
- **Headless flags:** `-h` emulated headless (suppress windows); `-H` true headless via `libcoppeliaSimHeadless` (manual still notes a display server may be required); `-s<ms>` auto-run; `-q` quit after run; scene/model as positional arg. POV-Ray is much slower and changes appearance.

---

## 5. Complete issue inventory (conversation + review)

1. **Process model:** in-process PyBullet vs external Coppelia app + socket; connection lifecycle and port-ready wait.
2. **Synchronization:** enable stepping mode and trigger each step to preserve capture→act→step.
3. **Scene authoring & lifecycle:** code-built scene vs API/`.ttt`; **and per-episode cleanup in a long-lived app** (review finding — see §7.2).
4. **Robot identity:** no shared joint indices; per-robot handle map; native TTM vs URDF frame differences.
5. **IK/control:** scene IK groups/`simIK` vs PyBullet `calculateInverseKinematics`; 2 cm bound and force/velocity params have no 1:1 mapping.
6. **Grasp model:** fixed constraint vs **weld/force-sensor attachment** (naive parenting dynamically resets the hierarchy and is not an equivalent fixed weld); preserve dynamic object state and the velocity gate.
7. **Segmentation — UPDATE: native handle coding exists.** Coppelia can render color-coded handles and return visible handles via packet1; a coded pass cannot also be RGB, so it costs an extra sensor/render. Color-key remains a fallback. This is materially better than the "no segmentation" assumption in v1.
8. **Camera matrix/depth/row order:** reproduce column-major OpenGL matrices; depth must be planar camera-Z meters (`options=1`); apply the same row flip to RGB/depth/seg; normalize empty/background depth to PyBullet's far convention to avoid z-buffer division by zero/NaN.
9. **Verification oracle:** shim the two `sim.p` calls or add a neutral state interface; grasp/released state differs; preserve `held is target` identity.
10. **Determinism:** localhost removes network unreliability, not call latency or engine differences; fixed dt + stepping + seeded jitter; cross-engine numeric parity not expected.
11. **Headless/CI:** Coppelia needs a process and possibly a display for vision; skip guard must perform a real capture, not just a TCP connect.
12. **Packaging:** separate optional requirements file; Coppelia app install/version; client dep is `cbor`.
13. **Licensing:** installed copy is **Edu — education-only, no commercial use**; avoid committing Edu-authored binaries/scenes and public CI until licensing is settled.
14. **Reporting/manifest:** record backend, app version, client version, physics engine, and render mode.
15. **YOLO/world-model question (resolved):** YOLO gives boxes/classes + tracker IDs, not stable body IDs or metric depth; it remains an optional future fallback, not Phase 1. A general world model is not pip-installable into `perception.py` today.
16. **Localhost (resolved):** removes firewall/DNS/remote-TLS issues, not socket round-trips, lifecycle, stepping, or process supervision.
17. **Frontend/display:** no web UI today; Coppelia GUI is the richer visual debugger; browser GUI is a separate project whose live 3D view needs the shared `read_state()` hook.
18. **Test coupling (review):** tests patch `harness.TableSim.from_scenario` and `evaluation.TableSim.execute`; any seam must keep those module globals and default behavior intact.

---

## 6. Approaches considered

### A. Single-backend replacement
Delete PyBullet; rewrite everything for Coppelia. Rejected for now: largest risk, loses the zero-install headless gate and the working evaluation harness, licensing/CI exposure, no A/B comparison.

### B. Full abstraction wired everywhere immediately
Define a `SimBackend` protocol and thread a backend flag through harness/CLI/evaluation/benchmarks/tests in one change. Deferred: too broad before Coppelia is proven; but the interface is designed now so the later move is mechanical.

### C. Side-by-side additive module (SELECTED)
Keep `sim.py` and module globals unchanged. Add `roboarm/coppelia_sim.py` with an interface-compatible class. Phase 1 adds only **default-preserving seams** (an optional `sim_factory` and the additive `CameraInfo`/perception field) so the **real** `evaluate_scenario` can run on Coppelia. CLI/live-matrix wiring is Phase 2.

---

## 7. Decided design

### 7.1 Module/class
- `roboarm/coppelia_sim.py` → `CoppeliaTableSim`. Do **not** replace `TableSim` in `harness`/`evaluation` namespaces.
- Lazy import of `coppeliasim_zmqremoteapi_client` inside `__init__`; raise a clear install/startup `RuntimeError` if unavailable or the port is closed.
- Start as one file; split into `roboarm/coppelia/` (`connection.py`, `scene.py`, `rig.py`, `camera.py`, `shim.py`) only if it outgrows surrounding modules.

### 7.2 Connection, scene ownership, and episode lifecycle (review-critical)
- Endpoint `localhost:23000`; constructor args + later settings/env (`ROBOARM_COPPELIA_HOST/PORT`).
- **Require a dedicated automation scene/instance** — never attach to or mutate a user's hand-authored scene. Phase 1 expects a developer-started Coppelia with an empty scene (or a dedicated template).
- The backend tracks **every handle it creates** (floor, table, cuboids, sensors, loaded robot model root, IK targets). Each `CoppeliaTableSim` instance builds its own contents; `close()` must: stop simulation, remove exactly the tracked handles (robot model root included), clear internal maps, and disconnect — leaving the persistent app as found. This matters because `run_episode`/`evaluate_scenario` construct and close a sim **per episode**, and `run_live_matrix` runs dozens sequentially in one process; leaking cuboids/sensors would corrupt segmentation and pose reads.
- Provide an explicit `reset()` (stop → remove tracked → rebuild) even though the current `TableSim` has none, for matrix reuse and tests.
- If in-process teardown leaks or handles drift, fall back to **auto-launching a dedicated `-h` Coppelia process per matrix run** (not per episode) and, if needed, restart per episode; record the chosen lifecycle in the manifest. Never kill a user-launched GUI; only terminate a process the backend itself spawned.
- A later optimization may load a dedicated `tabletop_panda.ttt` template and close that scene per episode instead of deleting primitives; do not commit an Edu-authored binary `.ttt` while licensing is unresolved (build it at runtime or keep it git-ignored under `artifacts/`).

### 7.3 Coordinates/units
Meters, right-handed Z-up, same constants as §3.1. Identical class attributes (`width_cm=60`, `height_cm=60`, `table_z=0.625`, `move_tolerance_m=0.02`).

### 7.4 Scene construction (hybrid recommended)
- Create floor + static table cuboid + dynamic colored cuboids + two vision sensors programmatically (remote API primitives; set respondable/collision flags, mass, color).
- **Robot source:** Phase 0 time-boxes both; **prefer the native `FrankaEmikaPanda.ttm`** (known joint/hand frames, no `package://` mesh issues, no URDF importer recentering). Fallback: import the PyBullet Panda URDF via the URDF plugin, treating it as the kinematic/mount reference — but note importer options (e.g. bit1/bit10 frame recenter) mean "same URDF" does **not** guarantee identical link frames, which affects the wrist mount offsets.
- Apply scenario jitter by setting object positions before start; the Python `random` seed logic in `scenarios.py` is reused unchanged.

### 7.5 Robot rig abstraction
```
RobotRig: arm_joint_handles[7], finger_handles[2], ee_handle, tip_handle, base_handle
```
Resolve by scene path/name with a per-robot profile; never hardcode integer indices. For the native Panda TTM, discover joint names at runtime and assert 7 arm + 2 finger joints and a clear hand/EE frame. This profile is the extension point for other arms.

### 7.6 Motion and IK
- Replicate the `move` bounds, target formula (incl. `-0.02` z), and down-facing orientation.
- Prefer an IK target (scene IK group or `simIK` via remote API) driven to the desired world pose; joints in position mode. Fallback: Python IK → joint targets.
- Replace fixed step counts with `_advance(seconds)`: in stepping mode call `sim.step()` until sim time advances the requested duration (reset 0.25 s, move 0.75 s, gripper 0.5 s), with a max-iteration guard.
- Read EE world pose; compute the same Euclidean error; preserve the exact failure wording so harness categorization works.

> **Implementation note (2027-01-02, PR #10 and PR #12).** `_advance(seconds)` landed as described (move 0.75 s blocks, gripper 0.5 s). The reset steps 0.25 s blocks until every arm joint is within 0.02 rad of the home pose, for at most 0.75 s, because the position controller carries the native model from its default pose; whether it converged is recorded in `home_settle_converged`. Every IK round solves from several seeds (current joints, previous accepted solution, home pose, `IK_SEEDS`) and keeps the candidate that converged, stays clear of the joint limits and moves the arm least (widest limit margin while holding); a single solve seeded from the current joints saturates the wrist joints. A lateral move that raises a held object by at least 1 cm is split into an in-place lift and the lateral move (`_lift_before_transport`), each stage judged by the same gate; a target straight above the end-effector is not split (PR #12). §7.7's implementation note is unchanged by these pull requests.

### 7.7 Gripper and grasp (weld, not naive parenting)
- Command finger targets (calibrate Panda range; PyBullet uses 0.04 open / 0.0 closed).
- After the 0.5 s close settle, detect contact/grasp candidate via contact info or a small gripper proximity sensor; preserve `grasp failed: gripper closed without contacting a scene object`.
- **Attachment:** use a rigid **weld / force-sensor constraint** between hand and object while the object remains a dynamic body (the Coppelia-recommended grasp pattern). A plain `sim.setObjectParent(..., keepPosition=True)` dynamically resets the hierarchy and is not an equivalent fixed weld; if parenting is used as a fallback, validate it carries the object and does not freeze it.
- Keep `held` pointing at the exact `SimObject` instance from `sim.objects`. Keep `_grasp_constraint` as a truthy sentinel while attached so existing verification reads pass.
- On open: remove the weld, restore full dynamic response, open fingers, clear `held`/sentinel, then allow the existing settle. **Do not zero velocities or freeze the object.** If the post-release 0.03 m/s gate still fails due to engine behavior, report the parity gap honestly rather than relaxing the gate.

> **Implementation note (2027-01-02).** The landed backend (`roboarm/coppelia_sim.py`, PR #7) keeps this section's decisions (attachment through a force sensor on the hand, the object stays dynamic, `held` is the exact `SimObject`, a truthy `_grasp_constraint` sentinel, no velocity zeroing) but follows PyBullet (`roboarm/sim.py`) rather than the wording above on two details: the open action opens the fingers and settles 0.5 s **while the object is still attached**, then removes the attachment and clears `held`/the sentinel (PyBullet's order, asserted by `test_grasp_carries_and_open_releases_in_pybullet_order`), and the failure string is `TableSim`'s exact `grasp failed: gripper closed without both fingers contacting a single scene object` (a grasp requires both pads to contact one object).

### 7.8 Cameras, depth, and segmentation (revised)
- Two vision sensors, both **320×240** (workspace fov 60; wrist fov 75, near/far per §3.5). Update wrist pose from the EE/hand handle before capture. Exact sensor-creation/property calls are confirmed in the Phase 0 spike against 4.10.
- **Capture sequence per sensor:** ensure `sim.handleVisionSensor`; read RGB via `sim.getVisionSensorImg`; read depth via `sim.getVisionSensorDepth(h, 1)` (meters) + `sim.unpackFloatTable`.
- **Depth normalization:** Coppelia meter depth is planar camera-Z; convert empty/background pixels (0 or far) to the same far convention PyBullet produces so `perception.py`'s z-buffer inversion never divides by zero/NaN. Apply the **same vertical row flip** (if needed) to RGB, depth, and segmentation so all channels stay pixel-aligned; calibrate orientation against a known table plane.
- **Segmentation — primary: native handle coding.**
  - Use a coded-handle render pass (`sim_rendermode_colorcoded=2` legacy, or `sim_rendermode_codedimg=9` OpenGL3 if the spike confirms it works in the run mode). Decode the coded buffer into a per-pixel `int32` handle mask; cross-check the visible set against `readVisionSensor` packet1 handles.
  - Because a coded pass cannot also yield RGB, either (a) one sensor switched normal→coded with an extra `handleVisionSensor`/read per camera, or (b) a second co-located coded sensor per view (up to four sensors). Choose by measured capture latency.
  - Set each `SimObject.body_id` to its Coppelia handle so `body-{handle}` IDs and `target.body_id` comparisons work; handles are small ints (< 2^24), so perception's mask is harmless.
  - Add `CameraInfo.segmentation_scheme: str = "pybullet_body_link"` (default preserves current behavior); Coppelia sets `"coded_handle"`. For that scheme, perception trusts the mask ids and assigns the known object color/name from the backend's handle→color map **without** the TinyRenderer-tuned 12000 rejection.
- **Fallback: color-key masks** using the unique per-scenario colors (all seven scenarios have unique colors within a scene). Note uniqueness is per scenario, not across a shared persistent scene — another reason for per-episode cleanup.
- **Camera matrices:** emit flat column-major OpenGL view/projection matrices matching PyBullet's conventions (small `lookAt`/`perspective` helpers or convert Coppelia matrices). Validate by unprojecting the table plane and object centers within tolerance.
- The wrist sensor must exist with correct shapes in Phase 1; exact mount-parity tuning can finish in Phase 2 because the scripted baseline never reads the wrist image.

### 7.9 Verification/scenarios compatibility (V1 shim for Phase 1)
- Implement an internal `_PyBulletShim` exposed as `sim.p` with:
  - `getBasePositionAndOrientation(body_id, physicsClientId=None) -> (pos, orn_xyzw)`
  - `getBaseVelocity(body_id, physicsClientId=None) -> (linear, angular)`
  - Both accept and ignore `physicsClientId`; return PyBullet-shaped tuples.
- `sim.client` may be the ZMQ client/sentinel; it is only passed back into shim calls.
- This lets `verification.py` and `scenarios.py` work **unmodified** in Phase 1.
- **Later (shared with web GUI):** add backend-neutral `read_state()`/`get_body_pose`/`get_body_velocity` and a `grasp_constraint_active` property to both backends and migrate verification/scenarios off the shim (the "V2" refactor). Keep PyBullet tests green.

### 7.10 Minimal test-preserving seam (Phase 1)
- `roboarm/evaluation.py`: add `sim_factory=TableSim` keyword to `evaluate_scenario` (and thread through `run_catalog`/benchmarks later). The module-level `TableSim` name stays the PyBullet class, so `patch("roboarm.evaluation.TableSim.execute")` still works; the factory is only replaced when a caller explicitly requests Coppelia.
- `harness.py`: keep `TableSim` as the module global/default so `patch("harness.TableSim.from_scenario")` keeps working. Add backend selection in Phase 2 (e.g. a factory that returns `CoppeliaTableSim` only for `sim_backend="coppeliasim"`).
- Phase 1 acceptance calls the **real** `evaluate_scenario("two_object_sort", seed=0, sim_factory=CoppeliaTableSim)` (and one clutter scenario), not a copied action list.

### 7.11 Harness/CLI/benchmark wiring (Phase 2)
- `settings.py`: `SIM_BACKEND="pybullet"` + `COPPELIA_HOST/PORT/SCENE/PHYSICS_ENGINE/AUTO_LAUNCH`.
- `harness.run_episode(..., sim_backend=None)` via a small factory; update the startup print to name backend + engine.
- `cli.py`: `--sim-backend {pybullet,coppeliasim}`.
- `benchmarks/evaluation.py` and `live_evaluation.py`: thread backend; manifest records `sim_backend`, Coppelia app version, client 2.0.4, engine, render mode (alongside the existing `pybullet` entry).
- Keep the callback contract unchanged (the web GUI builds on it).

### 7.12 Dependencies
- `requirements.txt` unchanged (`numpy`, `pybullet==3.2.7`) — also keeps `pybullet_data` available as the URDF reference.
- New `requirements-coppelia.txt`: `coppeliasim-zmqremoteapi-client==2.0.4` (pulls `pyzmq` + `cbor`). Record the actual resolved lock in the manifest; do not assume `cbor2`.
- CoppeliaSim application 4.10.0 installed separately (already present on this machine).

### 7.13 Testing and CI
- Existing suite is the gate and must pass with no Coppelia process.
- New `tests/test_coppelia_sim.py` **auto-skips** unless `ROBOARM_COPPELIA_TEST=1` or a reachable instance is found. The reachable health check must perform one real **RGB + depth + coded-handle capture** (not just a TCP connect), skipping/failing with a clear reason if vision is unsupported.
- Cover: connect/build/close cleanup (no handle leakage across two instances), frame shapes/dtypes, finite depth, coded mask decodes to cuboid handles, camera calibration, one reachable move vs the 2 cm bound, scripted baseline grasp→place→verify (or documented parity gap), and disconnect.
- Add `benchmarks/coppelia_smoke.py` mirroring `benchmarks/smoke.py`.
- **No Coppelia CI job** until a documented green Xvfb/OpenGL3 recipe exists; run Coppelia tests locally/manually and say so. Do not rely on `-H`/POV-Ray in CI without resolving the display/render caveats.

### 7.14 Determinism and comparability
- Fixed dt + stepping + Python-seeded jitter. Report backend/engine/render mode with every result. Compare scenario success rates and failure categories, not trajectories. Coppelia numbers are a new evaluation track vs the published PyBullet/Muse baseline.
- **Engine choice (user decision):** the first Coppelia track targets **MuJoCo 3.2.6** (bundled `libsimMujoco.so`). Because this changes both simulator *and* physics engine versus PyBullet-Bullet, Phase 2 should also record a **Bullet-engine Coppelia control run** on the same scenarios/seeds. The three-way comparison (PyBullet-Bullet vs Coppelia-Bullet vs Coppelia-MuJoCo) separates the simulator effect from the engine effect. Phase 0 should confirm the MuJoCo engine is selectable for the scene and that the weld/grasp behaves under it.

---

## 8. Phased delivery plan

- **Phase 0 — Spike (throwaway):** start the installed 4.10 (`coppeliaSim.sh -h` or GUI); connect with client 2.0.4; confirm (a) create cuboid + load `FrankaEmikaPanda.ttm`, (b) one RGB + meter-depth frame, (c) coded-handle pass decodes to the cuboid handle(s) and packet1 matches, (d) set a joint target and step, (e) weld-attach + carry + release, (f) row order/depth background normalization, (g) whether codedimg=9 works in `-h`/Xvfb vs only legacy coded mode, (h) per-call latency. Record exact API names and quirks.
- **Phase 1 — Additive module + real baseline:** implement `coppelia_sim.py` (connection, tracked scene, native Panda rig, cameras with coded segmentation, duration stepping, weld grasp, `_PyBulletShim`, cleanup/reset), the `sim_factory` seam + additive `CameraInfo`/perception branch, and `benchmarks/coppelia_smoke.py`. Run the real `evaluate_scenario` on `two_object_sort` and one clutter scene. No CLI/live-matrix changes.
- **Phase 2 — Wire-in:** backend factory + settings + CLI flag + evaluation/live-matrix threading + manifest fields + optional neutral `read_state()` (shared with web GUI) and V2 verification migration. Run all seven scenarios on both backends; write `docs/SIM_BACKEND_COMPARISON.md`.
- **Phase 3 — Hardening/docs:** `docs/COPPELIASIM_SETUP.md`, cleanup/leak tests, optional auto-launch and git-ignored template scene, performance pass, Xvfb recipe investigation.
- **Phase 4 — Web GUI:** separate design (`2027-01-01-web-gui-design.md`).

---

## 9. Risks / unknowns (spike first)

1. Which coded-handle mode (legacy `colorcoded=2` vs OpenGL3 `codedimg=9`) actually works in the chosen run/headless mode on 4.10; decode formula and extra-render latency.
2. Native Panda TTM joint/hand/EE names and finger mimic; whether its mount frame matches the PR #4 wrist offsets (URDF frame recenter caveat).
3. Weld/force-sensor attachment stability and the post-release velocity gate.
4. Camera matrix/depth/row-order calibration against `perception.py`.
5. Per-episode handle cleanup in a persistent app; leakage across dozens of episodes.
6. Headless vision on Linux (`-H` display caveat; POV-Ray speed/appearance; Xvfb + OpenGL3).
7. Per-turn remote-API call count and localhost latency; batch state reads.
8. Edu licensing for any public/commercial/CI use.
9. Engine parameter differences changing reachability/grasp outcomes (some scenarios already fail the 2 cm IK threshold on PyBullet).

---

## 10. Phase 1 acceptance criteria

- `python -m benchmarks.coppelia_smoke` connects to local Coppelia and reports correct RGB/depth/segmentation shapes and decoded handles.
- `evaluate_scenario("two_object_sort", seed=0, sim_factory=CoppeliaTableSim)` runs the real six actions; either verification succeeds or the exact failing stage/distance is documented with **unchanged thresholds**.
- Object IDs remain `body-<handle>` and `perceive()` matches `target.body_id`.
- Two sequential episodes leave no leaked handles/objects (cleanup test).
- Existing `unittest` suite passes unchanged (including the patched `harness.TableSim` / `evaluation.TableSim` tests).
- `docs/SIM_BACKEND_COMPARISON.md` records API/behavior/render/engine differences and side-by-side observations.

---

## 11. Decisions

### Resolved by the environment / review (recommended defaults)
- **Client:** pin `coppeliasim-zmqremoteapi-client==2.0.4` (matches installed 4.10; dep `cbor`). Do not adopt the OOP 4.11 client unless the app is upgraded.
- **App:** target the installed CoppeliaSim Edu 4.10.0 rev0; record exact version.
- **Segmentation:** native coded handles primary; color-key fallback; keep the additive `segmentation_scheme` field.
- **Verification:** V1 `_PyBulletShim` in Phase 1 (zero edits to verified logic); neutral `read_state()`/V2 in Phase 2 (also needed by the web GUI).
- **Phase 1 seam:** add default-preserving `sim_factory`; keep `harness.TableSim`/`evaluation.TableSim` globals.
- **Grasp:** weld/force attachment with object dynamic; no velocity freezing.

### User decisions locked (2027-01-01)
1. **Build order:** build **Coppelia Phase 0–1 first**; the web GUI follows as a later project (its shared `read_state()` hook can be pulled forward if convenient).
2. **Licensing:** **Edu local research is acceptable.** Use the installed Edu 4.10 for local evaluation; commit **no** Coppelia binaries or Edu-authored binary `.ttt`; keep Coppelia out of public CI; revisit a Pro license before any commercial or redistributed use.
3. **Shared seams:** **approved** — make additive, default-preserving edits to existing files (`sim_factory` in `evaluation.py`, `CameraInfo.segmentation_scheme` + perception branch, and later the harness `on_state`/`RunControl` hooks). Keep `harness.TableSim` and `evaluation.TableSim` as the PyBullet globals so existing patches/tests pass unchanged.
4. **First physics engine:** **MuJoCo 3.2.6** for the primary Coppelia track, with a Coppelia-Bullet control run in Phase 2 (§7.14).

### Builder calls (settle during implementation; correct only if wrong)
- **Robot/scene source:** Phase 0 spike compares native `FrankaEmikaPanda.ttm` vs PyBullet-URDF import; prefer the native TTM if its 7+2 joints and hand/EE frame are clean. Treat the PyBullet URDF as the kinematic/wrist-mount reference.
- **Episode lifecycle:** persistent dedicated automation app + rigorous per-episode tracked-handle cleanup; fall back to an auto-launched dedicated `-h` instance per matrix run (or per episode) if leakage/handle drift appears. Never touch a user-authored scene or kill a user-launched GUI.
- **App launch:** require a developer-started Coppelia for Phase 1; add auto-launch/teardown in Phase 3 if the workflow demands it.
- **Segmentation:** native coded-handle pass primary; color-key fallback; keep the additive `segmentation_scheme` field.
- **Verification:** V1 `_PyBulletShim` in Phase 1; neutral `read_state()`/V2 in Phase 2 (shared with the web GUI).
- **Client:** pin `coppeliasim-zmqremoteapi-client==2.0.4` (dep `cbor`); do not adopt the OOP 4.11 client unless the app is upgraded.

---

## 12. Appendix A — Alternatives to CoppeliaSim

| Simulator | Best for | Physics | RoboArm fit |
|---|---|---|---|
| PyBullet (current) | Simple Python experiments, headless CI | Bullet | In-process, free, works today |
| MuJoCo | Accurate contact, robot learning | MuJoCo | Best contacts; code-heavy; no scene editor; naturally headless; free |
| Isaac Sim / Isaac Lab | Photoreal sensors, synthetic data, ROS 2 | PhysX | Needs NVIDIA RTX; steep; overkill for tabletop |
| Webots | Teaching, ready-made robots | ODE fork | First-party ROS 2; fewer arms |
| Gazebo Harmonic | ROS 2 system testing | DART/Bullet | Heavy ROS dependency; poor fit for a Python-only harness |
| Genesis | Rigid/FEM/MPM/SPH multi-physics | Own engine | GPU-recommended; newer/less mature |
| Drake | Control/planning/optimization | Hydroelastic contact | Toolkit, not a turnkey simulator |

**Coppelia vs MuJoCo:** Coppelia is a full simulator *application* with an editor, five engines, many robots, and remote control; MuJoCo is an embeddable physics *library* with the best contact model but more code and no scene editor. Coppelia 4.10 already bundles MuJoCo 3.2.6 as one selectable engine, so the user can sample MuJoCo-style contacts without leaving Coppelia.

## 13. Appendix B — Frontend/display impact

RoboArm has no web frontend. Current surfaces are the PyBullet `--gui` window, artifacts (PNG/npz/JSON under `artifacts/`), and CLI logs. With additive Coppelia: CLI/reports unchanged; Coppelia's GUI is the richer visual debugger (contact/force visualization, video recording, scene editing); headless still needs offscreen/Xvfb. The browser GUI is the separate project in `2027-01-01-web-gui-design.md`; its live 3D view depends on the shared `SimState.read_state()` hook.

## 14. Appendix C — Advantages and "cool things"

**Advantages:** more built-in arms/grippers; per-scene physics-engine choice (incl. MuJoCo 3.2.6 on this install); better renderer (OpenGL3 shadows, POV-Ray); graphical scene editing; soft bodies/cloth/ropes via MuJoCo; built-in IK/FK and OMPL path planning; ROS 2 plugin; glTF export; no disruption to PyBullet runs.

**Cool things:** drag-and-drop scene building; run the same scene under Bullet/MuJoCo/ODE/Newton and compare; multiple arms on one table; conveyor belts and articulated drawers; wrist-mounted real camera models; record video from the GUI; visualize contact normals/forces/joint torques; path-planning demos; ROS 2 + RViz2; the in-browser 3D viewer planned in the web-GUI doc.

## 15. Appendix D — Sources

- Local install: `~/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04/` (manual, headers, client, models).
- Local manual pages: `visionSensorPropertiesDialog.htm`, `regularApi/simGetVisionSensorDepth.htm`, `regularApi/simGetVisionSensorDepthBuffer.htm`, `remoteApiOverview.htm`, `physicsEngineDifferences.html`, `dynamicsModule.html`, `commandLine.htm`.
- `programming/include/simLib/simConst.h` render-mode constants.
- Bundled client `pyproject.toml` (2.0.4, `cbor`).
- Upstream: CoppeliaSim manual (ZeroMQ API v1/v2), `coppeliasim-zmqremoteapi-client` PyPI/GitHub, `coppeliasim-python` PyPI.
- Repo: `roboarm/{sim,camera,perception,verification,scenarios,harness,intent,cli,evaluation,settings,types}.py`, `benchmarks/{live_evaluation,evaluation,smoke}.py`, `tests/`.
