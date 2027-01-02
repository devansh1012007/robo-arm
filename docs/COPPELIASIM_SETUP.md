# CoppeliaSim backend setup (optional)

RoboArm's default simulator is PyBullet (`src/backend/roboarm/sim.py`). The CoppeliaSim
backend is an **additive, optional** second backend: it drives a local
CoppeliaSim Edu 4.10.0 rev0 application over the ZeroMQ remote API and offers
the same simulator surface (`from_scenario`, `capture`, `execute`, `close`) to
the harness and evaluators. It is software-only simulation of a tabletop scene
and a simulated Panda arm. Nothing here controls a real robot, and no number
from this backend is a sensor-grade camera or real-robot measurement.

**What it is not.** It does not replace PyBullet and is never a required
import: the default test suite and CI run without it. Coppelia results are a
separate baseline, not a delta against PyBullet results; see
[`SIM_BACKEND_COMPARISON.md`](SIM_BACKEND_COMPARISON.md) and
[`adr/0001-additive-simulator-backend.md`](adr/0001-additive-simulator-backend.md).

## Verification status

| Verified on 2027-01-02 in this sandbox (Debian 13, x86_64, no root) | Not verified here |
| --- | --- |
| Version matrix below; offscreen `-h` launch; ZeroMQ connect and stepping; RGB, depth and coded-handle capture; engine switch between MuJoCo and Bullet; IK moves; grasp, carry and release; perspective camera calibration against the PyBullet camera matrices (scorecard row 6b); the backend module (`src/backend/roboarm/backends/coppelia/sim.py`, shim `src/backend/roboarm/coppelia_sim.py`): the opt-in live module, scripted evaluation through `sim_factory_for("coppeliasim")` under both engines, `simulator_version` read back as `4.10.0 rev0`, and a scene object count that is unchanged across episodes. | Other operating systems or builds; GUI start; `-H`; auto-run/quit flags; the ODE and Newton engines; POV-Ray and OpenGL3 renderers; model-in-the-loop runs on Coppelia (`harness.run_episode`, which the CLI's `--model` path and `roboarm.harness` wrap); the scripted CLI command under "Verify the backend" runs through the verified `sim_factory_for("coppeliasim")` evaluation seam. |

Treat everything in the right-hand column as unverified until you have run it
yourself. Labels: **[verified]** = exercised in this sandbox on 2027-01-02,
**[unverified]** = documented from the design spec, not exercised.

## Version matrix [verified]

| Component | Value | Notes |
| --- | --- | --- |
| CoppeliaSim application | CoppeliaSim Edu 4.10.0 rev0, `Ubuntu22_04` build | Installed at `~/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04`. `sim.getInt32Param(sim.intparam_program_version)` returned `41000`, which decodes as 4.10.0 (`ver // 10000`, `(ver % 10000) // 100`, `ver % 100`); `intparam_program_revision` is `0`. |
| Remote API | ZeroMQ remote API server add-on (`libsimZMQ.so`), default port `23000` | One application instance listens on 23000 (the add-on derives `23000 + process id` unless the named parameter `zmqRemoteApi.rpcPort` is set). Loopback only. |
| Python client | `coppeliasim-zmqremoteapi-client` 2.0.4 | Dependencies `pyzmq` and `cbor` (not `cbor2`); requires Python >= 3.8, exercised here on Python 3.12. |
| Physics engines | MuJoCo 3.2.6 (bundled `libsimMujoco`) and Bullet | Both carried a grasp through lift, transport and release. Raw engine values passed to the app: `4` = MuJoCo, `0` = Bullet, `1` = ODE, `3` = Newton. ODE and Newton were not exercised. |
| Default engine | MuJoCo | Selected through `ROBOARM_COPPELIA_ENGINE` (see "Select the engine"). |
| Display mode | Qt `offscreen` platform plus `-h` | `-H` (true headless) is unavailable in this build; no X server or Xvfb is needed. |
| Host | Debian 13 sandbox | CPU model not recorded. |

The PyBullet reference measurements in the comparison document come from the
same sandbox (pybullet 3.2.7, numpy 2.6.0, DIRECT mode).

## Install CoppeliaSim [unverified]

1. Download `CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04.tar.xz` from the official
   archive page, <https://www.coppeliarobotics.com/previousVersions>.
2. Unpack it:

   ```sh
   tar -xJf CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04.tar.xz
   ```

3. An optional symlink `~/CoppeliaSim` to the versioned directory keeps the
   commands below shorter; the examples use the versioned path.
4. Start the GUI once to accept the Edu licence, and check that `libsimZMQ.so`
   exists in the install directory. The verified install also ships
   `libsimMujoco`, `libsimBullet-2-78`, `libsimBullet-2-83`, `libsimODE` and
   `libsimNewton`; it does not ship `libcoppeliaSimHeadless.so`.

These steps were not exercised in this sandbox: the archive download returned
HTTP 520 from here on 2027-01-01, so the spike used the copy that was already
installed at the versioned path.

## Install the Python client

```sh
.venv/bin/pip install -r requirements-coppelia.txt  # includes requirements-common.txt (numpy); no PyBullet required
.venv/bin/python -c "from coppeliasim_zmqremoteapi_client import RemoteAPIClient"
```

Client 2.0.4 with `cbor` is what the backend's live tests ran with on Python
3.12. `requirements-coppelia.txt` ships with the backend (it arrived in the
backend pull request) and pins `coppeliasim-zmqremoteapi-client==2.0.4`;
`requirements.txt` is unchanged. The pin matters: the client declares `cbor`
as its dependency, not `cbor2`, and matches the 4.10 application. If `cbor2`
happens to be installed the client prefers it, but the verified combination
is `cbor`. Do not swap in the newer object-oriented `coppeliasim-python`
client against a 4.10 application.

## Start the application headlessly [verified]

From the install directory, with the offscreen Qt platform:

```sh
cd ~/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04
QT_QPA_PLATFORM=offscreen ./coppeliaSim.sh -h
```

Why this form:

- `-h` is emulated headless: no GUI windows are shown, but an OpenGL context
  is kept so vision sensors still render.
- `-H` (true headless) is unavailable in this build because it has no
  `libcoppeliaSimHeadless.so`.
- The default `xcb` Qt platform needs `libxkbcommon-x11`, which was not
  installable without root in this sandbox. The `offscreen` platform works
  without X11, so Xvfb is not required.
- Other command-line flags (auto-run, auto-quit) were not exercised here.

The application must stay alive for the whole session, so run it in a
dedicated terminal or as a dedicated background task. Background form
[unverified: derived from the verified foreground command; the sandbox launch
helper's Xvfb form was not used for the spike], which records the process id
so that only this process is ever stopped:

```sh
CS="${COPPELIASIM_DIR:-$HOME/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04}"
LOG=/tmp/coppelia-zmq.log
PIDFILE=/tmp/coppelia-zmq.pid
export QT_QPA_PLATFORM=offscreen
nohup "$CS/coppeliaSim.sh" -h >"$LOG" 2>&1 &
echo $! > $PIDFILE
```

Never attach the backend to a CoppeliaSim instance that holds a scene you
care about: the backend builds and removes scene objects in the running
application.

The offscreen application can stop answering the remote API after a long
run (its TCP port stays open; see the troubleshooting table). When that
happens, stop the process by the recorded id and relaunch it with the same
command, wait for the port, then rerun the interrupted command; nothing in
the repository needs to change.

### Headless Linux with Xvfb + software OpenGL (when Qt `offscreen` returns blank vision frames)

On minimal Linux containers where `QT_QPA_PLATFORM=offscreen` opens ZMQ port
`23000` but returns all-zero vision-sensor images (no offscreen GLX context),
install `xvfb` and Qt5 XCB/OpenGL runtime libraries (`libxkbcommon-x11-0`,
`libxcb-cursor0`, `libxcb-xinerama0`, `libxcb-icccm4`, `libxcb-image0`,
`libxcb-keysyms1`, `libxcb-render-util0`, `libxcb-shape0`, `libglu1-mesa`) and
run under `xvfb-run` with software OpenGL:

```sh
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1280x1024x24"   "$CS/coppeliaSim.sh" -h
```

**Operational notes (verified 2027-01-02):**
- **Stale Qt IPC lock after `kill -9`:** if a hung `coppeliaSim` process is
  force-killed and the next launch exits immediately with
  `CoppeliaSim: another instance is already running, exiting.`, remove stale
  Qt shared-memory lock files (`rm -f /tmp/qipc_*coppeliaSim*`) before
  restarting.
- **Restart between long campaigns:** during back-to-back 21-episode runs
  (`~473 s` Bullet + `~542 s` MuJoCo under software OpenGL), the ZMQ plugin
  can stop answering after ~10–15 minutes of continuous stepping. Restart the
  headless process cleanly between multi-track campaigns.

## Check the remote API port [verified]

The client connects only after the application has opened its port. A closed
port makes client 2.0.4 block forever on its first call, so check first:

```sh
PORT=23000
(echo > /dev/tcp/127.0.0.1/$PORT) && echo "remote API port $PORT open" || echo "port $PORT closed"
tail -20 /tmp/coppelia-zmq.log
```

The port opens only after the application has finished starting; repeat the
check until it reports open (a sandbox launch helper that is not committed waits up to 60 s). No
firewall rule is needed because everything stays on loopback, and the port
should not be exposed.

Then confirm the application version and the stepping API from Python. This
combines the connection steps the spike scripts used:

```python
import socket
import time

from coppeliasim_zmqremoteapi_client import RemoteAPIClient

s = socket.socket()
s.settimeout(2.0)
s.connect(("127.0.0.1", 23000))
s.close()

client = RemoteAPIClient()
client.socket.RCVTIMEO = 15_000  # ms; turn an infinite hang into a classified error
sim = client.require("sim")
ver = sim.getInt32Param(sim.intparam_program_version)
print(ver)  # 41000 on the verified build
sim.setStepping(True)
sim.startSimulation()
sim.step()
sim.stopSimulation()
while sim.getSimulationState() != sim.simulation_stopped:
    time.sleep(0.1)
```

Set the receive timeout (`RCVTIMEO`, in milliseconds) on every client: the
2.0.4 socket has none, so an application that dies mid-call would otherwise
hang the Python process until the TCP connection fails.

## Verify the backend [verified 2027-01-02: smoke check and live module]

With the application running and the port open:

```sh
.venv/bin/python -m benchmarks.coppelia_smoke
```

The smoke check connects, builds the default scene and performs one real RGB,
depth and coded-handle capture; it reports the image shapes, dtypes and the
decoded object handles. A TCP connect alone is not a health check: the
offscreen render path must work too.

One scripted episode through the CLI, and the opt-in live tests:

```sh
.venv/bin/python -m roboarm.cli --scenario four_object_clutter --seed 4 --variation-cm 2 --sim-backend coppeliasim
ROBOARM_COPPELIA_TEST=1 .venv/bin/python -m unittest tests.backend.test_coppelia_live -v
```

`--sim-backend` defaults to `pybullet`. The live tests are opt-in: they run
only when `ROBOARM_COPPELIA_TEST=1` is set and a running application passes
the capture health check; otherwise they skip. The default test suite never
needs a running application. The spec (§7.13) describes an OR rule (the module
auto-skips unless `ROBOARM_COPPELIA_TEST=1` is set or a reachable instance is
found) and a single `tests/backend/test_coppelia_sim.py`; the implementation plan
splits the tests into always-run `tests/backend/test_coppelia_sim.py` (fake client) and
opt-in `tests/backend/test_coppelia_live.py` with the AND rule above. Confirm the spec
is updated in that pull request.

## Select the engine [verified: settings covered by unit tests; both engines exercised live on 2027-01-02]

The engine is chosen per run through an environment variable that the wiring
(`src/backend/roboarm/settings.py`, `src/backend/roboarm/backends.py`) reads when a simulator is built:

| Variable | Values | Default |
| --- | --- | --- |
| `ROBOARM_COPPELIA_ENGINE` | `mujoco`, `bullet` (case-insensitive; normalised to lower-case) | `mujoco` |
| `ROBOARM_COPPELIA_HOST` | host name | `127.0.0.1` |
| `ROBOARM_COPPELIA_PORT` | TCP port | `23000` |
| `ROBOARM_COPPELIA_AUTO_LAUNCH` | `true`/`false` (`1`/`0`, `yes`/`no`, `on`/`off`) — spawn headless CoppeliaSim when loopback port is closed and stop only that spawned process on `close()` | `false` |
| `ROBOARM_COPPELIA_BIN` | Optional explicit path to `coppeliaSim.sh` or `coppeliaSim` used when `ROBOARM_COPPELIA_AUTO_LAUNCH=true` | empty (auto-discover on `PATH` / `/opt/CoppeliaSim*`) |
| `ROBOARM_COPPELIA_TEST` | `1` enables the live tests | unset |
| `ROBOARM_COPPELIA_PANDA_MODEL` | path to `FrankaEmikaPanda.ttm` | unset: `models/robots/non-mobile/FrankaEmikaPanda.ttm` under the application path |

Only MuJoCo and Bullet were exercised on 2027-01-02 and only those two are
accepted: `ode` and `newton` (ADR 0001 decision 4 lists them as available
engines) are not implemented by the backend, so the settings reject them with
`ROBOARM_COPPELIA_ENGINE must be one of ('mujoco', 'bullet'), got 'ode'`
before any run directory, manifest or episode is created. Widen
`settings.COPPELIA_ENGINES` in the same change that teaches the backend a
third engine. Example: the same scripted catalog under both engines.

```sh
ROBOARM_COPPELIA_ENGINE=mujoco .venv/bin/python -m benchmarks.evaluation --sim-backend coppeliasim
ROBOARM_COPPELIA_ENGINE=bullet .venv/bin/python -m benchmarks.evaluation --sim-backend coppeliasim
```

Under the hood the backend sets the engine while the simulation is stopped:
`sim.setInt32Param(sim.intparam_dynamic_engine, eng)` with
`eng = roboarm.coppelia_sim.ENGINES[name]`, where
`ENGINES = {"mujoco": 4, "bullet": 0}` (the raw integers are not exposed in
the remote `sim` namespace; `ode` is 1 and `newton` 3 in the application, but
the backend does not implement them). The name is matched case-insensitively
on both paths: `roboarm.settings` lower-cases `ROBOARM_COPPELIA_ENGINE`, and
`CoppeliaTableSim(engine=...)` accepts either case and keeps the lower-case
name, which it reports back as `physics_engine` (`"mujoco"` or `"bullet"`;
`TableSim` reports `"bullet"`, matching lower-case convention). Every report and manifest records the engine next to the simulator
and the remote API client version (`sim_backend`, `physics_engine`,
`remote_api_version`). `simulator_version` is the installed `pybullet`
version on the default path; on CoppeliaSim the static pre-connect metadata starts as `null`
and a constructed `CoppeliaTableSim` declares the application version it read
(`sim.getInt32Param(sim.intparam_program_version)` with
`intparam_program_revision`), for example `4.10.0 rev0`, which the harness
(`RunLogger.record_simulator`), the scripted evaluation report
(`benchmarks.evaluation.evaluate_matrix`) and the parity traces record into
their JSON (since PR #11; the report header prints it as `version=4.10.0 rev0`).

## Grasp and release order [verified live 2027-01-02]

The backend mirrors PyBullet's order (`src/backend/roboarm/sim.py`). Closing: the finger
targets go to 0.0 m and the simulation advances 0.5 s; a grasp is accepted
only when both pads contact a single scene object, which is then attached
through a force sensor parented to the hand (the object stays a dynamic
body and no velocity is ever zeroed). Opening: the finger targets go to
0.04 m and the simulation advances 0.5 s while the object is still
attached, and only then is the attachment removed (the object is re-parented
to the scene in place, the sensor is removed, `held` and
`_grasp_constraint` are cleared). The design spec's §7.7 lists the open
action as "remove the weld, ... open fingers"; the implementation note there
records that the landed backend follows PyBullet's order instead.

## Camera calibration [verified 2027-01-02, scorecard row 6b]

A later calibration spike (`scratch/spike/spike_06_camera.py`, recon note 07)
measured a perspective vision sensor against the PyBullet camera matrices that
`src/backend/roboarm/camera.py` builds. The spike script is not committed; the facts:

- **Perspective needs options 2.** `sim.createVisionSensor(0, ...)` (the first
  spike's form) creates an orthographic sensor: the third float parameter is
  read back as `visionfloatparam_ortho_size`. `createVisionSensor(2, ...)`
  creates a perspective sensor; `intParams` needs 6 and `floatParams` 11
  entries.
- **The perspective angle is the field of view of the larger resolution
  axis**, not the vertical one. A PyBullet vertical field of view `F` on
  320 x 240 needs `angle = 2*atan(tan(F/2)*4/3)`: 75.178 degrees for the
  60 degree workspace camera and 91.309 degrees for the 75 degree wrist
  camera. Passing the vertical value gives a wrong lens (a 56 degree vertical
  lens instead of 60 produced table-plane errors up to 20 mm).
- **Workspace pose**: position (0.45, 0, 1.45), quaternion xyzw (0, 1, 0, 0),
  the same rotation as Euler [0, pi, 0] or [pi, 0, pi]. RGB, depth and coded
  buffers all arrive bottom-up, so flip rows (`[::-1]`) on each.
- **Wrist pose**: parent the sensor to the hand once
  (`sim.setObjectParent(sensor, hand, False)`) with local position
  (0.05, 0, -0.105) and quaternion (0, 0, -0.7071, 0.7071), that is Euler
  [0, 0, -pi/2]. The optical axis then equals the hand +Z axis to 1e-15 and
  the sensor follows the hand without per-capture pose calls.
- **Two-sensor strategy**: two co-located sensors per view, one in normal
  render mode and one in coded mode 2, give identical RGB and depth frames
  and cost 7.2 ms per full RGB + depth + segmentation capture at 320 x 240
  (median 7.21 ms, p95 7.78 ms; 0.1-0.5 ms faster than switching one sensor's
  render mode every capture). Read depth right after handling the normal
  sensor: the depth buffer after a coded handle is not the normal depth (up
  to 21 mm off at object edges).
- **Calibration errors**: unprojecting the flipped depth with the formulas in
  `src/backend/roboarm/perception.py` gives a table-plane error of at most 0.001 mm over
  22 688 pixels and a cube-centre error of 0.07 cm for both cubes (tolerances
  3 mm and 1 cm). The numpy `lookAt` and `perspective` matrices equal the
  PyBullet matrices to 2.3e-7.
- **Captures need a running simulation**: `handleVisionSensor` while stopped
  returns without error and renders nothing. Guard captures with
  `sim.getSimulationState() & sim.simulation_advancing`.

## Troubleshooting

All rows except two come from behaviour observed in this sandbox; the rows on
the stepping counter and on plain `Exception` errors come from the client and
add-on source code. The rows on the joint force pin and on the angle-first
`floatParams` list are copied from the Phase-0 scorecard; their raw logs are
not part of the bundle.

| Symptom | Cause | Fix |
| --- | --- | --- |
| The Python client hangs forever on its first call | The remote API port is closed (application not started, still starting, or dead). Client 2.0.4 has no receive timeout. | Check the port with `(echo > /dev/tcp/127.0.0.1/23000)`, do a 2 s TCP connect before building the client, and set `client.socket.RCVTIMEO`. |
| Objects vanish after `stopSimulation` | Objects created while a simulation is running disappear when it stops. | Create the scene while stopped, then `startSimulation()`; rebuild after every stop. |
| Joint targets are ignored; one joint stays frozen with its force pinned at −120 N·m [scorecard only] | The native Panda model's child script `/Franka/Script` overrides external joint targets. | Remove it right after loading the model: `sim.removeObjects([sim.getObject("/Franka/Script")])`. Position control then tracks the target with the default gains. |
| `sim.setObjectParent` fails with `Exception: 354: ... one of the function's argument type is not correct.` | The native `FrankaEmikaPanda.ttm` has seven revolute joints and no hand shape or fingers, so a lookup for a "hand" object returns nothing. | Attach at the flange force sensor `/Franka/connection` and build the gripper in code. |
| Depth is one value everywhere | [scorecard only] `createVisionSensor` takes `floatParams` in the order `[near, far, perspective_angle, ...]`; an angle-first list silently swaps the clipping planes, and the clipping setters have no effect afterwards. | Create the sensor with the verified order and options `2` (perspective), for example `sim.createVisionSensor(2, [320, 240, 0, 0, 0, 0], [0.05, 2.0, math.radians(75.178), 0, 0, 0, 0, 0, 0, 0, 0], None)` for a 60 degree vertical field of view on 320 x 240 (see "Camera calibration"), and read metres with `sim.getVisionSensorDepth(h, 1)`; without the `1` the values are normalized to 0..1. |
| The image does not scale with distance, or the cube covers the same pixels from any height | The sensor was created with options `0`, which is orthographic; the third float parameter is then the orthographic view size, not an angle. | Create the sensor with options `2` (perspective) and the larger-axis angle from "Camera calibration". |
| Depth differs by up to 21 mm at object edges, or the image decodes to handle ids | The depth or RGB was read after a coded-render handle; the buffer then still holds the coded render. | Handle the sensor in normal mode (render mode 0) immediately before reading RGB and depth, every capture; with two co-located sensors read the normal sensor's depth first. |
| Captures return stale, identical frames and no error | `handleVisionSensor` while the simulation is stopped renders nothing and returns without error. | Start the simulation first and guard captures with `sim.getSimulationState() & sim.simulation_advancing`. |
| Depth or image buffers do not change between reads | The sensor was not rendered explicitly before the read. | Call `sim.setExplicitHandling(h, 1)` once, then `sim.handleVisionSensor(h)` before every read. |
| Images are upside down | Buffers are returned bottom-up: row 0 is the bottom row. With sensor Euler angles `[pi, 0, 0]`, image right is sensor -X and image up is sensor +Y. | Flip rows (`[::-1]`) for RGB, depth and segmentation alike so the channels stay pixel-aligned. Background depth equals the far clip (2.0 with the verified sensor). |
| The coded image decodes to the same handles as the colour image, or `handleVisionSensor` reports an empty handle packet | OpenGL3 coded render modes 9 (`oglimg`) and 10 (`codedimg`) did not render in offscreen mode. | Use legacy colour-coded render mode 2: `sim.setObjectInt32Parameter(h, sim.visionintparam_render_mode, 2)`, then decode each pixel as `r + g*256 + b*65536`. Background decodes to 16777215, which equals RoboArm's `BACKGROUND_SEGMENTATION_ID`. |
| A parameter read returns a pair such as `(1, 2.0)` instead of a number | `getObjectFloatParameter` and `getObjectInt32Parameter` return `(flag, value)`. | Take the last element, for example `sim.getObjectFloatParameter(h, sim.visionfloatparam_far_clipping)[-1]`. |
| Changing the engine has no effect | The engine parameter is set while the simulation runs, or the value is wrong. | Set `sim.setInt32Param(sim.intparam_dynamic_engine, eng)` while stopped and confirm with `sim.getInt32Param(sim.intparam_dynamic_engine)` (`4` = MuJoCo, `0` = Bullet). |
| `sim.step()` returns at once and simulation time does not advance | Stepping is not enabled or the simulation is stopped or paused; `sim.step()` is a no-op then. | Call `sim.setStepping(True)` before `sim.startSimulation()`, and pair it with `sim.setStepping(False)` later because the setting is a per-client counter. |
| The version integer is `41000`, not `40100` | The measured value on this build is `41000`; the research digest derived `40100` from the header macro and did not observe it. | Decode `41000` as 4.10.0 and `intparam_program_revision` `0` as revision 0. |
| Episodes are slow | Each `sim.step()` is a remote call: about 6.5 ms in an empty scene and 11-13 ms with the robot and a dynamic scene (measured 2027-01-02: 80-90 steps/s). The arm also needs more simulation than PyBullet: the first move from the home pose takes 1.50 s against 0.75 s, and a lateral move while holding an object is executed as an in-place lift plus the transport (1.50-3.0 s against 0.75 s). Measured 2027-01-02 on master `360d394`: a six-action episode takes about 17 s of wall time as a replay (14-21 s) and about 20 s with perception in the scripted catalog, against 0.40 s on PyBullet. | Expected; nothing is broken. Batch reads where possible and keep the application local. |
| The port stays open but the API stops answering after a long run | Observed on 2027-01-02 after 5-15 minutes of continuous stepping (three times in the first run; once after 33 replays in the re-run): `sim.step()` fails with `the app at 127.0.0.1:23000 did not answer (Again: Resource temporarily unavailable)`. The TCP listener stays up, so a port probe still passes. | Probe the API, not just the port, before each long run; restart the application (stop it by the recorded id, relaunch, wait for the port) and run the interrupted command again. Restarting before each catalog-length run avoided the problem in the re-run. The scripted evaluators write nothing for an episode that fails this way. |
| Remote errors arrive as plain `Exception` with server text, for example `Object does not exist. (in function 'sim.getObject')` | The client raises the Lua error string unchanged. | Treat it as a simulator error; check that every handle was created while stopped and still exists. |
| The GUI cannot start for lack of `libxkbcommon-x11` | The default `xcb` Qt platform needs that library, which was not installable without root in this sandbox. | Use `QT_QPA_PLATFORM=offscreen ./coppeliaSim.sh -h`. |
| `-H` is rejected | No `libcoppeliaSimHeadless.so` in this build. | Use `-h` with the offscreen platform. |
| Client raises errors or refuses calls after an upgrade | client and add-on versions differ | pin `coppeliasim-zmqremoteapi-client==2.0.4` for the 4.10 application |
| Handles or objects accumulate across episodes | Measured on 2027-01-02: the scene object count is the same before and after every episode and after a close while still holding an object (the live module's leak test). A teardown that fails keeps its handles registered, so a repeated `close()` or `reset()` removes them. | If the count drifts, run `ROBOARM_COPPELIA_TEST=1 .venv/bin/python -m unittest tests.backend.test_coppelia_live -v` and check `/tmp/coppelia-zmq.log`. |

## Licensing

- **CoppeliaSim Edu is for education and non-commercial use.** The project's
  locked decision (2027-01-01) is that Edu local research is acceptable: use
  the installed Edu 4.10 for local evaluation only. Revisit a Pro licence
  before any commercial or redistributed use.
- **Commit nothing binary from CoppeliaSim:** no application binaries, and no
  Edu-authored binary `.ttt` scenes or models. The backend builds its scene in
  code at run time.
- **No public CI job** runs CoppeliaSim; its tests are local and opt-in.
- **Core licence:** the documentation manifest asks for a note on the
  CoppeliaSim core's GPL licensing. The licence text was not among the sources
  verified for this page, so confirm it on the official site before relying on
  it.
- **Franka asset attribution:** the simulated arm is Franka Emika's Panda. The
  PyBullet backend loads `franka_panda/panda.urdf` from the pip-installed
  `pybullet_data`; the Coppelia backend loads
  `models/robots/non-mobile/FrankaEmikaPanda.ttm` from the local CoppeliaSim
  install at run time. RoboArm commits and redistributes neither asset. Keep
  Franka Emika's attribution with any screenshot or exported model, and check
  the upstream asset terms before redistributing anything derived from them.

## Uninstall and cleanup

- **Stop only what you launched.** Stop the background process by the id you
  recorded, never by process name, so a user-started CoppeliaSim is never
  killed:

  ```sh
  pid=$(cat /tmp/coppelia-zmq.pid)
  kill "$pid"
  ```

- **Backend state:** the backend removes the objects it created when an
  episode closes and leaves nothing in the repository. Run outputs go under
  the git-ignored `artifacts/` directory.
- **Python client:** delete the virtual environment directory and recreate it
  with the default commands, which do not include the Coppelia client:

  ```sh
  python3.12 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```

- **Application:** delete the CoppeliaSim directory when you no longer need
  it. The RoboArm repository keeps no reference to it.
