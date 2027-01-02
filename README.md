# RoboArm simulated workspace

RoboArm is a software-only, closed-loop manipulation harness. A PyBullet 3D scene is the workspace: the standard Franka Panda arm, a rigid tabletop, and dynamic objects live in the same physics world. Each turn captures the fixed workspace camera plus an auxiliary virtual RGB-D camera mounted beside the gripper at the hand plane, looking along the approach axis (robosuite Panda eye-in-hand geometry, transplanted into the ee_link frame). The wrist view follows the end-effector pose and is intended to show close interaction when the arm blocks the workspace camera. Both views are captured as RGB, metric depth, and segmentation IDs and saved in benchmark artifacts; the model receives both RGB images, object estimates fused from the fixed and wrist views (a healthy fixed-view estimate wins; otherwise the estimate with more valid pixels wins), and the auxiliary camera's pose/size metadata.

There is no real robot or live-camera control path in this project.

## Project overview

**Project:** RoboArm simulated workspace. **Team:** Archit Gore and Devansh Gaur (see Team below).

**The problem:** judging whether a language-directed robot policy actually picks up the right object and places it at the right spot needs a repeatable, measurable workspace — not a one-off video of a real arm, where every run differs and success is eyeballed.

**How RoboArm solves it:** RoboArm is a deterministic PyBullet tabletop simulation (Franka Panda arm, rigid objects, fixed plus wrist cameras) wrapped in a closed-loop harness. Each turn the model (or the built-in scripted baseline) sees RGB/depth/segmentation frames and a structured sensor summary, issues one bounded action, and the simulator executes it with real contact physics. Completion claims are never taken at face value: they are verified against simulator state (released, on the table, stationary, within tolerance of the goal), so every episode ends in a measured success/failure with replayable artifacts.

### Main features

- Deterministic scripted pick/place baseline plus an opt-in image-conditioned model loop (`--model`), both behind the same `roboarm.harness.run_episode` interface.
- Virtual fixed and gripper-mounted RGB-D cameras with depth-based object localization and an opt-in perception-v2 tracker.
- Seven native scenarios (sorting, clutter, occlusion, edge, dense-cluster, height variety) with seeded variation, evaluated per-scenario with honest failure denominators.
- Cross-backend parity traces: the PyBullet baseline is frozen as fixtures and replayed verbatim on PyBullet or the optional CoppeliaSim backend.
- Redacted run artifacts per episode (manifest, summary, event timeline, images, chat history) with measured/commanded/inferred provenance tags.

### Technologies used

Python 3.12, PyBullet (physics + TinyRenderer software rendering), NumPy. Optional: the CoppeliaSim ZeroMQ remote API backend and perception-v2 detector weights (separate requirement files, never needed for the default suite). Optional live inference uses the OpenCode Go image-capable `muse-ember-1.1` model over HTTPS; the offline scripted baseline needs no credentials.

### Architecture

```mermaid
flowchart LR
  User --> CLI
  CLI --> Harness
  Harness --> Sim[PyBullet TableSim]
  Harness --> Camera[Virtual cameras]
  Camera --> Perception
  Perception --> Harness
  Harness --> Intent[Model intent / API]
  Intent --> Harness
  Harness --> Verify[Placement verification]
  Benchmarks --> Harness
```

- `src/backend/roboarm/cli.py` — thin user-facing CLI; delegates `--model` runs to the harness and runs the scripted baseline offline otherwise.
- `src/backend/roboarm/harness.py` — the shared episode loop: capture, perceive, ask, act, verify, log.
- `src/backend/roboarm/sim.py` — the PyBullet workspace (arm, table, objects, bounded IK motion, gripper/contact grasp). `src/backend/roboarm/coppelia_sim.py` is an alternative backend behind the same interface.
- `src/backend/roboarm/camera.py` + `perception.py`/`perception_v2.py` — RGB/depth/segmentation rendering and object estimates in workspace coordinates.
- `src/backend/roboarm/intent.py` — builds the model request (images + sensor summary + recent history) and validates the returned action against workspace bounds.
- `src/backend/roboarm/verification.py` — checks completion claims against measured simulator state.
- `src/backend/benchmarks/` — native evaluation runners and external-benchmark adapters that all delegate to `run_episode`.
- `src/frontend/robo_arm_frontend.html` — the standalone static landing page (self-contained HTML; it is not served by the Docker backend service below).

There is no web server and no address to open: RoboArm is a command-line simulation. Runs print their outcome to the terminal and, for `--model` runs, write artifacts under `artifacts/runs/` (including per-turn PNG screenshots under `images/`; those runtime artifacts are git-ignored and are not committed screenshots). The optional `--gui` flag opens a local PyBullet window instead of headless rendering. Settings come from the environment or a local `.env` copied from `.env.example` (see Setup below); never commit a real `.env`.

### Team

- Archit Gore — project lead and maintainer (repository owner, `.github/CODEOWNERS`); core simulation, camera/perception, harness, verification, benchmarks, and tests.
- Devansh Gaur — contributor to the repository history.

## Setup and run

### Run with Docker

The whole project starts from the repository root with this single command:

```bash
docker compose -f docker/docker-compose.yml up --build
```

This builds `docker/backend.Dockerfile` and runs the deterministic offline scripted scenario (`four_object_clutter`, seed 4) inside the container, printing its outcome and then exiting. There is no server and no port to open.

### Local development without Docker

Use Python 3.12 (PyBullet 3.2.7 publishes no cp312 wheel, so pip builds it from sdist on install, which needs a working C++ build toolchain — see the note in `.github/workflows/ci.yml`). The editable install (`pip install -e .`, via `pyproject.toml`) puts the `src/backend/` packages (`roboarm`, `benchmarks`) on the import path; runtime dependencies stay pinned in `requirements.txt`:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt  # PyBullet backend (includes requirements-common.txt)
# Or, for CoppeliaSim only without installing PyBullet:
# .venv/bin/pip install -r requirements-coppelia.txt
.venv/bin/pip install -e .
cp .env.example .env
# Put your OpenCode Go credential in .env as OPENAI_API_KEY
.venv/bin/python -m roboarm.cli --scenario four_object_clutter --seed 4 --variation-cm 2
.venv/bin/python -m roboarm.cli --evaluate-catalog --seed 4 --variation-cm 2
# Model inference is explicit for the CLI: the two commands above are offline/scripted; only an explicit --model runs a live model:
.venv/bin/python -m roboarm.cli --model --gui "pick up the blue cube and place it near x=54 cm, y=8 cm"
# The standalone harness module has no offline mode: it always runs a live model episode (its --model defaults to the configured MODEL, so omitting the flag does not make it offline). It may consume paid OpenCode Go allowance if OPENAI_API_KEY is configured:
.venv/bin/python -m roboarm.harness "pick up the blue cube and place it near x=54 cm, y=8 cm"
```

Remove `--gui` for headless PyBullet DIRECT rendering. PyBullet is the default simulator everywhere; `--sim-backend {pybullet,coppeliasim}` (on `roboarm.cli`, `roboarm.harness`, `benchmarks.evaluation`, and `benchmarks.live_evaluation`) selects the additive, optional CoppeliaSim backend instead, and `ROBOARM_SIM_BACKEND` in the environment or `.env` sets the default when the flag is omitted (the flag wins; `ROBOARM_COPPELIA_HOST`/`ROBOARM_COPPELIA_PORT`/`ROBOARM_COPPELIA_ENGINE` configure that backend, see `.env.example`; the engine is one of `mujoco` or `bullet`, matched case-insensitively). Every run manifest, summary, and evaluation report records the simulator backend, the physics engine, and the installed remote API client version, plus `simulator_version` where one is known: the installed `pybullet` version on the default path; the application version a constructed CoppeliaSim backend reads (for example `4.10.0 rev0`) on CoppeliaSim, written into the harness manifest, the scripted evaluation report and the parity traces alike (PR #11), while the static `simulator_metadata("coppeliasim")` alone stays `null` because it contacts no application. CoppeliaSim results are a separate baseline and are not comparable with the PyBullet numbers below. Without `--model`, the CLI runs a deterministic scripted pick/place baseline for the selected scene. `--evaluate-catalog` runs all seven native scenarios and reports each task separately. With `--model`, the default image-capable `muse-ember-1.1` receives the current RGB frames (the fixed workspace camera first, then any gripper-mounted auxiliary views), a JSON sensor summary, and up to six recent action/result summaries. A model returns a single bounded move, a gripper open/close, or a completion claim, or a batch of 1–5 moves/gripper actions executed in order without another model call or image between batch actions. Completion claims are always single-action, and after a rejected action the model's next response is forced to exactly one action (recovery mode). The harness captures a fresh frame at the start of each turn, so a batch runs to completion before the model sees a new image. A completion claim is checked against simulator state (Bullet on the default backend) for release, target distance, table support, and low object velocity before the run is accepted.

The CLI uses image-capable `muse-ember-1.1` at `https://opencode.ai/inference/go/openai/v1`. It may consume paid OpenCode Go allowance. The live benchmark runner excludes text-only models and can add Muse with `--include-muse`. Requests use the `OPENAI_API_KEY` credential, a stable `x-opencode-session` per process, and the `roboarm-demo/1.0` client identifier. Temperature and reasoning effort remain unset. Each attempt has an escalating timeout — 29.202 s, then 44.651 s, then 87.441 s (urllib applies timeouts per socket operation, not as a total deadline) — derived from measured full-response latencies (attempt 1 = 1.5 × p75, retry 1 = p95, retry 2 = 1.5 × max; see `src/backend/roboarm/settings.py` for the probe basis), with up to two retries (three attempts in total) for network errors, rate limits, or selected server errors, and jittered exponential backoff (1-second base doubling to an 8-second cap), so the worst case is about 164.294 seconds per turn (29.202 s + 44.651 s + 87.441 s + 1 s + 2 s backoff ceilings). Tune it with `ROBOARM_MODEL_TIMEOUT_SECONDS` (a scalar applied uniformly to every attempt), `ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS` (a comma-separated per-attempt sequence, which takes precedence over the scalar), `ROBOARM_MODEL_MAX_ATTEMPTS`, `ROBOARM_MODEL_BACKOFF_BASE_SECONDS`, and `ROBOARM_MODEL_BACKOFF_MAX_SECONDS` in the environment or `.env` (see `src/backend/roboarm/settings.py`); attempt details are saved in benchmark artifacts. Per-turn output reports perception, inference, simulation, and total time.

Run the full live model matrix with `.venv/bin/python -m benchmarks.live_evaluation --include-muse`; it evaluates all seven scenarios over three paired seeds and saves per-episode diagnostics under `artifacts/live-evaluation/`. Catalog-discovered enrollment is capped by `--max-models` (default 3), so a larger default enrollment exits 2 before running unless `--yes` acknowledges the printed estimate, `--max-models` is raised, or models are named explicitly with `--model`. See [model evaluation](docs/MODEL_EVALUATION.md) and [prior art learnings](docs/PRIOR_ART_LEARNINGS.md).

`roboarm.harness.run_episode` is the shared model/simulator episode interface. The standalone harness module, CLI, and benchmark adapters all delegate to it; model ID and modality defaults live in `src/backend/roboarm/settings.py`.

### CoppeliaSim backend (optional)

`src/backend/roboarm/coppelia_sim.py` adds a second, duck-typed simulator backend (`CoppeliaTableSim`) that
mirrors the PyBullet `TableSim` surface (same workspace, `execute` semantics and detail
strings, RGB + metric depth + segmentation frames, `read_state()`). It stays out of the default
path and out of CI. To try it locally without installing PyBullet: install the standalone CoppeliaSim
requirements (which include `requirements-common.txt` / `numpy`) with
`.venv/bin/pip install -r requirements-coppelia.txt`, start CoppeliaSim Edu 4.10.0 rev0 with its
ZMQ remote API add-on (see the [setup guide](docs/COPPELIASIM_SETUP.md)), then run
`.venv/bin/python -m benchmarks.coppelia_smoke`, select the backend with `--sim-backend
coppeliasim` (`ROBOARM_COPPELIA_ENGINE=mujoco|bullet` picks the physics engine), or run the
opt-in live tests with `ROBOARM_COPPELIA_TEST=1 .venv/bin/python -m unittest tests.backend.test_coppelia_live`.

It differs from PyBullet in motion path, not in outcomes. The native Panda model is placed so its joints sit where the URDF puts them; every IK round solves from several seeds and keeps the solution that converged, stays clear of the joint limits and moves the arm least (the widest limit margin while an object is held); the arm settles at home to within 0.02 rad; and while an object is held a lateral move that also raises it lifts it in place first (a joint-space path from a grasp pose can drag the object along the table), whereas a straight-up lift is a single move like on PyBullet. The task oracle, the 2 cm / 10 degree move gates and every detail string are unchanged, and `read_state()` reports the end-effector orientation in PyBullet's EE-link convention on both backends at every pose reached through the IK (not at the home pose, whose wrist angle differs between the two models). The measured differences, including the simulation-time cost of the lift-first transport, are in "Known differences" in the [comparison record](docs/SIM_BACKEND_COMPARISON.md).

## Run logs and artifacts

Every `--model` CLI run (headless or `--gui`) automatically writes a timestamped run directory and prints its path (`run_artifacts=...`) at start and end:

```sh
.venv/bin/python -m roboarm.cli --model --gui "pick up the blue block and place it in the center of your workspace limits on the ground"
# Override the directory, or turn logging off entirely:
.venv/bin/python -m roboarm.cli --model --artifact-dir artifacts/runs/my-run "pick up the blue block"
.venv/bin/python -m roboarm.cli --model --no-run-logging "pick up the blue block"
```

Layout (`artifacts/runs/<timestamp>-<task-slug>-<rand6>/` by default):

```
manifest.json   settings snapshot: verbatim task prompt, model id + modalities,
                structured output, scenario/seed/variation, git revision, start time,
                python/pybullet versions, `diagnostics_schema_version`
                (diagnostic-schema version, see below), the timeout-policy
                snapshot source (resolved at episode start; each per-turn trace
                repeats the values), and per-variable env-vs-default
                provenance for the request policy
summary.json    final outcome (verified success + distance, max-turns failure, or
                terminal error type/message), turn/request/action/retry counts, timings,
                and a `cost` rollup (attempts by outcome, attempts_without_usage,
                prompt/completion/total tokens and opencode.allowance summed where
                present, backoff total when attempt records carry it)
console.log     harness stdout for the episode (turn/action/timing lines), teed live
                when logging is enabled (Python stdout only; stderr/native output
                is not captured, and user callbacks' prints are included)
summary.md      the same summary in human/agent-readable form, incl. a Cost and usage
                section -- start here. `[REDACTED]` in recorded usage sub-fields means
                logger-redacted by the sanitizer, not provider-redacted
events.jsonl    append-only per-turn timeline (flushed+fsynced per event, best-effort,
                so even a crashed or timed-out run -- or a power loss -- leaves a
                readable log; directory-entry and other-artifact durability are not
                guaranteed): observation -> model_request
                (attempts, latency, raw response, parsed actions; reasoning payloads
                replaced by sha256/length refs to the chat file, chat_request image
                parts joined to their saved PNG path/view) -> action_result /
                action_image (post-gripper PNGs when recorded) / rejection
                (with the exact feedback string fed back to the model) /
                verification -> episode_end
images/         per-turn RGB PNGs for the workspace and wrist cameras
                (turn-NNN-<stage>-frameNNNN-<view>.png) and, when recorded via
                `record_action_image`, post-action PNGs per batch step
                (turn-NNN-batchK-post_action-<view>.png); sensors/ holds matching
                RGB/depth/segmentation .npz arrays
chat/           exact per-call chat history (turn-NNN-callK-frameNNNN.json, linked
                from each model_request event via chat_file): system prompt and
                user text verbatim as sent, image parts as sha256 references to
                the saved PNGs (never base64), the structured recent_turns array,
                the full provider response message stored verbatim once here (all
                fields, incl. reasoning_content/tool_calls when present;
                reasoning_present/reasoning_format/reasoning_readable metadata --
                readable when any present reasoning value has a human-text
                field), finish_reason/usage, and parsed actions
```

Observation events carry the per-object payloads verbatim, so perception fields such as `visible_px`/`source_frame`/bbox/occluded fraction (when provided) appear unchanged in `events.jsonl` and in the chat `sensor_summary`. Events may also carry a `diagnostic_ground_truth` section (labelled `not_model_visible`): simulator truth for offline diagnosis -- commanded vs achieved end-effector pose (workspace cm, height above table), fingertip heights, true object poses vs perceived estimates, and held/contact state at gripper close. It is never included in the model prompt or sensor summary. Credential-like keys (substring-matched: `api_key`, `token`, `secret`, `auth`, `session`, `cookie`, `password`, `credential`, …), environment credential values, bearer tokens, credential URL query parameters, free-text credential assignments (`key=value`/`key: value`, including JSON-in-string and header forms), `Authorization` scheme/raw values (including multi-parameter `Digest` values), and credential URL userinfo passwords, `sig` parameters, and credential path segments are redacted before anything is written. Numeric token-usage counts and their detail breakdowns (`*_tokens_details`, `opencode.tokens`) are kept counts-only (numeric/`None` leaves preserved; secret-shaped keys and non-numeric leaves inside them redacted), while other credential-like values under token-shaped keys stay wholesale-redacted. Scripted (non-`--model`) runs are not logged; they have no model loop and already report through the evaluation path (`--artifact-dir` is ignored, with a warning, for `--evaluate-catalog`). Benchmark runs keep their existing `artifacts/live-evaluation/` format.

Provenance: every event, chat artifact, `summary.json`, and `diagnostic_ground_truth` payload carries a `provenance` mapping (dotted field path -> tag, empty when nothing is taggable) plus `provenance_schema_version: 1` (version-only stamp in `manifest.json`); fields are tagged only when they carry a value (`None`/empty fields are untagged) -- `measured` (simulator physics/sensor truth read by the harness, incl. oracle verification and the GT payload except its `commanded` section), `commanded` (model-issued actions: `action`, `parsed_actions`, and the GT `commanded` section copy), or `inferred` (perceived object estimates and values computed from them, e.g. `grasp_z_cm` from `height_cm`, shadow rehearsal/critic verdicts); older artifacts lack the keys and remain readable untagged.
`estimate_as_fact` warning events flag only the narrow cases where a commanded/inferred value is presented as verified fact: a `done` claim contradicted by the physics oracle (claimed goal stays `commanded`, verdict/distance stay `measured`), or a perceived `height_cm`/`width_cm` recorded with neither `confidence` nor a source locator (`source_frame`/`detector`/`source`) -- legitimate inferred use such as descending to `grasp_z_cm` is tagged `inferred`, not flagged.

Diagnostic `diagnostic_ground_truth` follows the schema notes in `src/backend/roboarm/run_logging/diagnostics.py`; the downstream-facing parts of that schema: `finger_joint_origins` are the finger link 9/10 joint origins (never read grasp depth from them -- finger geometry extends several cm below), while `fingertips` are the true fingertip tips (lowest AABB corner of each finger link; `tip_z_above_table_cm` is its height above the table). The headline `tip_clearance_cm` is footprint-gated -- `null` with a `tip_clearance_note` when no object footprint contains or nearly contains the tip corner -- while `tip_clearance_vs_objects_cm` is ungated arithmetic against every object's top, so far-object entries are not beneath-tip clearance. Runs written before PR #73 recorded the joint origins alone under `fingertips`: a `fingertips` section with no sibling `finger_joint_origins` is an origin, not a tip (current runs always carry both, which is also how older artifacts remain readable). Each `manifest.json` records `diagnostics_schema_version` (`1` for this schema; absent in older runs -- the key-presence rule above applies there).

Two representation/cost notes for artifact readers: AABB vectors are intentionally uneven -- workspace `min/max_workspace_cm` are 2-element `[x, y]` with z split out as `*_z_above_table_cm` scalars (matching every `workspace_cm`), while `size_cm` (and the world-m min/max) are 3-element. Recording a post-action image costs one fresh `sim.capture()` (primary + wrist renders, ≈61 ms per gripper action measured on a real TableSim at PR #73 review, load-dependent; PNGs only, no `.npz` sensor arrays) for every gripper action when logging is enabled -- linear in gripper-action count, charged to `recording_s` (see the summary timing notes; the multiplier is the number of post-action captures — one `action_image` event per gripper capture in `events.jsonl` — while `counts.post_action_images` in `summary.json` counts saved PNGs, typically 2 per capture for primary + wrist, so do not multiply the ≈61 ms by that count), and zero with `--no-run-logging`/`NULL_LOGGER`.

An overridden `--artifact-dir` must be new or empty: logging refuses a non-empty directory (warning printed, episode continues unlogged) so two runs can never silently mix in one `events.jsonl`. The generated default directory is unique per run.

Logging lives in its own domain-independent package, `src/backend/roboarm/run_logging/` (no sim/perception/intent/harness imports; named to avoid clashing with stdlib `logging`). Running scripts import only its facade and issue coarse commands -- `from roboarm.run_logging import create_run_logger, NULL_LOGGER, default_run_dir`, then `logger.log_observation(...)`, `logger.log_model_call(...)`, `logger.log_action_result(...)`, `logger.record_action_image(turn, batch_index, frame)` (post-action PNGs, returns refs and never raises), `logger.log_rejection(...)`, `logger.log_verification(...)`, `logger.finish(...)`. `NULL_LOGGER` is a no-op with the identical surface, so disabled logging costs nothing and captures no diagnostic ground truth. Internally the package splits into `session` (layout/manifest/summary/events), `sanitize` (secret redaction), `media` (PNG/.npz/sha256), `chat_history` (exact chat artifacts), `diagnostics` (labelling caller-supplied GT payloads `not_model_visible`), and `provenance` (measured/commanded/inferred field tags + `estimate_as_fact` detection).

## Simulation and sensor contract

- `src/backend/roboarm/backends/pybullet/sim.py` (re-exported via `src/backend/roboarm/sim.py`) loads `franka_panda/panda.urdf` from the installed `pybullet_data` package, creates the tabletop and rigid objects, steps the PyBullet physics engine, and exposes bounded joint-space IK motion and gripper control.
- `TableSim.read_state()` returns a backend-neutral `SimState` snapshot (joint and finger positions, end-effector pose, per-object pose/velocity/held flag, step count, and simulated time) as JSON-plain tuples of floats, defined in `src/backend/roboarm/state.py`, so callers such as the planned web GUI never need to reach into PyBullet directly. `CoppeliaTableSim.read_state()` fills the same `SimState`, with `ee_quaternion_xyzw` in the same PyBullet EE-link convention at every pose reached through the IK (`src/backend/roboarm/state.py`); `joint_positions_rad` and the home-pose orientation are the native model's.
- `src/backend/roboarm/backends/` separates the two simulator backends into independent subpackages (`src/backend/roboarm/backends/pybullet/` and `src/backend/roboarm/backends/coppelia/`, sharing only pure-stdlib types in `src/backend/roboarm/backends/common.py`, with thin backward-compatible re-export shims at `src/backend/roboarm/sim.py`, `src/backend/roboarm/camera.py`, and `src/backend/roboarm/coppelia_sim.py`): `sim_factory_for("pybullet")` is the late-bound default factory (built through `TableSim.from_scenario` at call time) and `sim_factory_for("coppeliasim")` imports the optional `src/backend/roboarm/backends/coppelia/` backend lazily, only when selected, so neither it nor its ZeroMQ client is a default dependency. `roboarm.harness.run_episode`, `evaluate_scenario`, `run_catalog`, and `evaluate_matrix` accept `sim_backend=` (a name from `roboarm.settings.SIM_BACKENDS`; `None` resolves `ROBOARM_SIM_BACKEND`, PyBullet by default) next to an explicit `sim_factory` callable, which always wins and bypasses `ROBOARM_SIM_BACKEND`; `benchmarks.live_evaluation.run_live_matrix` takes `sim_backend=` and an `episode_runner` callable instead.
- `src/backend/roboarm/backends/pybullet/camera.py` (re-exported via `src/backend/roboarm/camera.py`) is a separate virtual sensor module. It renders the actual current world state with PyBullet TinyRenderer. `CameraFrame` includes RGB `uint8[H,W,3]`, camera-Z depth in metres `float32[H,W]`, segmentation IDs `int32[H,W]`, frame time/ID, near/far planes, view/projection matrices, and camera pose.
- `src/backend/roboarm/perception.py` groups renderer segmentation IDs, classifies the saturated object materials, and unprojects depth pixels with the camera matrices into workspace coordinates and object height.
- `CameraInfo.segmentation_scheme` tells `src/backend/roboarm/perception.py` how to read `segmentation_ids`. The default `pybullet_body_link` keeps the PyBullet TinyRenderer behaviour: the id is the low 24 bits of the body ID and an instance counts as a scene object only when its rendered RGB median closely matches one of the calibrated material colours. `coded_handle` is for simulators whose renderer paints coded instance handles instead: identity comes from the mask id and the colour name from `CameraInfo.instance_colors` (an id-to-scene-colour map, checked when the `CameraInfo` is built: a duplicate id or a name outside the calibrated scene colours raises `ValueError`; ids missing from the map, such as the robot, table, and floor, are skipped). Any other scheme raises `ValueError`.
- **Perception v2 (opt-in, default unchanged):** `src/backend/roboarm/perception_v2.py` implements the tracker-owned `PerceptionSession` from `docs/PERCEPTION_V2_DESIGN.md` behind pluggable detector providers (`oracle` = labelled renderer-segmentation tier, `fake`/`recorded` = deterministic test tiers, `groundingdino_box` = optional open-vocab detector (Grounding DINO boxes with depth-trimmed box masks), `sam2` = optional SAM 2.1 mask provider in `src/backend/roboarm/perception_sam2.py`; `sam3`/`owl_yolo` are reserved tiers). Select with `--perception-mode` on `roboarm.cli` or `ROBOARM_PERCEPTION_MODE` in the environment/`.env`; the default stays `oracle` through P1, so scripted baselines, parity fixtures (explicitly oracle-pinned), and the v1 sensor summary are unchanged. In v2 modes the model receives a receipt instead: persistent `S#` ids drawn on annotated images plus per-object label/score, `bottom_cm`/`thickness_cm`, uncertainties and visibility (occluded/stale objects are never graspable or claimable), and `grasp_z_cm` only when the §7.1 geometry eligibility rule passes. Simulator body ids never enter the v2 model payload; `done` claims resolve `S#`→body scoring-side only. Enable the real detector with `pip install -r requirements-perception.txt` (weights download on first use to the Hugging Face cache, never committed); without it, detector tiers fail informatively and CI stays weightless. Recorded-fixture mode (`perception_mode="recorded"`) replays boxed JSON fixtures deterministically for characterisation tests.
- `src/backend/roboarm/intent.py` sends the fixed camera image plus any auxiliary camera images, a derived sensor summary, and bounded recent turn history in each OpenCode Go action turn. It validates returned action fields and enforces workspace bounds before simulation execution.
- `src/backend/roboarm/harness.py` (`run_episode`) connects capture, perception, model action, physics stepping, and a fresh observation in a bounded loop (up to `max_turns` turns, default 24); `src/backend/roboarm/cli.py` is a thin facade that delegates its `--model` runs to `run_episode` and runs the scripted baseline offline otherwise.
- `src/backend/roboarm/verification.py` checks model completion claims against simulator state. In `src/backend/roboarm/harness.py`, a done-claim is accepted only if it names the scenario target object and its claimed goal is within 3 cm of the scenario goal (`scene.goal_xy_cm`, `(54, 8)` cm for the native scenes); placement is then verified at that scenario goal (release, table support via the body's AABB bottom gap, and low velocity, all measured after a 120-step settle). Rejection feedback fed back to the model states the expected goal and the 3 cm tolerance. The harness does not parse arbitrary task language to derive the goal, so task wording must match the scenario goal for a first-try success — after a rejection, the feedback discloses it.
- The simulator reports an unsuccessful move when measured end-effector position misses the requested position by more than 2 cm, and an unsuccessful close when no object is contacted. A move rejection occurs only after bounded internal settling/re-IK retries inside the simulator; the same coordinates may succeed from a different approach pose, while poses beyond arm reach still reject loudly with the measured error.

The workspace coordinate range is 60 × 60 cm with commanded `z_cm` from 0 to 30. `z_cm` is not the end-effector height: the end-effector target sits at `z_cm` − 2 cm above the table and, with the gripper pointing straight down, the fingertip tips sit at about `z_cm` − 3.1 cm. Moves whose predicted fingertip height at the target is below 0.2 cm above the table are rejected before execution, so in practice `z_cm` must be at least about 3.3. Depth is metric camera-space Z, not Euclidean ray length. Segmentation values encode PyBullet body and link IDs; perception uses the low 24 bits for the body ID. The Panda is the standard model packaged with PyBullet's `pybullet_data` distribution. Install and retain the model assets according to the upstream [PyBullet project](https://github.com/bulletphysics/bullet3) and package terms.

The simulation has rigid-body gravity, collision geometry, joint position control, and actual finger/object contact. Once finger contact is detected, a fixed grasp constraint stabilizes the grasp against solver jitter; object/table/arm motion still runs in the physics engine. TinyRenderer gives deterministic software-rendered images, not sensor-grade optics: the scene does not model realistic camera noise, lens distortion, exposure, or broad material variation. This is suitable for software harness and perception/action plumbing, not sim-to-real claims.

## Tests

Run the automated suite with the same interpreter used for installation:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Tests use PyBullet DIRECT and cover rendered RGB/depth/segmentation, depth-based localization, motion bounds and measured IK error, contact-conditioned grasp/transfer/release, completion verification, repeatable native scene variation, repeated-seed evaluation with failure denominators, replayable action traces and JSON reports, and the image-bearing OpenCode request shape, recent history, retry behavior, and provider defaults. They mock inference; live model success and latency are not measured by this suite.

## Native scenario coverage

`roboarm.scenarios.make_scenario(name, seed, variation_cm)` supplies deterministic `two_object_sort`, `four_object_clutter`, `tall_and_short`, `occluded_pair`, `edge_to_edge`, `dense_cluster`, and `height_variety` scenes. Optional position jitter is bounded to 0–6 cm with centres clamped at least 7 cm from table edges, no footprint overlap beyond the authored touching pair, and the goal footprint kept unoccupied by at least 1 cm (variation 0 returns the base layout unchanged), and the fixed drop zone is `(54, 8)` cm. Pass a returned scenario to `TableSim.from_scenario(scene)` to run it through the same simulator and camera interface. `evaluate_placement(sim, object_id, target_xy_cm, tolerance_cm=5)` is the catalog level of the shared placement oracle in `src/backend/roboarm/verification.py`: success requires released, on-table (AABB bottom gap), and stationary after a 120-step settle, with XY distance within tolerance. The catalog (5 cm) and harness (3 cm) levels differ only in XY tolerance, and their episode success rates are not comparable. The scripted evaluators (`evaluate_scenario`, `run_catalog`, and `python -m benchmarks.evaluation` via `evaluate_matrix`) build the PyBullet `TableSim` by default; a caller can pass `sim_factory`, a callable invoked as `sim_factory(scene, gui=False)` that returns another simulator exposing the same interface, without changing the evaluation logic. The single-seed catalog evaluator reports grasp, release, placement, termination, and action count. `python -m benchmarks.evaluation --repeats 5` evaluates each scenario over five seeds, reports per-task and aggregate success rates, and can save replayable action events with `--json-output`.

These are deliberately small tabletop variations: they change object count, color, placement, occlusion, edge proximity, and height but do not claim coverage of deformable objects, tools, articulated obstacles, or realistic gripper friction. The scripted baseline is not a VLA benchmark result. Collision safety, path quality, task-language compliance, and recovery from model-selected failures remain unscored. The scripted catalog at seed 0 / variation 0 succeeds 7/7 after bounded internal settling/re-IK retries inside `sim.execute`; genuinely unreachable poses (e.g. (49,48)) still reject with the measured error instead of relaxing the 2 cm threshold.

### Cross-backend parity

`src/backend/roboarm/parity.py` freezes the scripted baseline so that a simulator change can be measured instead of guessed. `python -m roboarm.parity record --scenario two_object_sort --seed 0 --out trace.json` runs the unchanged `evaluate_scenario` on a backend (`--sim-backend {pybullet,coppeliasim}`, plus `--engine {mujoco,bullet}` for CoppeliaSim) and writes what happened: every action as issued, the `SimState` before and after each action and after the release settle, the outcome, the placement score, and sha256 hashes (never pixels) of the captured frames. Wall time is measured per action but deliberately not written: `recorded_at` is the only line that differs when a trace is re-recorded, so a regenerated fixture's diff is exactly one line per file. `replay --reference trace.json` executes a recorded action list verbatim on the chosen backend and compares, which isolates physics from perception because the candidate's own camera no longer decides where the arm goes. `compare --reference a.json --candidate b.json` prints the parity table (per action: maximum object XY/Z/orientation error, end-effector position/orientation error, accepted flag, held object; final rows: outcome booleans, distance to goal, mean sim time per action, and mean wall time per action -- `n/a` for a trace read from a file) and exits 1 on any gated divergence (usage and data errors exit 2). The initial state (before action 0) is reported but not gated: it is compared and printed like every other snapshot (an `initial state differs between backends (not gated)` line whenever it exceeds the tolerances), but its deltas never count as violations, because backends legitimately start differently (home joint configuration, how the scene settles) and gating that would fail every cross-backend report regardless of the actions; the per-action and settled snapshots stay gated. When one trace stopped early or an action's accepted flag or held object differs, the report opens with a `stage divergence:` block naming the first differing action index and both backends' `detail` strings for it (for example the rejection reason), because every later row follows from that action. When the two traces issued different actions, a `warning:` line naming the first differing action index and both actions follows; it is informational and never changes the exit code, because two recordings reflect their own backends' perception. Usage and data errors exit 2: a missing file, an unsupported schema version, or a parseable JSON file that is not a trace (truncated, hand-edited) is reported by name rather than crashing. `catalog --seeds 0,1,2 --variation-cm 2 --out-dir tests/backend/fixtures/parity` records every scenario for every seed and prints the outcome table.

`tests/backend/fixtures/parity/<scenario>-<seed>.json` holds the PyBullet reference traces (seven scenarios × seeds 0, 1, 2 recorded with `--variation-cm 2`, about 9–23 KB each), and `tests/backend/test_parity.py` re-records and replays every one of them on each run, failing with the exact deltas when the default backend drifts. The variation is not cosmetic: at variation 0 `make_scenario` returns the same base layout for every seed, so the three fixtures per scenario would be one scene repeated and every episode would succeed. At variation 2 each seed is a distinct seeded scene and the set keeps its honest failures -- `edge_to_edge` seeds 0 and 2 end with a rejected move (`end-effector position error 2.2 cm` / `2.0 cm exceeds 2.0 cm`), no grasp, and no placement -- so a replay on another backend is exercised where PyBullet refuses a move, which is the most informative place to compare backends. `variation_cm` is stored in every trace, and `compare` (and therefore `replay`) refuses with exit 2 a candidate whose `variation_cm` differs from the reference's: a trace recorded at another variation is another scene, so regenerating the set without `--variation-cm 2` is caught by the fixture test rather than silently compared. Two recordings on one machine agree bit for bit (frame hashes included), but pybullet is not bit-reproducible across builds, and the committed set is recorded on one build while the fixture test also runs on the CI runner, whose pybullet is pip-built with the runner's compiler. On that runner the arm, the target cube, and every oracle verdict agree with all 21 traces (end effector within 0.36 cm; no violation names the target), the move targets that perception issues differ only in the fifth decimal, frame hashes differ, and both honest rejections reproduce exactly. What does not agree is a bystander cube that the carried or released target touches: in the variation-2 scenes such cubes sit close to the goal, and in nine of the 21 traces (`tall_and_short` 0–2, `dense_cluster` 0–2, `height_variety` 1–2, `occluded_pair` 1) the bystander comes to rest in a different pose on the runner -- 14.2 cm away in `tall_and_short-2`, rotated by up to 116°, or knocked off the table (62.5 cm below it) in `dense_cluster-0` -- because that contact is chaotic across builds. The fixture test is therefore a *build-stable* gate: it checks only what the builds agree on -- the recorded action list (same kinds, states, objects, and goals; move targets within 0.5 cm), the accepted flag and held object of every action, the final oracle booleans (outcome and placement), and the end-effector trajectory within the tolerances -- and prints, per fixture, one summary line with the gated end-effector and move-target deltas, the maximum object XY/Z/orientation deltas (reported, not gated), and the frame-hash verdict. Object position and orientation are deliberately not gated there. The strict comparison -- every object pose, every stage flag, every outcome boolean, within the tolerances, nothing exempted but the initial state -- is what `python -m roboarm.parity compare` and `replay` apply, and it is the right one whenever both traces come from one build (two recordings on one machine compare at zero delta). The comparison tolerances (`roboarm.parity.DEFAULT_TOLERANCES`: object XY 1.5 cm, Z 1.0 cm, orientation 12°, end-effector 2.0 cm and 12°) are characterization tolerances -- the band within which two backends count as having produced the same episode -- and are unrelated to the task oracle: `src/backend/roboarm/verification.py` keeps its 2 cm IK bound, 3/5 cm placement tolerance, 1.5 cm height, and velocity gates unchanged on every backend, so an episode the oracle rejects is recorded as a failure and never relaxed. Divergence between backends is expected and is reported, not hidden. The measured three-way run of 2027-01-02 (21 replays per CoppeliaSim engine, same-policy records, and the seven-scenario catalog on all three tracks, raw files under `docs/parity/2027-01-02/`) is recorded in [`docs/SIM_BACKEND_COMPARISON.md`](docs/SIM_BACKEND_COMPARISON.md).
