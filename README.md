# RoboArm simulated workspace

RoboArm is a software-only, closed-loop manipulation harness. A PyBullet 3D scene is the workspace: the standard Franka Panda arm, a rigid tabletop, and dynamic objects live in the same physics world. Each turn captures the fixed workspace camera plus an auxiliary virtual RGB-D camera mounted beside the gripper at the hand plane, looking along the approach axis (robosuite Panda eye-in-hand geometry, transplanted into the ee_link frame). The wrist view follows the end-effector pose and is intended to show close interaction when the arm blocks the workspace camera. Both views are captured as RGB, metric depth, and segmentation IDs and saved in benchmark artifacts; the model receives both RGB images, object estimates derived from the fixed view, and the auxiliary camera's pose/size metadata.

There is no real robot or live-camera control path in this project.

## Setup and run

Use Python 3.12 (PyBullet 3.2.7 currently publishes the most reliable wheel for this project):

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Put your OpenCode Go credential in .env as OPENAI_API_KEY
.venv/bin/python -m roboarm.cli --scenario four_object_clutter --seed 4 --variation-cm 2
.venv/bin/python -m roboarm.cli --evaluate-catalog --seed 4 --variation-cm 2
.venv/bin/python -m roboarm.harness "pick up the blue cube and place it near x=54 cm, y=8 cm"
# Model inference is explicit:
.venv/bin/python -m roboarm.cli --model --gui "pick up the blue cube and place it near x=54 cm, y=8 cm"
```

Remove `--gui` for headless PyBullet DIRECT rendering. Without `--model`, the CLI runs a deterministic scripted pick/place baseline for the selected scene. `--evaluate-catalog` runs all seven native scenarios and reports each task separately. With `--model`, the default image-capable `muse-ember-1.1` receives the current RGB frames (the fixed workspace camera first, then any gripper-mounted auxiliary views), a JSON sensor summary, and up to six recent action/result summaries. A model returns one bounded move, a gripper open/close, or a completion claim. The harness captures another frame after every action. A completion claim is checked against Bullet state for release, target distance, table support, and low object velocity before the run is accepted.

The CLI uses image-capable `muse-ember-1.1` at `https://opencode.ai/inference/go/openai/v1`. It may consume paid OpenCode Go allowance. The live benchmark runner excludes text-only models and can add Muse with `--include-muse`. Requests use the `OPENAI_API_KEY` credential, a stable `x-opencode-session` per process, and the `roboarm-demo/1.0` client identifier. Temperature and reasoning effort remain unset. Each request attempt has a 60-second timeout (urllib applies it per socket operation, not as a total deadline) and up to two retries (three attempts in total) for network errors, rate limits, or selected server errors, with jittered exponential backoff (1-second base doubling to an 8-second cap), so the worst case is about 183 seconds per turn (3 × 60 s + 1 s + 2 s backoff ceilings). Tune it with `ROBOARM_MODEL_TIMEOUT_SECONDS`, `ROBOARM_MODEL_MAX_ATTEMPTS`, `ROBOARM_MODEL_BACKOFF_BASE_SECONDS`, and `ROBOARM_MODEL_BACKOFF_MAX_SECONDS` in the environment or `.env` (see `roboarm/settings.py`); attempt details are saved in benchmark artifacts. Per-turn output reports perception, inference, simulation, and total time.

Run the full live model matrix with `.venv/bin/python -m benchmarks.live_evaluation --include-muse`; it evaluates all seven scenarios over three paired seeds and saves per-episode diagnostics under `artifacts/live-evaluation/`. See [model evaluation](docs/MODEL_EVALUATION.md) and [prior art learnings](docs/PRIOR_ART_LEARNINGS.md).

`roboarm.harness.run_episode` is the shared model/simulator episode interface. The standalone harness module, CLI, and benchmark adapters all delegate to it; model ID and modality defaults live in `roboarm/settings.py`.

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
                python/pybullet versions, and the timeout-policy snapshot source
                (resolved at episode start; each per-turn trace repeats the values)
summary.json    final outcome (verified success + distance, max-turns failure, or
                terminal error type/message), turn/request/action/retry counts, timings,
                and a `cost` rollup (attempts by outcome, attempts_without_usage,
                prompt/completion/total tokens and opencode.allowance summed where
                present, backoff total when attempt records carry it)
summary.md      the same summary in human/agent-readable form, incl. a Cost and usage
                section -- start here. `[REDACTED]` in recorded usage sub-fields means
                logger-redacted by the sanitizer, not provider-redacted
events.jsonl    append-only per-turn timeline (flushed per event, so even a crashed
                or timed-out run leaves a readable log): observation -> model_request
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

Observation events carry the per-object payloads verbatim, so perception fields such as `visible_px`/`source_frame`/bbox/occluded fraction (when provided) appear unchanged in `events.jsonl` and in the chat `sensor_summary`. Events may also carry a `diagnostic_ground_truth` section (labelled `not_model_visible`): simulator truth for offline diagnosis -- commanded vs achieved end-effector pose (workspace cm, height above table), fingertip heights, true object poses vs perceived estimates, and held/contact state at gripper close. It is never included in the model prompt or sensor summary. Credential-like keys (substring-matched: `api_key`, `token`, `secret`, `auth`, `session`, `cookie`, `password`, `credential`, …), environment credential values, bearer tokens, and credential URL query parameters are redacted before anything is written. Scripted (non-`--model`) runs are not logged; they have no model loop and already report through the evaluation path (`--artifact-dir` is ignored, with a warning, for `--evaluate-catalog`). Benchmark runs keep their existing `artifacts/live-evaluation/` format.

An overridden `--artifact-dir` must be new or empty: logging refuses a non-empty directory (warning printed, episode continues unlogged) so two runs can never silently mix in one `events.jsonl`. The generated default directory is unique per run.

Logging lives in its own domain-independent package, `roboarm/run_logging/` (no sim/perception/intent/harness imports; named to avoid clashing with stdlib `logging`). Running scripts import only its facade and issue coarse commands -- `from roboarm.run_logging import create_run_logger, NULL_LOGGER, default_run_dir`, then `logger.log_observation(...)`, `logger.log_model_call(...)`, `logger.log_action_result(...)`, `logger.record_action_image(turn, batch_index, frame)` (post-action PNGs, returns refs and never raises), `logger.log_rejection(...)`, `logger.log_verification(...)`, `logger.finish(...)`. `NULL_LOGGER` is a no-op with the identical surface, so disabled logging costs nothing and captures no diagnostic ground truth. Internally the package splits into `session` (layout/manifest/summary/events), `sanitize` (secret redaction), `media` (PNG/.npz/sha256), `chat_history` (exact chat artifacts), and `diagnostics` (labelling caller-supplied GT payloads `not_model_visible`).

## Simulation and sensor contract

- `roboarm/sim.py` loads `franka_panda/panda.urdf` from the installed `pybullet_data` package, creates the tabletop and rigid objects, steps the PyBullet physics engine, and exposes bounded joint-space IK motion and gripper control.
- `roboarm/camera.py` is a separate virtual sensor module. It renders the actual current world state with PyBullet TinyRenderer. `CameraFrame` includes RGB `uint8[H,W,3]`, camera-Z depth in metres `float32[H,W]`, segmentation IDs `int32[H,W]`, frame time/ID, near/far planes, view/projection matrices, and camera pose.
- `roboarm/perception.py` groups renderer segmentation IDs, classifies the saturated object materials, and unprojects depth pixels with the camera matrices into workspace coordinates and object height.
- `CameraInfo.segmentation_scheme` tells `roboarm/perception.py` how to read `segmentation_ids`. The default `pybullet_body_link` keeps the PyBullet TinyRenderer behaviour: the id is the low 24 bits of the body ID and an instance counts as a scene object only when its rendered RGB median closely matches one of the calibrated material colours. `coded_handle` is for simulators whose renderer paints coded instance handles instead: identity comes from the mask id and the colour name from `CameraInfo.instance_colors` (an id-to-scene-colour map, checked when the `CameraInfo` is built: a duplicate id or a name outside the calibrated scene colours raises `ValueError`; ids missing from the map, such as the robot, table, and floor, are skipped). Any other scheme raises `ValueError`.
- `roboarm/intent.py` sends the fixed camera image plus any auxiliary camera images, a derived sensor summary, and bounded recent turn history in each OpenCode Go action turn. It validates returned action fields and enforces workspace bounds before simulation execution.
- `roboarm/cli.py` connects capture, perception, model action, physics stepping, and a fresh observation in a bounded loop.
- `roboarm/verification.py` checks model completion claims against simulator state. In `roboarm/harness.py`, a done-claim is accepted only if it names the scenario target object and its claimed goal is within 3 cm of the scenario goal (`scene.goal_xy_cm`, `(54, 8)` cm for the native scenes); placement is then verified at that scenario goal (release, table support, and low velocity). Rejection feedback fed back to the model states the expected goal and the 3 cm tolerance. The harness does not parse arbitrary task language to derive the goal, so task wording must match the scenario goal for a first-try success — after a rejection, the feedback discloses it.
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

`roboarm.scenarios.make_scenario(name, seed, variation_cm)` supplies deterministic `two_object_sort`, `four_object_clutter`, `tall_and_short`, `occluded_pair`, `edge_to_edge`, `dense_cluster`, and `height_variety` scenes. Optional position jitter is bounded to 0–6 cm with centres clamped at least 7 cm from table edges, no footprint overlap beyond the authored touching pair, and the goal footprint kept unoccupied by at least 1 cm (variation 0 returns the base layout unchanged), and the fixed drop zone is `(54, 8)` cm. Pass a returned scenario to `TableSim.from_scenario(scene)` to run it through the same simulator and camera interface. The scripted evaluators (`evaluate_scenario`, `run_catalog`, and `python -m benchmarks.evaluation` via `evaluate_matrix`) build the PyBullet `TableSim` by default; a caller can pass `sim_factory`, a callable invoked as `sim_factory(scene, gui=False)` that returns another simulator exposing the same interface, without changing the evaluation logic. `evaluate_placement(sim, object_id, target_xy_cm, tolerance_cm=5)` scores rigid-body XY distance from simulator state. The single-seed catalog evaluator reports grasp, release, placement, termination, and action count. `python -m benchmarks.evaluation --repeats 5` evaluates each scenario over five seeds, reports per-task and aggregate success rates, and can save replayable action events with `--json-output`.

These are deliberately small tabletop variations: they change object count, color, placement, occlusion, edge proximity, and height but do not claim coverage of deformable objects, tools, articulated obstacles, or realistic gripper friction. The scripted baseline is not a VLA benchmark result. Collision safety, path quality, task-language compliance, and recovery from model-selected failures remain unscored. The scripted catalog at seed 0 / variation 0 succeeds 7/7 after bounded internal settling/re-IK retries inside `sim.execute`; genuinely unreachable poses (e.g. (49,48)) still reject with the measured error instead of relaxing the 2 cm threshold.
