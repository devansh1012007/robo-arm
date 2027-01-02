# Parity Reference Fixtures

This directory holds the 21 golden PyBullet reference traces (`<scenario>-<seed>.json`,
7 scenarios x seeds `0, 1, 2` at `--variation-cm 2`) used by `roboarm/parity.py`
and `tests/test_parity.py`.

## Schema and determinism

- Each JSON file is recorded with `python -m roboarm.parity catalog --seeds 0,1,2 --variation-cm 2 --out-dir tests/backend/fixtures/parity`.
- Every trace captures `scenario`, `seed`, `variation_cm`, simulator metadata (`sim_backend`, `simulator_version`, `physics_engine`, `remote_api_version`), every issued `Action`, the backend-neutral `SimState` before and after each action and after the release settle, `ActionResult`, held object, placement verification, and SHA-256 hashes (never raw pixels) of captured frames.
- Wall-clock timings are deliberately omitted from saved fixtures so regeneration only changes `recorded_at`.
- `edge_to_edge-0.json` and `edge_to_edge-2.json` intentionally preserve PyBullet's honest IK rejections (`2.2 cm` and `2.0 cm` > `2.0 cm`) so cross-backend replays test failure-stage behavior as well as successes.

## Replaying and comparing

```sh
# Replay one PyBullet fixture on CoppeliaSim (MuJoCo or Bullet):
python -m roboarm.parity replay \
  --reference tests/backend/fixtures/parity/two_object_sort-0.json \
  --sim-backend coppeliasim --engine mujoco \
  --out /tmp/replay-two_object_sort-0-mujoco.json

# Compare two recorded traces (exits 0 within DEFAULT_TOLERANCES, 1 on divergence, 2 on schema/data error):
python -m roboarm.parity compare \
  --reference tests/backend/fixtures/parity/two_object_sort-0.json \
  --candidate /tmp/replay-two_object_sort-0-mujoco.json
```

See [`docs/SIM_BACKEND_COMPARISON.md`](../../../docs/SIM_BACKEND_COMPARISON.md) for the
characterization tolerances and measured three-way comparison results.
