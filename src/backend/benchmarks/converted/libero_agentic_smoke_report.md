# Converted LIBERO Agentic Smoke

This was one translated RoboArm episode, not an official LIBERO score. The original LIBERO policy/VLA code remains untouched and is not imported by the converted runner.

- Case: `object_alphabet_soup_basket` (source task: “Pick up the alphabet soup and place it in the basket.”)
- RoboArm task: “Pick up the blue cube and place it in the drop zone at x=54 cm, y=8 cm.”
- Model: `beam-contributor` (catalog-listed; text plus sensor summary)
- Seed: 0; variation: 2 cm; max turns: 12
- Model request events: 8; HTTP attempts: 9; successful HTTP responses: 7
- Result: failure. The model produced seven valid actions, but the eighth model request timed out on both attempts. No terminal success claim reached the independent RoboArm oracle.
- Artifacts: `artifacts/libero-agentic-smoke/20261230T211112Z-4381875a/`

The converted task's golden outcome is the RoboArm contract: target `blue-cube`, released, within 3 cm of `(54, 8)` cm, supported by the table, and stationary. This episode did not satisfy that contract. It demonstrates the request-to-action-to-simulator path and its timeout handling, not LIBERO performance or completion capability.

## Verification

`.venv/bin/python -m unittest tests.test_converted_libero -v` passed all 3 tests. Those tests verify prompt translation, golden fields, explicit unsupported cases, and live-runner wiring with a mocked episode callback.
