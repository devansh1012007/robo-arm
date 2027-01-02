# OpenCode Go Model Availability Probe

Checked 2026-12-31 against the public Go model catalog and the local OpenCode Go credential. The credential and session token were not written to the report.

## Catalog

The catalog listed two active, free text chat models:

| Model ID | Catalog listed | Minimal request | Follow-up assessment |
| --- | --- | --- | --- |
| `beam-contributor` | Yes | HTTP 200; valid JSON gripper-open action | Actual RoboArm smoke later parsed 7 model actions |
| `iceman-contributor-free` | Yes | HTTP 200; a 32-token response was truncated with no content | Exact `roboarm.intent.choose_action` call returned HTTP 200 and parsed a valid `move` action |
| `beam-contributor-free` | No | HTTP 400: model is not included in OpenCode Go | Unavailable; do not use this ID |
| `beam-free` | No | HTTP 400: model is not included in OpenCode Go | Deprecated/stale CLI ID; remove the compatibility probe |

The low-token Iceman probe was inconclusive because the provider ended generation at the token limit. The normal RoboArm harness call, which does not impose that small probe limit, succeeded. This establishes request and parser availability, not task success.

## Probe Record

- Catalog: one public catalog fetch; 2 candidates.
- Direct response matrix: 3 requests (one each to the 2 listed IDs and the requested but unlisted `beam-contributor-free`).
- Follow-up diagnostics: 4 requests (two Iceman low-token responses and one rejection each for `beam-contributor-free` and `beam-free`).
- Exact harness action check: 1 Iceman request on a captured `two_object_sort` scene, seed 0, text/sensor-summary mode; RoboArm parsed a `move` action in 9.26 seconds.
- Total inference requests: 8. No full episode was included in this availability check; the separate converted LIBERO smoke is recorded in `libero_agentic_smoke_report.md`.

The public catalog snapshot and model availability can change. Repeat the catalog and response checks before a campaign. Use catalog ID `beam-contributor` or `iceman-contributor-free`, not `beam-contributor-free`.

> **Superseded:** the catalog advice above is a 2026-12-31 snapshot.
> `beam-contributor` and `iceman-contributor-free` are text-only and are
> excluded from capability/VLA runs — see
> [MODEL_EVALUATION](../../docs/MODEL_EVALUATION.md) ("VLA evaluation
> requires RGB image input"). Do not use either ID as a VLA candidate;
> repeat the catalog check before any campaign.
