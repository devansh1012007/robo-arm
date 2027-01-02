## Purpose

<!-- What problem does this PR solve, and why now? -->

## Behaviour changes

<!-- User-visible / evaluation-visible changes. Call out anything that changes
     CLI flags, scenario determinism, model defaults, or report formats. -->

## Test report

- Command run: <!-- e.g. `.venv/bin/python -m unittest discover -s tests -v` -->
- Result: <!-- counts / pass-fail, plus compileall/help/smoke output when relevant -->
- For CLI or report changes, paste a representative command + output.

## Review-loop checklist (see AGENTS.md)

- [ ] No direct pushes to `master`; this PR is the merge vehicle (squash).
- [ ] Reviewed independently by someone who did not write the change;
      findings addressed and re-reviewed until clean.
- [ ] Local branch kept in sync with `origin/master` (fetch/pull).
- [ ] No secrets (`.env`), generated artifacts (`artifacts/`,
      `src/backend/benchmarks/upstream/`, `native-eval*.json`), or caches committed.
- [ ] Model-evaluation changes label input modality and only rank
      image-capable models in VLA matrices; no live inference was run
      unless explicitly stated here: <!-- state model id + modality +
      paid-allowance note if any live call was made, else write
      "no live inference run" -->
