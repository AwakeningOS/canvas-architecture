# Local Update Canvas v1 Leakage Audit

Status: mechanical audit completed. This does not rerun VLM/subagent evaluators, and it
cannot confirm what a live evaluator call actually received (that call happens outside this
repo); it only inspects the batch/session files at rest.

## Main Findings

- PNG filename check: 0 suspicious (non-hash or representation-bearing) filenames across inputs_canvas/inputs_slots/inputs_shuffle.
- **Batch field leakage: 6/8 evaluator-facing batch files contain an explicit `representation` field and/or an `image_path` whose folder name (inputs_canvas/inputs_slots/inputs_shuffle) names the condition.**
- Target-ID self-leak check: 0/35 instructions name their own edit target directly (the amendments.md fix; 17 instructions name a *different* object as a visually-decodable anchor, which is allowed by design).
- Autoregressive session files: 4 `sessions/ar_*.json` files store the full oracle trajectory (including future steps) alongside an explicit `representation` field; these are harness bookkeeping, not evaluator input, per session.py's docstring, but this cannot be statically proven.
- Response prior audit: 0 response lines mention chance-admission language or a representation name.

## Verdict

**Leakage risk found in evaluator-facing batches.** `make_blinded_batches.py` documents its purpose as "evaluator-facing batches that omit oracle state and answer keys," and it does delete the `png` field, but it does not delete the `representation` field, and the `image_path` it writes embeds the source folder name (`inputs_canvas`/`inputs_slots`/`inputs_shuffle`), which 1:1 identifies the condition. If the harness that called the actual updater model passed these JSON objects through as-is (rather than stripping them down to only `image_path`'s bytes and `instruction`'s text before the API call), the updater was told which representation it was being tested under. This would not fabricate the reported target-resolution numbers (2D=97.1%, 1D=62.9%, shuffle=20.0%, text=100%) since those still require genuinely resolving the correct object, but it does mean the 'blinded' claim in the teacher_forced_report.md is not fully supported by the artifacts at rest. Recommended fix: strip `representation` and reduce `image_path` to a bytes-only load (or a re-hashed opaque path) before any future batch is sent, and note this caveat against the existing report.
The target-ID self-leak bug documented in amendments.md is confirmed fixed: 0 instructions in the current `tasks/oracle_trajectories.json` name their own edit target directly.

## Files

- `hash_manifest.json`
- `png_filename_check.json`
- `batch_field_leakage.json`
- `target_id_self_leak_check.json`
- `autoregressive_sessions_scope_check.json`
- `response_prior_audit.json`
