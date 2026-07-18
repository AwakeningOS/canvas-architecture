# Coordinate-Required Canvas v1 Leakage Audit

Status: mechanical audit completed. This does not rerun VLM/subagent evaluators.

## Main Findings

- PNG filename check: 0/84 evaluator-facing PNGs have suspicious (non-hash or condition/task-id-bearing) filenames.
- Evaluator-facing field leakage: 0 evaluator-facing files contain unexpected fields, condition terms, task IDs, or path-like png values.
- Path/text leakage restricted to evaluator-facing scope: 0 hits (audit-only dirs like canvases/controls/results are expected to contain condition names and are excluded from this count).
- Response prior audit: 0 response lines mention tie/chance/guess/default/prior or a condition term.
- Answer distribution across 12 tasks: {'YES': 6, 'NO': 4, 'BLUE': 1, 'GOLD': 1} (most common answer covers 50% of tasks).
- Pre-registration completeness: QONLY-near-chance was a pre-registered success criterion (True), but QONLY is NOT reported in evaluation_report.md. Conditions missing from the report: ['qonly'].

## Verdict

**Pre-registration gap found.** `qonly` was defined as a required success-signal condition ("QONLY is near chance for each answer type") in `results/pre_registered_protocol.md`, and per-task QONLY control files exist under `controls/`, but `results/evaluation_report.md` reports no QONLY row. With the answer distribution skewed toward `YES` (50% of tasks), a QONLY evaluator that defaults to the majority answer could score near 50% by chance alone. The existing 1.00 transformed-answer accuracy claim should be treated as incomplete until QONLY is actually scored against this skew.
No path/filename/field-level leakage was found in the evaluator-facing artifacts (vlm_inputs_png/vlm_manifest.json, eval_batch_*.json, PNG filenames). This does not prove the evaluator process itself was blind (e.g. prompt text shown outside these files is not covered here); it only clears the static artifacts.

## Files

- `hash_manifest.json`
- `png_filename_check.json`
- `evaluator_facing_field_leakage.json`
- `path_and_text_leakage.json`
- `svg_salience_stats.json`
- `candidate_bias.json`
- `response_prior_audit.json`
- `preregistration_completeness_check.json`
