# Object Persistence / Rebinding Canvas v1 Leakage Audit

Status: mechanical audit completed. This does not rerun VLM/subagent evaluators.

## Main Findings

- PNG filename check: 0/40 evaluator-facing PNGs have suspicious filenames.
- Evaluator-facing field leakage: 0 evaluator-facing files contain unexpected fields, condition terms, task IDs, or path-like png values.
- Path/text leakage restricted to evaluator-facing scope: 0 hits.
- Response prior audit: 0 response lines mention chance-admission language or a condition term.
- Answer distribution across 10 tasks: {'C': 1, 'COLOR': 1, 'YES': 4, 'SIZE': 1, 'NO': 2, 'COLOR+POSITION': 1}.
- Pre-registration completeness: conditions missing from evaluation_report.md: ['qonly'].
- Removed-channel question leakage (mechanical count, bug already known per README/protocol): 10 `pattern_removed` questions still name the removed pattern channel.

## Verdict

**Pre-registration gap found.** `['qonly']` was pre-registered as a required success/failure-signal condition in `results/pre_registered_protocol.md` (QONLY was supposed to establish a chance floor), and per-task `controls/P*_qonly.json` files exist, but no QONLY row appears in `results/evaluation_report.md` and no QONLY entries were found in `vlm_responses/`. The reported core/identity_shuffle positives (1.00 / 1.00 transformed-answer accuracy) have not been checked against a chance baseline.
The already-documented `pattern_removed`/`color_only` validity bug is confirmed mechanically: 10 question(s) for `pattern_removed` still reference the pattern/internal-mark channel that the image no longer contains. This is scoped as a fix target in a separate task, not re-litigated here.
No path/filename/field-level leakage was found in the evaluator-facing artifacts (vlm_inputs_png/vlm_manifest.json, eval_batch_*.json, PNG filenames). The condition label stored in results/answer_key.json does not appear to reach the evaluator-facing files.

## Files

- `hash_manifest.json`
- `png_filename_check.json`
- `evaluator_facing_field_leakage.json`
- `path_and_text_leakage.json`
- `candidate_bias.json`
- `response_prior_audit.json`
- `preregistration_completeness_check.json`
- `removed_channel_question_leakage.json`
