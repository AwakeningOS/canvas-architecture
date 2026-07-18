# Local Update Canvas v1

This is the first Canvas experiment that tests writing rather than reading.

Each episode starts with 6, 12, or 20 objects. An updater receives the current
representation and one Japanese update instruction. It must output only:

```json
{"target":"circle_stripe","operation":"move","value":"right"}
```

The deterministic editor, rather than the updater, changes the state and
renders the next representation. This makes a full redraw impossible and lets
the scorer separate the target edit from collateral changes.

Representations:

- `canvas_2d`: a spatial grid.
- `slots_1d`: objects in a fixed one-dimensional sequence, each with a small
  independent position marker.
- `text_table`: a compact JSON state table.
- `coordinate_shuffle`: the same grid but its display cells are permuted; it
  preserves object information while breaking screen-space locality.

The generated assets are oracle trajectories for teacher-forced updater tests.
`run_chain.py` additionally supports autoregressive evaluation: after each
predicted JSON edit, it re-renders the predicted state before the next request.

No result is claimed until blinded updater/reader responses have been scored.

## Audit and Diagnosis Notes (2026-07-19)

- **Batch field leakage risk**: `audits/run_leakage_audit.py` found that `make_blinded_batches.py`, despite its docstring claiming "evaluator-facing batches that omit oracle state and answer keys," leaves an explicit `representation` field and a condition-revealing `image_path` (containing `inputs_canvas`/`inputs_slots`/`inputs_shuffle`) in every non-text_table batch under `vlm_batches/updater_*.json`. Whether this reached the live evaluator is not confirmed either way by this repo's artifacts. Before generating any further batch, strip `representation` and reduce `image_path` to a bytes-only load. See `audits/leakage_audit_outputs/audit_summary.md`.
- **Autoregressive RED re-read**: `autoregressive/diagnose_step_failures.py` decomposed the existing 2/20 (canvas_2d) vs 0/20 (slots_1d) vs 0/20 (coordinate_shuffle) vs 20/20 (text_table) result. The dominant driver was a uniform operation-label vocabulary mismatch (`set_size`/`set_color`/`set_quantity` instead of the schema's `size`/`color`/`count`) present identically across all three non-text conditions, not a representation-specific effect. Once normalized for diagnostic purposes only (official scoring untouched), target-resolution numbers are canvas_2d 17/20, slots_1d 0/20, coordinate_shuffle 0/20 -- a much larger and more Canvas-favorable gap than the headline table suggests. See `autoregressive/results/step_failure_diagnosis.md`. Recommend re-running with an explicit operation-vocabulary reminder before treating either the original or the normalized numbers as decisive.
