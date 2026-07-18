# Local Update Canvas v1: Autoregressive Chain

## Protocol

A blinded evaluator received only its rendered current state and one local update instruction at each of 20 steps. Its submitted edit was deterministically applied to the next state; the oracle was never fed back. The state had 20 objects on a 6x6 grid. One run per representation, seed 901.

## Strict Schema Score

`exact_edit_accuracy` uses exact JSON equality.

| Representation | Exact edit | Final wrong objects | Maximum wrong objects | Correct prefix steps |
|---|---:|---:|---:|---:|
| canvas_2d | 0.10 | 9 | 9 | 0 |
| slots_1d | 0.00 | 10 | 10 | 0 |
| coordinate_shuffle | 0.00 | 9 | 9 | 0 |
| text_table | 1.00 | 0 | 0 | 20 |

## Post-Run Correction

The strict score is retained, but it is not an adequate stand-alone measure of representation-dependent target routing. All three visual conditions repeatedly used `set_size`, `set_color`, and `set_quantity` where the gateway required `size`, `color`, and `count`. Diagnostic-only synonym normalization gives 2D Canvas **17/20** exact edits and **17/20** correct target selections; slots and coordinate-shuffle remain **0/20** target selections. Text table remains **20/20**.

See `step_failure_diagnosis.md` for the per-step evidence. It does not alter the strict CSV.

## Interpretation

This single evaluator-mediated run supports a narrow 2D target-routing signal over slots and shuffled coordinates. It does not establish superiority over a structured text table, and it does not test a learned internal Canvas. The session gateway stored full oracle trajectories in workspace session files; evaluator instructions prohibited access, but static auditing cannot prove compliance. A rerun must use enforced structured operation outputs and stronger isolation.
