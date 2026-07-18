# Local Update Canvas v1: Autoregressive Chain

## Protocol

A blinded evaluator received only its own current rendered state and one natural-language local update instruction at each of 20 steps. Its submitted edit was deterministically applied to the next state; the oracle was never fed back. The state had 20 objects on a 6x6 grid. One run per representation, seed 901.

`exact_edit_accuracy` uses exact JSON equality. In particular, unsupported operation labels such as `set_size` are errors; no post-hoc normalization was applied.

| Representation | Exact edit | Final wrong objects | Maximum wrong objects | Correct prefix steps |
|---|---:|---:|---:|---:|
| canvas_2d | 0.10 | 9 | 9 | 0 |
| slots_1d | 0.00 | 10 | 10 | 0 |
| coordinate_shuffle | 0.00 | 9 | 9 | 0 |
| text_table | 1.00 | 0 | 0 | 20 |

## Result

This is a negative result for the present external visual Canvas grammar: it did not outperform a short JSON state table for autoregressive local update. The text-table evaluator maintained all 20 edits; Canvas reached 2/20 exact edits and both slots and shuffled Canvas reached 0/20. The result is exploratory, single-run, evaluator-mediated, and does not measure a trained internal Writer/Reader.

The error curves are recorded in `autoregressive_summary.csv`. A wrong edit was applied only through the deterministic state transition; it did not directly overwrite unrelated objects. Therefore the reported wrong-object counts measure accumulated state disagreement, not visual redraw corruption.
