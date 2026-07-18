# Autoregressive Strict-Score Failure Diagnosis

This decomposes the existing autoregressive_report.md RED result (canvas_2d 2/20, slots_1d 0/20, coordinate_shuffle 0/20, text_table 20/20) into failure categories. Official scoring (autoregressive_report.md, autoregressive_summary.csv) is unchanged; this is diagnostic only, built from the existing `sessions/ar_*.json` per-step logs.

| Representation | Steps | Exact (official) | Exact (op-synonym normalized) | Target match | Op match (raw) | Op match (normalized) | Value match | Schema violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| canvas_2d | 20 | 2 | 17 | 17 | 4 | 20 | 20 | 16 |
| slots_1d | 20 | 0 | 0 | 0 | 4 | 20 | 20 | 16 |
| coordinate_shuffle | 20 | 0 | 0 | 0 | 0 | 20 | 16 | 20 |
| text_table | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 0 |

## Reading

**The dominant driver of the reported 2/20 vs 0/20 vs 0/20 gap is a uniform operation-label vocabulary mismatch, not a representation-dependent reasoning difference.** The evaluator consistently emitted `set_size`/`set_color`/`set_quantity` instead of the schema's required `size`/`color`/`count` tokens (`prompt_updater_ja.md` requires the latter). This exact same substitution pattern appears identically across canvas_2d, slots_1d, *and* coordinate_shuffle (7x set_size->size, 6x set_color->color, 3x set_quantity->count in each), which rules out a representation-specific cause: it is a single evaluator-wide formatting habit, scored as a hard miss by strict string equality (`exact_edit_accuracy`), exactly as `teacher_forced_report.md` already flagged for a different run ("unsupported operation labels such as `set_size` are errors; no post-hoc normalization was applied").

Once this label synonym is normalized (diagnostic-only; official scoring untouched), the real split between representations is in **target resolution**, not operation formatting:

- **canvas_2d**: target_match 17/20. Normalized-exact jumps from the official 2/20 to a much higher figure once the operation-label synonym is credited (see table). The three genuine target misses (steps 2, 4, and 13) are real spatial-reference failures, not formatting noise.
- **slots_1d**: target_match 0/20 -- the model never once resolved the correct object across all 20 autoregressive steps, in a representation with no 2D layout to fail on. This is a total, not partial, target-resolution failure.
- **coordinate_shuffle**: target_match 0/20, and unlike canvas_2d/slots_1d, several of its wrong steps also use a different malformed operation shape (`move_down`/`move_right` with the direction folded into the operation field and value="1"), plus at least one hallucinated object id (`circle_plus`, not in the valid id inventory). This condition fails on more axes at once and is not just a synonym-labeling issue.

Implication for the internal Writer design: the autoregressive scout's headline RED number conflates two unrelated things -- (1) an output-format compliance bug that a trained internal Writer cannot even have, because it will not emit free-text operation labels at all, and (2) a real, representation-dependent target-resolution gap (canvas_2d 17/20 vs slots_1d 0/20) that is the actual signal worth carrying forward. The corrected picture is more favorable to 2D locality for autoregressive target resolution than the official 2/20-vs-0/20-vs-20/20 table suggests, but it is still a single run, single seed, evaluator-mediated result, and text_table remains the only condition with zero errors of any kind. Recommend re-running the autoregressive scout once with an explicit operation-vocabulary reminder in the prompt before drawing further conclusions, since the current gap between raw and normalized scoring is large enough to change which representation looks best.
