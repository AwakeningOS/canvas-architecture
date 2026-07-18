# Local Update Canvas v1a: Teacher-Forced Updater Report

Status: exploratory positive for spatial target resolution; not yet a full recursive-state result.

## Valid Protocol

The updater received one oracle current state and one update instruction, then returned a single local JSON edit. The instruction did not name the target ID; it referred to a state-dependent spatial description. A deterministic editor was used only for scoring the returned edit.

One blinded updater continuation was used per representation. This is not a multi-seed or multi-model estimate.

## Exact Local Edit Accuracy

| Representation | 6 objects / 5 edits | 12 / 10 | 20 / 20 | All 35 |
|---|---:|---:|---:|---:|
| 2D Canvas | 0.80 | 1.00 | **1.00** | **0.971** |
| 1D slots | **1.00** | 0.60 | 0.55 | 0.629 |
| Text table | **1.00** | **1.00** | **1.00** | **1.000** |
| Coordinate-shuffled Canvas | 0.60 | 0.10 | 0.15 | 0.200 |

Operation and value accuracy were 1.00 in every condition. The differences are therefore target-resolution differences, not failures to parse the requested operation.

## Non-Target Preservation After the Predicted Edit

| Representation | 6 objects | 12 objects | 20 objects |
|---|---:|---:|---:|
| 2D Canvas | 0.960 | 1.000 | **1.000** |
| 1D slots | **1.000** | 0.991 | 0.989 |
| Text table | **1.000** | **1.000** | **1.000** |
| Coordinate-shuffled Canvas | 0.960 | 0.945 | 0.982 |

This metric is high by construction whenever the deterministic editor receives the correct target. Its main diagnostic use is showing that a wrong target modifies a true non-target object; it is not independent evidence that a neural writer preserves state.

## What This Supports

- A 2D Canvas can support state-dependent spatial target resolution at 12 and 20 objects in this blinded teacher-forced scout.
- The same object information with randomized display locality collapses, especially above 6 objects.
- 1D slots are competitive at 6 objects but weaker at 12/20 in this rendering.

## What This Does Not Support

- No advantage over a compact text table: text was perfect in this scout.
- No true autoregressive claim: each query used the oracle prior state. The existing chain renderer is a deterministic command replay, not a new updater call on the updater's own prior output.
- No final all-object Reader result yet.
- No causal claim about an internal numeric Canvas or a learned Writer.

## Corrections Retained

Two invalid pilot states are recorded in `../amendments.md`: command leakage where the instruction named the answer, and an initial 12-ID cap that made the nominal 20-object condition invalid. The table above uses the corrected state-dependent instruction grammar and a 20-ID inventory.
