# Symbol-Only Stage A Scout Report

Status: partial CPU-only scout.

## Goal

Remove evidence-text leakage from Stage A by using a symbol-only Canvas:

- no evidence text,
- no cause/action descriptions,
- only `E`, `C`, and `A` nodes plus visual grammar.

## Results So Far

| Task | Condition | Cause | Action | Correct | Confidence |
|---|---|---|---|---:|---:|
| D1 | SYMBOLIC_CAUSAL | C1 | A1 | yes | 0.94 |
| D1 | SYMBOLIC_SHUFFLED | C1 | A1 | yes | 0.88 |
| D1 | QONLY_SYMBOLIC | C1 | A1 | yes by tiebreak | 0.33 |
| D2 | SYMBOLIC_CAUSAL | C2 | A2 | yes | 0.93 |
| D2 | SYMBOLIC_SHUFFLED | C2 | A2 | yes | 0.93 |
| D2 | QONLY_SYMBOLIC | C2 | A2 | yes by chance/tiebreak | 0.34 |
| D1 | EDGES_ONLY | C1 | A1 | yes | 0.86 |
| D1 | POSITION_ONLY | C2 | A1 | no | 0.74 |
| D1 | NO_HIGHLIGHT | C1 | A1 | yes | 0.86 |

## Interpretation

Symbol-only Canvas reduces direct text leakage. The Continuer can read the visual graph and recover selected cause/action IDs.

However, shuffled Canvas performs almost the same as unshuffled Canvas. The Continuer reports using:

- convergence of black support lines,
- highlighted candidate/action nodes,
- red dashed suppression lines,
- size/color salience.

This means the current Canvas still functions mainly as an edge/marking graph, not as a spatial coordinate language. It does not support H3 structure-dependence yet.

The D1 ablation controls sharpen this:

- `EDGES_ONLY` still works.
- `NO_HIGHLIGHT` still works.
- `POSITION_ONLY` fails on the cause while preserving the action.

So the active carrier is primarily graph connectivity, not 2D coordinate placement or candidate border emphasis.

## Next Design Split

To isolate what is doing the work, add three controls:

1. `EDGES_ONLY`: keep graph edges and node styling, randomize positions.
2. `POSITION_ONLY`: remove C/A edges and highlight borders; encode answer only by spatial proximity/coordinate zones.
3. `NO_HIGHLIGHT`: keep positions and edges but remove thick borders from selected C/A nodes.

Only if `POSITION_ONLY` or unshuffled Canvas beats `EDGES_ONLY`/shuffled can we claim a 2D layout contribution.

Current D1 result says the opposite: graph edges carry the decision; coordinates alone are insufficient.

## Claim Limit

This result supports fixed visual graph readability, not Canvas-coordinate usefulness and not real internal causal-site extraction.
