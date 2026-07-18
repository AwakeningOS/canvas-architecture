# Object Persistence / Rebinding Canvas v1 Evaluation Report

Status: completed scout evaluation with blinded subagent continuers.

## Question

Can a reader track the same object across movement, color change, crossing, local attribute update, temporary hiding/reappearance, and adjacency/separation using non-text identity channels?

## Identity Grammar

- Persistent identity: shape + internal pattern.
- Mutable attributes: color, position, size.
- VLM input: randomized PNG only.

## Results

| Condition | n | Transformed-answer accuracy | Original-answer match |
|---|---:|---:|---:|
| core | 10 | 1.00 | 1.00 |
| pattern_removed | 10 | 0.80 | 0.80 |
| identity_shuffle | 10 | 1.00 | 0.20 |
| color_only | 10 | 0.80 | 0.80 |

Core family accuracy:

| Family | n | Accuracy |
|---|---:|---:|
| move_only | 1 | 1.00 |
| color_change | 1 | 1.00 |
| crossing | 1 | 1.00 |
| attribute_update | 1 | 1.00 |
| hide_reappear | 2 | 1.00 |
| adjacent_separate | 2 | 1.00 |
| non_target_preserve | 1 | 1.00 |
| color_change_move | 1 | 1.00 |

## Interpretation

This is a positive scout for object persistence in an external visual Canvas. Blinded evaluators tracked objects through movement, color change, crossing, size update, hide/reappear, adjacency/separation, and non-target preservation when persistent shape+pattern identity channels were intact.

The original `identity_shuffle` interpretation was invalid: it compared answers to the unchanged core key even though the rendered identity binding had changed. A transformed-identity key is now used for this condition. Readers scored 10/10 under that corrected key while matching the original key only 2/10. This is positive evidence, in this small blinded PNG scout, that the reader followed the exchanged shape+pattern identity binding rather than retaining the core answer.

`pattern_removed` and `color_only` are also not valid channel-necessity controls in v1: their images remove identity channels while their questions still name those channels. Their 0.80 values can reflect inference from remaining position, color, or simple scene structure, and are not used to support a necessity claim.

## Necessity-Control Fix (2026-07-19, Not Yet Re-Evaluated)

`generate_object_persistence_assets.py` now rewords the `pattern_removed`/
`color_only` questions to name only surviving channels, and adds a fifth
condition, `shape_color_uniform`, which uniformizes shape+color instead of
shape+pattern -- the missing complement needed to isolate pattern as a
necessity claim (see README.md for detail). The 0.80/0.80 rows above were
scored under the old, invalid question wording and are superseded, not
reinterpreted, by this fix. Assets are regenerated (48 PNGs, 5 conditions);
an independent blinded evaluation against them has not yet been run. Until
that run happens, this experiment supports no necessity claim for any
channel except the already-established shape+pattern joint necessity
implied by `color_only`'s original 0.80 (itself pending re-evaluation under
the corrected question).

## Claim Limit

This supports the feasibility of a fixed visual state medium with object persistence and, after corrected scoring, an identity-rebinding operation. It is only a 10-item blinded scout and still does not show that an internal recursive numeric Canvas beats vector or slot memory.

## Correction Record

The first report interpreted `identity_shuffle` from its original-key accuracy
of 0.20. That was a scoring error, not an experimental result. The scorer and
answer key now retain both original and transformed answers. The v1 channel
ablation controls remain inconclusive because their questions refer to removed
features; this limitation is preserved rather than retroactively repaired.
