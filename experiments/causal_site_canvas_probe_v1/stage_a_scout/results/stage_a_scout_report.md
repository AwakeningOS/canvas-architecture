# Causal Site Canvas Probe v1 - Stage A Scout Report

Status: partial CPU-only scout.

## Scope

This run does not use real model activations or real causal-site extraction. It uses synthetic diagnosis tasks and hand-authored pseudo-causal sites to test:

- diagnosis task format,
- leakage/QONLY scaffolding,
- fixed Canvas rendering,
- shuffled Canvas control,
- matched causal-text control,
- blind Continuer prompt format.

## Generated Assets

- 5 synthetic diagnosis tasks: `tasks/tasks.json`
- pseudo-site features: `features/*_pseudo_sites.json`
- Canvas conditions: `canvases/*_{causal,magnitude,random,bottom,shuffled}.png`
- controls: `controls/*_qonly.json`, `controls/*_causal_text.md`

## D1 Continuer Smoke Result

| Condition | Cause | Action | Correct | Confidence |
|---|---|---|---:|---:|
| CAUSAL_CANVAS | C1 | A1 | yes | 0.86 |
| SHUFFLED_CANVAS | C1 | A1 | yes | 0.86 |
| CAUSAL_TEXT | C1 | A1 | yes | 0.94 |

## Interpretation

The D1 smoke shows that the pseudo-causal evidence can be read by a blind Continuer. However, shuffled Canvas also succeeded with the same confidence, and causal text succeeded with higher confidence. Therefore this smoke supports only the usability of the evidence-selection representation, not a 2D Canvas advantage.

This is expected for Stage A: the site information is synthetic and the legend still contains enough evidence text for the Continuer to reason.

## Next CPU Steps

1. Run all 5 tasks across QONLY, CAUSAL_CANVAS, SHUFFLED_CANVAS, and CAUSAL_TEXT.
2. Add a stricter symbol-only legend variant to reduce direct text reasoning. **Done partially:** see `../stage_a_scout_symbolic/results/symbolic_scout_report.md`.
3. Add random/magnitude/bottom Continuer trials.
4. Score whether Canvas coordinates/connectivity contribute beyond color/size and legend content.

## Symbol-Only Follow-Up

The symbol-only follow-up removed evidence text and candidate descriptions. D1/D2 symbolic causal and shuffled canvases were readable. QONLY was low-confidence. But shuffled canvases remained as good as unshuffled, and D1 ablations showed:

- `EDGES_ONLY`: correct.
- `NO_HIGHLIGHT`: correct.
- `POSITION_ONLY`: cause wrong, action correct.

Current diagnosis: fixed visual graph readability works; 2D coordinate language does not yet carry the decision.

## Claim Limit

No claim about real internal causal sites, hidden states, or Canvas Architecture success is supported by this scout.
