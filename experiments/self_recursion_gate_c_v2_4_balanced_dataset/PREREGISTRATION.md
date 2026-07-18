# Gate C v2.4 Balanced Dataset Preregistration

Date: 2026-07-19. Frozen before model execution.

## Fixed task

- Allowed start and intermediate values: 0..14 (`N=15`).
- Nonzero operation magnitudes: 1..14 (`M=14`).
- Final answers: 0..6.
- Train structures: `+,-` and `-,+`.
- Preflight and Validation structures: `+,+` and `-,-`.
- Test structures: `+,-,+`, `-,+,-`, `+,+,-`, and `-,-,+`.
- Every intermediate value must remain in 0..14. No clipping, wrapping,
  modulo, or paraphrase augmentation is allowed.

## Fixed allocation

- Train: 100 per answer class, 700 total.
- Preflight: 4 per class, 28 total.
- Validation: 35 per class, 245 total.
- Test: 20 per class, 140 total.

Preflight is selected separately from Validation so decisions informed by
the 28-item preflight cannot contaminate formal Validation evaluation. Test
is unavailable for model selection or threshold adjustment.

## Selection

Selection seed is `20260719`. Candidates are grouped by source pool and
answer class, sorted by opaque ID, shuffled with a split-and-class-specific
deterministic RNG, and sliced without replacement. For the `+,+`/`-,-`
pool, Preflight is taken first and Validation second from the same shuffled
class list. Results may not be used to replace items. Every unselected
candidate is retained.

Seven fixed depth-1 few-shot reservations, one per answer class, are excluded
structurally from every depth-2/3 split. Few-shot prompts are not yet inserted
into dataset prompts; their future use requires the clean-preflight protocol.

## Static release gates

Release requires exact requested totals and class balance; zero duplicate
IDs, canonical calculation paths, and model-facing prompts; zero cross-split
overlap; zero few-shot overlap; exact plain/step semantic agreement; correct
step targets; all intermediate values in range; exact structure membership;
and no answer encoded in IDs, filenames, or model-facing prompt metadata.

This version authorizes no model load, forward pass, logits, hidden states,
clean preflight, activation collection, Translator implementation, or
Translator training.

