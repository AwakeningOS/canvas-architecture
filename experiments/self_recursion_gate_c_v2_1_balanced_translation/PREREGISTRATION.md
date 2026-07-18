# Gate C v2.1: Balanced Semantic Coordinate Translation

Date: 2026-07-19. This document is frozen before any model execution.

## Claim under test

Does a learnable coordinate transformation exist between plain and step
states that express the same meaning, and does it generalize to unseen
problem structures?

This is not a self-correction experiment. Gate C v2.1 is separate from the
frozen K=1/K=2 movement task and must not overwrite, resplit, or combine with
its results.

## Task and splits

Numbers and every intermediate result are in 0..6. Operation magnitudes are
integers in 1..6; zero-magnitude operations, clipping, modulo, wrapping, and
implicit boundary behavior are forbidden. A problem is uniquely identified
by `(start, signed operation sequence)`.

- Train: depth 2, sign structures `+,-` and `-,+`.
- Validation: depth 2, unseen sign structures `+,+` and `-,-`.
- Test: depth 3, unseen depth and structures `+,-,+`, `-,+,-`, `+,+,-`,
  and `-,-,+`.
- Reserved future few-shot set: seven depth-1 examples, one per answer class.
  They are not evaluation items and cannot overlap any split by depth.

Within every issued split, all seven answer classes must have identical
counts. Required minima are 100/class Train and 20/class Validation/Test.
Selection from an adequate candidate space would be deterministic by sorted
problem ID. If the finite unique space cannot meet a minimum, no balanced
dataset is issued and the experiment stops without changing the task.

## Static gates

Before any model use, mechanically require: prompt duplicates 0; canonical
problem duplicates 0; cross-split ID duplicates 0; few-shot overlaps 0;
class-count range 0; plain/step answer disagreements 0; step arithmetic
errors 0; range violations 0; answer leakage in IDs or filenames 0; and all
per-class minima met.

## Future translator design (not implemented here)

Primary translator: `T(h) = h + U(Vh)`, hidden size 1024, rank 4, 8,192
parameters. Ranks 1/2/8 are capacity comparisons; rank 16 or greater is
forbidden at this stage. Future loss combines step-to-plain coordinate loss
and plain identity loss. Training requires separate approval.

Mandatory future controls are within-answer-class pair shuffling,
per-answer-class mean activation, answer-only lookup, untrained translator,
and label-shuffled training. Failure to beat them limits the claim to
generation of answer-indexed activation codes.

## Current authorization

Only preregistration, model-independent generation, static audit, ID/hash
freezing, README, and audit reporting are authorized. Loading Qwen, forwards,
logits, hidden states, translator implementation/training, clean preflight,
and Test evaluation are forbidden.

