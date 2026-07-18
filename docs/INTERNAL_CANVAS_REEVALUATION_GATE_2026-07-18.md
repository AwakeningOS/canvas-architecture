# Internal Canvas Reevaluation Gate

## Status

This document supersedes any implication that the project should proceed directly from external Canvas scaffolding to a full internal Writer/Reader system.

- External fixed-image Canvas: strict autoregressive JSON score lost to a structured text table. Post-run diagnosis found operation-schema synonyms confounded the headline; 2D target selection was 17/20 versus 0/20 for slots/shuffle, but text remained 20/20. This is exploratory, not a Canvas win.
- Internal 2D Canvas: TACM Stage 1.5 M4 already received a provisional **RED** against M1 1D slots under the available CPU budget.
- The Stage 1.5 comparison is not final because M4 was still improving at the 4,800-step cutoff and REL/VALID were omitted. This is a convergence/compute confound, not evidence of a 2D win.

## Narrow Positive Evidence

In the external teacher-forced, state-dependent routing scout at 20 objects, 2D Canvas reached 100% exact local edits, compared with 55% for 1D slots and 15% for coordinate-shuffled Canvas. This supports only the narrow claim that visible 2D coordinates aided target routing in that protocol.

Strict autoregressive score was 2/20 for 2D and 20/20 for text, but it is confounded by operation-schema synonyms. Normalized diagnosis supports 17/20 2D target selection, while raw state maintenance did not match text. It is not evidence that Canvas is the best general representation.

The object-persistence scout supports a separate design principle: stable non-text identity channels can be rebound across changes. It does not establish 2D necessity, individual identity-channel necessity, or superiority over 1D slots.

## Gate 0: GPU Reassessment of M1 vs M4

Before any full internal Writer/Reader system, compare M1 and M4 on:

- REL and VALID tasks, not POS alone.
- Matched state capacity, trainable parameter count, and task records.
- Multiple seeds and a held-out test set.
- Training to convergence or an equal, pre-registered wall-clock budget, with learning curves.
- ID, long-horizon, board-size, and object-count extrapolation.
- Coordinate/adjacency shuffle, all-zero memory, and intervention selectivity.
- Compute: step time, total time, parameter count, and memory.

## Decision

- **Proceed to internal Writer/Reader:** M4 matches or beats M1 with reproducible 2D-specific extrapolation or intervention advantage after convergence.
- **Do not make Canvas the primary state format:** M4 still loses after convergence. Carry forward stable identity, separation, and local-update ideas into a 1D slot system instead.

No extra losses are added to M4 during Gate 0 unless the same addition is pre-registered and ablated across both architectures.
