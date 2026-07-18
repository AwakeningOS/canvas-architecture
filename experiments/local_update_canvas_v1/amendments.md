# Amendments

## 2026-07-18: Command-leakage correction before valid scoring

The first generated command grammar named `target`, `operation`, and `value`
directly in natural language. Blind updater pilots returned the same edits for
all representations, demonstrating that the state representation was not
needed. Those responses are not saved as results and must not be scored.

The regenerated grammar names the target only through a state-dependent spatial
description: top-left, bottom-right, rightmost, or immediately right of a named
anchor. The updater must inspect the current representation to resolve the
target ID. Operation and new value remain explicit by design; the experiment is
about target selection and local state preservation, not language parsing.

## 2026-07-18: 20-object inventory correction before 20-object interpretation

The initial generator had 4 shapes x 3 patterns, so `n20_t20` silently created
only 12 objects. All `n20_t20` outputs from that version are invalid and must
not be interpreted. The ID inventory is now 4 shapes x 5 patterns. The 6- and
12-object episodes retain their original first 12 IDs; only the 20-object
condition requires rerunning.

The first 20-ID expansion changed the ordering of the original 12 IDs, which
also changed the already-evaluated 6/12 trajectories. The inventory is now
ordered as the original 12 identities followed by eight additional identities.
This restores the original 6/12 trajectories. The 20-object condition must be
generated and evaluated again under this final inventory.

## 2026-07-18: Non-semantic visual label normalization

Some blinded readers named the diagonal pattern `slash` rather than its
canonical output token `diag`. The scorer normalizes only `_slash` to `_diag`.
It does not normalize target selection, operation, direction, color, size, or
quantity.
