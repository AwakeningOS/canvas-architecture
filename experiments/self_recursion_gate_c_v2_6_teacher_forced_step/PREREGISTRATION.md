# Gate C v2.6 Teacher-Forced Step Preflight

Date: 2026-07-19. Frozen before model execution.

Free-form step generation is retired. This version compares two prompts at
the same final-answer position using direct logits over digit tokens 0..6.

- Plain gives the start and both operations.
- Step gives the exact value after operation 1 and asks only for operation 2.
- Both end with `Final answer: `, including one trailing space token.
- The Step intermediate is computed by the generator, not by the model.

This tests whether externally prepared step context creates a translatable
state. It does not test autonomous reasoning or self-recursion.

## Frozen data

Selection seed `20260719`; four items per answer class are selected from the
v2.4 unselected Validation pool. The old Preflight, v2.5 calibration items,
Train, Validation, Test, and all few-shot examples are excluded. IDs and
hashes are frozen before execution.

## Scoring audit

One item per answer class is audited before the 28-item run. For both Plain
and Step, candidate-digit logit argmax must equal an actual one-token greedy
generation. All seven paired items must pass or execution stops with
`STOP_SCORING_AUDIT_FAILED`.

## Preflight gates

- Plain correct: at least 14/28 and at least 1/4 in every answer class.
- Step correct: at least 23/28, at least 2/4 in every class, and no lower than Plain.
- Both correct: at least 14/28.

All gates yield `PREFLIGHT_PASS_MAY_REQUEST_FULL_COLLECTION`; otherwise
`STOP_PREFLIGHT_NOT_MET`. Passing does not authorize automatic collection.

One worker, hard limit eight minutes, per-item fsync, explicit resume support,
no hidden states, hooks, activation storage, Translator implementation, or
training.

