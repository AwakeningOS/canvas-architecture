# Gate C v2.5 Step Prompt Calibration

Date: 2026-07-19. Frozen before model execution.

This calibration tests three prompt formats sequentially on 14 dedicated
items. It is not a Translator, activation, or formal Preflight experiment.

## Data

Selection seed: `20260719`. Two items per answer class are selected from the
v2.4 unselected Train candidate pool. This keeps the old Preflight unused and
preserves unselected Validation-pool capacity for a future newly issued
Preflight. Selected IDs and hashes are frozen before execution.

Six depth-1 completed examples are fixed independently. Answers are spread
over `0,1,2,4,5,6`; operation directions are three positive and three
negative. They cannot overlap depth-2/3 dataset items.

## Fixed candidates

- A: six completed examples followed by a target ending at
  `Trace: start {start}, after operation 1:`.
- B: no examples; the same target Trace stub.
- C: six completed examples, the fixed instruction
  `Complete the trace below. Do not repeat the problem.`, and the same stub.

Each completed example demonstrates `after operation 1`, `after operation 2`,
and `Final answer`. Generation is greedy with a 192-token maximum.

Candidates are tried A, then B only if A fails, then C only if A and B fail.
No candidate D may be added. The first passing format is frozen; later
candidates and formal Preflight are not run.

## Pass criteria per candidate

- final answer extraction: 14/14
- input repetition: 0/14
- 192-token cap reached: 0/14
- correct final answer: at least 11/14
- each answer class correct: at least 1/2
- Trace compliance: at least 13/14
- operation-2 value and final answer consistency: at least 13/14

Passing A yields `PROMPT_A_PASS_FREEZE_FORMAT`; B and C use corresponding
letters. Failure of all three yields `STOP_NO_PROMPT_PASSED`.

Passing establishes only that the v1-style combination restored step
generation. It does not isolate whether few-shot examples or the Trace stub
caused the restoration.

