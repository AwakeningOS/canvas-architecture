# Gate C v2.6 Teacher-Forced Step Preflight

The scoring audit stopped execution before the 28-item run.

- Scoring audit: 6/7 paired class items passed.
- Plain candidate argmax versus one-token greedy: 7/7 matched.
- Step candidate argmax versus one-token greedy: 6/7 matched.
- Failure: on the class-2 audit item `g24_5d7fc4a55ed98db643e6`, Step candidate argmax within 0..6 was `1`, while unrestricted one-token greedy generated out-of-range token `7` (token ID 22).
- Saved 28-item results: 0/28.
- Runtime: 7.69 seconds internal wall time; 10.61 seconds outer wall time.
- Process CPU utilization: 568.8% internal; 446% outer measurement.
- Residual experiment processes: 0.

The mismatch is substantive: restricting scoring to 0..6 would conceal the
model's preferred out-of-range answer. No scoring rule or prompt was changed
after observing the result.

Decision: **STOP_SCORING_AUDIT_FAILED**

No hidden states, hooks, activation collection, Translator implementation,
training, or automatic next stage was run.
