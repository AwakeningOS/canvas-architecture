# Gate C v2.4 Clean Preflight

The seven-item scoring audit failed before the 28-item run began.

- Final scoring audit: 0/7 items passed both plain and step checks.
- Plain: 7/7 answers extracted; 7/7 greedy digits agreed with candidate-digit logit argmax.
- Step: 0/7 final answers extracted. All seven generations repeated the frozen input through the 192-token cap.
- Input answer leakage: 0/7.
- Digit tokenization: bare `0..6` use token IDs `15..21`; space-prefixed digits use token `220` followed by the corresponding bare digit token.
- Preflight results saved: 0/28.
- Train, Validation, and Test executed: 0 items.
- Hidden states, hooks, patching, Translator, and training: not used.

The first audit attempt exposed truncation; the second exposed an overly broad plain parser. Both corrections and all prior outputs are retained. The final audit used the corrected final-answer parser and unchanged frozen prompts.

Decision: **STOP_SCORING_AUDIT_FAILED**

The full clean preflight and subsequent collection are not authorized.
