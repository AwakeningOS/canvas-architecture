# Scoring Audit Amendments

## Attempt 1: stopped before the 28-item run

- Result: 0/7; `STOP_SCORING_AUDIT_FAILED`.
- All plain generations reached the 12-token cap during explanatory text.
- All step generations reached the 72-token cap while repeating or beginning
  the task text.
- No answer digit was generated, so candidate-logit/greedy agreement could
  not be evaluated.
- Input answer leakage was 0/7.
- Tokenization was successfully audited: bare digits `0..6` are single tokens
  `15..21`; space-prefixed forms are a space token `220` followed by the same
  bare digit token.

This was an output-truncation failure, not an observed disagreement between
greedy output and candidate logits. The frozen prompts, items, parsing rules,
token IDs, sampling setting, and split remain unchanged. The only correction
before restarting the seven-item audit is increasing `max_new_tokens` from
12 to 96 for plain and from 72 to 192 for step. The 28-item run still has zero
saved results.

## Attempt 2: stopped before the 28-item run

- Result: 0/7; `STOP_SCORING_AUDIT_FAILED`.
- Plain generated a correct final calculation result in all seven inspected
  strings. The generic "first standalone digit" parser incorrectly selected
  the numbered-list marker `1.` rather than the stated final result.
- Step generated no extractable answer in all seven cases. At the 192-token
  cap it was still repeating the frozen input text.
- Input answer leakage remained 0/7.

The plain parser is corrected to accept only a digit following `final result
is` or `Answer:`. The step parser remains restricted to `Final answer:` as
preregistered. Prompts, items, token IDs, generation caps, and all other
conditions remain unchanged. The seven-item audit is restarted from the
beginning; the 28-item run still has zero saved results.
