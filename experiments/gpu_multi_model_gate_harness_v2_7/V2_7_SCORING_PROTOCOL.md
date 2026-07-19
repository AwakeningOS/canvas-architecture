# Gate v2.7 Next-Token Scoring Protocol

## Primary decision

The primary answer is the token selected by greedy argmax over the full model
vocabulary at the frozen answer position. The scorer decodes that token once.
It does not search later text for a convenient digit.

- After trimming surrounding Unicode whitespace, exactly `0` through `6` is
  an in-range answer.
- `7` or higher, a negative sign/number, letters, punctuation, an empty or
  whitespace-only token, and any other decoded value are out-of-range errors.
- A space-prefixed digit such as `" 3"` is valid after whitespace trimming.
- A multi-token number is not reconstructed. Only the first greedy token is
  the primary observation. If it is not itself exactly 0..6 after trimming,
  it is out of range. No second token is requested to rescue it.

The argmax restricted to candidate digit tokens 0..6 is saved only as a
diagnostic. It may disagree with the full-vocabulary greedy token. No equality
gate is imposed, and the restricted answer never replaces an out-of-range
primary answer.

## Seven-item audit

Before a real Gate 0 run, one frozen item per answer class records:

- greedy token ID and exact decoded representation
- normalized decoded token and whitespace handling
- tokenizer encodings of bare and space-prefixed digits
- whether a numeric surface would require multiple tokens
- primary in-range/out-of-range classification
- restricted 0..6 argmax and its logits

The audit verifies serialization and classification, not that the model must
remain in range. Out-of-range behavior is preserved as data.

## Prohibited scoring behavior

Do not clamp, round, modulo-map, search later tokens, reinterpret arbitrary
text, or replace the primary answer with the restricted candidate argmax.

