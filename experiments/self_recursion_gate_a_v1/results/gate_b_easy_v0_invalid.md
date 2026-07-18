# Gate B Easy v0: Invalid Precondition Dataset

The v0 precondition result must not be used to decide whether activation patching is informative.

## Audit

Across all 300 generated trios:

| Metric | Rate |
|---|---:|
| Recipient and value-donor true answers differ | 1.00 |
| Recipient argmax is correct | 1.00 |
| Value-donor argmax is correct | 0.00 |
| Both argmaxes are correct | 0.00 |
| Recipient/value-donor argmaxes differ | 0.00 |

The old summary reported recipient accuracy only. Thus its `1.0` accuracy and `0.0` disagreement are not a logical contradiction, but they are an invalid precondition measurement for donor-value patching.

The original generator allowed the recipient's instructed move to fail while the donor's opposite move succeeded. This created an asymmetric shortcut: copying the initial position answered the recipient but not the donor.

## Required Repair

The repaired generator requires both recipient and donor moves to change A's position and records recipient accuracy, donor accuracy, both-correct rate, truth-difference rate, and argmax-disagreement rate. Before any patching, it must publish these rates over **all generated pairs**. No output-conditioned pair filtering is permitted for the primary result.

The first ten readable prompt/truth/logit/argmax examples are retained in `gate_b_easy_precondition_audit.json`.
