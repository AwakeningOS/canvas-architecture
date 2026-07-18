# Gate B v2 Preflight

Status: **PASS**

- unique trios: 29 (min 20) -> PASS
- scoring audit: greedy-in-candidate-set 1.00, variant prefix_space (counts {'prefix_space': 20}) -> PASS
- preconditions on 20 trios -> PASS

| Metric | Rate | Threshold |
|---|---:|---:|
| truth_differs | 1.000 | 1.00 |
| recipient_correct | 0.850 | 0.75 |
| donor_correct | 0.850 | 0.75 |
| both_correct | 0.750 | report only |
| argmax_differs | 0.800 | 0.60 |
