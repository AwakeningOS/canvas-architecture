# Gate C v1 smoke summary

Items 3, clean accuracy 0.667.

| Condition | fixed | broken | net | adoption |
|---|---:|---:|---:|---:|
| c2_a0.5 | 1 | 1 | +0.000 | - |
| c3_a0.5 | 1 | 2 | -0.333 | 0.00 |
| c4_a0.5 | 1 | 1 | +0.000 | 0.00 |
| random_a0.5 | 0 | 1 | -0.333 | - |
| c2_a0.25 | 1 | 1 | +0.000 | - |
| c2_a1.0 | 1 | 1 | +0.000 | - |
| text | 1 | 1 | +0.000 | - |

Verification: {'n_checked': 3, 'alpha0_exact_vs_now': 3, 'self_exact_vs_now': 3, 'alpha0_exact_vs_stored_clean': 3}
Max |random-C2| distance mismatch: 0.00e+00

smoke mode (3 items < 100): facts only, pre-registered criteria not evaluated
