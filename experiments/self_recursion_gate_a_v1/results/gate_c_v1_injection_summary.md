# Gate C v1 injection summary

Items 126, clean accuracy 0.508.

| Condition | fixed | broken | net | adoption |
|---|---:|---:|---:|---:|
| c2_a0.5 | 2 | 25 | -0.183 | - |
| c3_a0.5 | 6 | 20 | -0.111 | 0.07 |
| c4_a0.5 | 5 | 16 | -0.087 | 0.11 |
| random_a0.5 | 6 | 5 | +0.008 | - |
| c2_a0.25 | 2 | 13 | -0.087 | - |
| c2_a1.0 | 8 | 20 | -0.095 | - |
| text | 54 | 5 | +0.389 | - |

Verification: {'n_checked': 11, 'alpha0_exact_vs_now': 11, 'self_exact_vs_now': 11, 'alpha0_exact_vs_stored_clean': 11}
Max |random-C2| distance mismatch: 3.58e-07

C2 net 95% CI: [-0.25396825396825395, -0.1111111111111111]

- S1_fixed_gt_broken: NOT MET
- S2_net_ge_0.05: NOT MET
- S3_above_random: NOT MET
- S4_distinct_from_wrong_donor: MET
- S5_bootstrap_ci_lower_gt_0: NOT MET
- S6_alpha0_and_self_exact: MET

Gate C pass: **False**

Latent injection did not beat the text baseline: it worked (if criteria met) but was not shown to be advantageous over text.
