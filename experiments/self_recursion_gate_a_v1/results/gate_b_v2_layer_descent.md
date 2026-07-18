# Gate B v2: Norm Audit, Positive Control, Layer Descent

5 trios (clean argmaxes differ).

## Norm audit (main run's noise displaced by ||h_rec||, value by ||h_don-h_rec||)

| Layer | mean ||h_rec|| | mean ||h_don-h_rec|| | noise/value displacement ratio |
|---|---:|---:|---:|
| 23 | 13.1 | 4.2 | 3.1x |
| 19 | 6.1 | 2.7 | 2.3x |
| 15 | 3.8 | 1.7 | 2.2x |
| 11 | 1.9 | 0.3 | 5.7x |

## Positive control (layer 23)

Patched digit logits vs donor clean logits: max abs diff 0.0000; argmax matches donor in 5/5.

## Layer descent (value patch, alpha toward donor / flips)

| Layer | alpha mean | flips to donor |
|---|---:|---:|
| 23 | 1.000 | 5/5 |
| 19 | 0.799 | 5/5 |
| 15 | 0.660 | 5/5 |
| 11 | 0.024 | 0/5 |
