# Gate C v2.1 Static Audit

No model was loaded or executed.

## train

- candidate total: 182
- per-class counts: {0: 21, 1: 26, 2: 29, 3: 30, 4: 29, 5: 26, 6: 21}
- required per class: 100
- minimum met: False
- class-count difference: 9

## validation

- candidate total: 70
- per-class counts: {0: 15, 1: 10, 2: 7, 3: 6, 4: 7, 5: 10, 6: 15}
- required per class: 20
- minimum met: False
- class-count difference: 9

## test

- candidate total: 1092
- per-class counts: {0: 126, 1: 156, 2: 174, 3: 180, 4: 174, 5: 156, 6: 126}
- required per class: 20
- minimum met: True
- class-count difference: 54

## Integrity

- duplicates: {'prompt': 0, 'problem': 0, 'cross_split_id': 0}
- leakage detections: 0
- few-shot overlaps: 0
- semantic errors: {'plain_step_mismatch': 0, 'step_arithmetic': 0, 'range': 0}
- structure violations: 0

## Decision

All stopping conditions PASS: **False**

Decision: **STOP_INSUFFICIENT_UNIQUE_SPACE**

The unique finite space is too small in Train and Validation. No balanced dataset was issued.
