# Gate C v2.4 Balanced Dataset Static Audit

No model was loaded or executed.

- train: 700 total; classes {0: 100, 1: 100, 2: 100, 3: 100, 4: 100, 5: 100, 6: 100}; structures [['+', '-'], ['-', '+']]
- preflight: 28 total; classes {0: 4, 1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4}; structures [['+', '+'], ['-', '-']]
- validation: 245 total; classes {0: 35, 1: 35, 2: 35, 3: 35, 4: 35, 5: 35, 6: 35}; structures [['+', '+'], ['-', '-']]
- test: 140 total; classes {0: 20, 1: 20, 2: 20, 3: 20, 4: 20, 5: 20, 6: 20}; structures [['+', '+', '-'], ['+', '-', '+'], ['-', '+', '-'], ['-', '-', '+']]

- duplicates: {'ids': 0, 'calculation_paths': 0, 'model_prompts': 0, 'selected_unselected_ids': 0, 'selected_unselected_paths': 0}
- leakage detections: 0
- few-shot overlaps: 0
- unselected candidates retained: 13391
- semantic/step/range errors: 0/0/0
- hash errors: 0

All static gates PASS: **True**

Decision: **DATASET_FROZEN_MAY_REQUEST_PREFLIGHT**
