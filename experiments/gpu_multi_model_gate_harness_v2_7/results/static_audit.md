# GPU Multi-Model Harness Static Audit

- fresh items: 28; classes {0: 4, 1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4}
- prompt leaks: 0
- model weight files: 0

Gates: `{'fresh_28': True, 'balanced_4_per_class': True, 'unique_ids': True, 'unique_paths': True, 'manifest_overlap_zero': True, 'prompt_answer_leakage_zero': True, 'no_model_weights': True, 'real_adapter_disabled': True, 'no_automatic_gate_transition': True}`

All static gates PASS: **True**

No real model was downloaded, loaded, or executed.
