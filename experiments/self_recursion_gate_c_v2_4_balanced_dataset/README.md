# Gate C v2.4 Balanced Dataset

This directory freezes the balanced dataset selected from the successful
`N=15, M=14` feasibility space.

```bash
python generate_dataset.py
python audit_dataset.py
```

`balanced_dataset.jsonl` contains Train, dedicated Preflight, Validation,
and Test records. Ground-truth fields and step targets are stored for scoring
but are not embedded in model-facing prompts. Every unused candidate is kept
in `unselected_candidates.jsonl`.

The dataset may proceed to a separately approved 28-item clean preflight only
when `results/static_audit.json` says
`DATASET_FROZEN_MAY_REQUEST_PREFLIGHT`. This version performs no model work.

