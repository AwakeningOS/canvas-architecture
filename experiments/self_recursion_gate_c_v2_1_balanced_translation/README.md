# Gate C v2.1 Balanced Translation

This isolated experiment defines a balanced, model-independent numerical
translation task. It does not modify or combine with the frozen movement
task.

Run generation and audit:

```bash
python generate_balanced_tasks.py
python audit_dataset.py
```

Both commands intentionally return exit status 2 when a preregistered gate
fails. The current finite space cannot supply the required unique balanced
examples, so `candidate_tasks.jsonl` is a frozen candidate inventory, not an
issued training/evaluation dataset. `balanced_tasks.jsonl` must not exist in
that state.

No file in this directory loads a model or implements a Translator. A clean
preflight may be requested only if the static report says
`MAY_REQUEST_CLEAN_PREFLIGHT`.

