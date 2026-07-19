# Gate C v2.6 Teacher-Forced Step

This experiment removes free-form generation. It scores digit candidates
directly after a shared `Final answer: ` position. The Step prompt supplies
the program-computed first intermediate and asks the model only for the final
operation.

```bash
python prepare_preflight.py
python run_preflight.py
```

Only the newly frozen 28-item preflight is used. No activations or Translator
code are present, and passing does not automatically authorize collection.

