# Internal Recursive Canvas Harness v0

CPU-only fake-tensor contract test for a future GPU experiment. It deliberately makes no claim about an LLM or learned memory.

Run:

```bash
../../.venv/bin/python run_fake_contract.py --outdir results --steps 50
```

All four conditions store 16,384 scalars. The capacity-matched recursive vector is globally updated/read, while slots and Canvas are top-k local; this is intentionally a *capacity* control, not a computation control. The GPU experiment must report both controls separately.
