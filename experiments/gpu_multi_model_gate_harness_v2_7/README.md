# GPU Multi-Model Gate Harness v2.7

The current harness is fake-only. Real adapter loading is deliberately
disabled until GPU recovery, model selection, frozen thresholds, and explicit
GO.

```bash
python prepare_fresh_preflight.py
python audit_harness.py
python -m unittest discover -s tests -v
python run_gate0.py --config configs/fake_smoke.yaml --smoke
```

Real model configs must use a filesystem-safe unique `model_key`; outputs are
isolated under `results/models/<model_key>/gate0/`. A smoke marker is required
before a non-smoke run, existing output requires `--resume`, and no runner
starts Gate A/B/C.

The fresh set uses unused depth-3 Test-pool candidates because unused
Validation class 6 was exhausted by earlier frozen experiments. This choice is
recorded in the manifest and must remain identical across compared models.

