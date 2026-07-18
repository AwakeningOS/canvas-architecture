# Gate C v2.5 Step Prompt Calibration

This isolated experiment freezes 14 prompt-calibration items and sequentially
tests preregistered formats A, B, and C. It uses no old Preflight item and does
not run plain prompts, activations, Translator code, or formal Preflight.

```bash
python prepare_calibration.py
python run_calibration.py
```

The first passing format is frozen and later candidates are skipped. Existing
partial results require explicit `--resume`.

