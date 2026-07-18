# Gate C v2.2 Range Feasibility

This directory contains only a static enumeration study. It tests whether
widening the allowed start/intermediate range, while keeping final answers
0..6, operation magnitudes 1..10, and the v2.1 structure split fixed, can
meet the preregistered class minima.

```bash
python count_range_feasibility.py
```

Exit status 2 means no allowed range can satisfy every minimum under the
fixed rules. No model or Translator code is present and no dataset is issued.

