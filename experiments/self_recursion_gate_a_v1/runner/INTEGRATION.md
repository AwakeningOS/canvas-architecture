# Qwen Gate B integration

`gate_b_qwen_plugin.py` is the only model-specific bridge. Each worker loads
the frozen Qwen model once in `init_worker()`. `process_item()` performs three
separately timed inference-only forwards and returns prompts, truths, four-way
answer logits, argmaxes, and layer-11 activations to the parent writer.

No model run is authorized by this integration alone. Required order remains:

1. One item with a 10-minute hard runner deadline.
2. Twenty items with 1, 2, and 4 workers while measuring actual aggregate CPU,
   RAM, temperature, throughput, checkpointing, and resume.
3. A projected 300-item runtime at or below 55 minutes.
4. Explicit user approval before the 300-item run.

The easy task has four positions and therefore four answer logits (`0`-`3`).
