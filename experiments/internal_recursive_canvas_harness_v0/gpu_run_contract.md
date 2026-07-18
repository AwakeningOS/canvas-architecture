# GPU Run Contract

Before the first real run:

1. Create the global `resume_guard` registry record before loading CUDA.
2. Copy and freeze `manifest.json` into the run output directory.
3. Implement `FrozenBackboneActivationSource` without changing `Memory`, task generation, or scoring.
4. Freeze the selected backbone. Only Writer, Reader, and any address projections may receive gradients.
5. Record model revision, tokenizer revision, hidden layer, dtype, seed, GPU model, parameter counts, scalar capacity, top-k, read/write cells, VRAM peak, and token time.
6. Execute every capacity-controlled baseline with the identical task records and answer head.

Do not begin a CUDA run from this folder without the registry entry.
