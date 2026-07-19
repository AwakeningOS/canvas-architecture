# GPU Multi-Model Gate Harness Plan

## Scope

This harness compares future GPU models under frozen, model-independent
conditions. The 0.8B model is retired from further experiments. No real model
is downloaded or executed in this version.

## Gate sequence

### Gate 0: task understanding

Run only the frozen fresh 28-item set and record Plain/Step accuracy, per-class
accuracy, out-of-range rate, both-correct count, input-repetition rate,
throughput, latency, and VRAM. Gate 0 never launches a later gate. Numerical
pass thresholds must be preregistered for the chosen model campaign and
approved separately; absent thresholds produce no pass claim.

### Gate A: readout

Test whether a later answer can be predicted from internal state. Requires a
separate protocol and explicit GO.

### Gate B: transplantation

Test whether swapping internal state moves the answer toward the donor.
Requires independent approval; Gate A success does not authorize it.

### Gate C: translation

Test a small Plain/Step state translator. Requires independent approval and
does not follow automatically from Gate B.

## Adapter boundary

Experiment runners depend only on `ModelAdapter`: load, next-token scoring,
activation capture, activation patching, metadata, and unload. Real-model
implementations are future plugins. The current repository supplies only the
abstract boundary and a fake adapter; activation methods are never called by
Gate 0.

## Operational controls

- one fsync record per item and strict corrupt-JSONL rejection
- explicit resume and hard monotonic deadline
- smoke marker required before a non-smoke Gate 0 run
- model-specific result directory derived from a safe model key
- frozen item count and estimate printed before model load
- model weights excluded from outputs and git
- no automatic transition between gates
- residual-process check recorded at handoff

## Current stopping point

The harness, frozen fresh set, static audit, and fake tests may be completed.
Real downloads, forwards, activations, J-lens, and Translator work remain
prohibited pending GPU availability and explicit authorization.

