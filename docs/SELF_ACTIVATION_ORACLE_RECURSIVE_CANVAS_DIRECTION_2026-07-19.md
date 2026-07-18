# Self-Activation-Oracle Recursive Canvas: Direction Memo

## Thesis

The main proposal is not an external PNG diagram or a VLM/OCR loop. It is a learned, numeric recurrent state:

```text
current hidden state h_t
        -> learned self-state reader / Writer
        -> numeric Canvas C_(t+1) in R^(H x W x d)
        -> learned local Reader
        -> small residual injection into the backbone state
        -> next inference step
```

One minimal form is:

```text
C_(t+1) = Writer(h_t, C_t)
h'_t = h_t + alpha * Reader(C_(t+1))
```

The Canvas is not an overwrite of `h_t`. It supplies a bounded residual, so an immature Writer/Reader does not need to replace the frozen backbone's existing computation.

## Relation to Existing Work

The direction is motivated by work showing that internal activations can be read or decoded by appropriately trained models:

- [LatentQA](https://arxiv.org/html/2412.08686v2): train a model to answer questions about another model's internal activations.
- [Activation Oracles](https://alignment.anthropic.com/2025/activation-oracles/): train an activation-reading LLM to explain unseen internal states.
- [Anthropic introspection](https://www.anthropic.com/research/introspection): limited self-awareness of injected concept vectors.
- [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/): encode internal activations into language and reconstruct them.

These are evidence for the plausibility of *reading* latent state. They do not establish that self-written recurrent state improves reasoning, nor that a 2D layout is superior to 1D alternatives.

## What Makes It a Canvas

`C` is an `H x W x d` numeric tensor. Its positions are learned addresses for objects, time, hierarchy, causal roles, or unresolved state. Each cell holds a vector, not RGB values. The model directly reads and writes numerical cells; visualization is only a human-facing diagnostic.

2D is meaningful only if the Writer learns a relation-respecting placement and local reuse rule. A mechanical reshape of a vector has no architectural content.

## Core Hypotheses

1. A trained Reader can extract useful state from latent activations.
2. Writer/Reader recurrence can preserve and update useful long-horizon state while the token KV window remains short.
3. A learned 2D address layout can outperform same-capacity recursive vectors and 1D slots on local update, identity tracking, selective intervention, and extrapolation.

## Non-Claims and Constraints

- External PNG Canvas results do not test this architecture.
- External autoregressive Canvas exposes a warning: operation formatting, target selection, rebinding, and accumulated error are separate failure modes. Post-run diagnosis found strong 2D target routing but a schema-format confound and no advantage over text; internalization removes image recognition but does not automatically solve the remaining modes.
- TACM Stage 1.5 has already produced a provisional M4 2D-vs-M1 1D RED. Gate 0 in `INTERNAL_CANVAS_REEVALUATION_GATE_2026-07-18.md` must be passed before a complex Writer/Reader system is treated as justified.
- Causal attribution/activation patching are research-time validation tools, not a per-token production operation.

## Implementation Direction After Gate 0

Use the common internal-memory Harness. Freeze the backbone initially; train only Writer, Reader, and small address projections. Keep Canvas access sparse and observable: top-k writes, top-k reads, no whole-Canvas reconstruction, no dense all-cell Reader attention, and recorded per-step cells read/written.

The research question is not whether activations can be visualized. It is whether a self-activation-reader plus a persistent, learned spatial numeric state produces a causal and compute-justified improvement over capacity- and compute-matched vector, slot, and KV baselines.

## Provenance

User research-direction memo, recorded 2026-07-19. Linked papers are motivating sources; their individual claims should be re-verified against the primary documents before use in a formal paper.
