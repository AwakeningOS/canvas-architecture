# Local Update Canvas v1

This is the first Canvas experiment that tests writing rather than reading.

Each episode starts with 6, 12, or 20 objects. An updater receives the current
representation and one Japanese update instruction. It must output only:

```json
{"target":"circle_stripe","operation":"move","value":"right"}
```

The deterministic editor, rather than the updater, changes the state and
renders the next representation. This makes a full redraw impossible and lets
the scorer separate the target edit from collateral changes.

Representations:

- `canvas_2d`: a spatial grid.
- `slots_1d`: objects in a fixed one-dimensional sequence, each with a small
  independent position marker.
- `text_table`: a compact JSON state table.
- `coordinate_shuffle`: the same grid but its display cells are permuted; it
  preserves object information while breaking screen-space locality.

The generated assets are oracle trajectories for teacher-forced updater tests.
`run_chain.py` additionally supports autoregressive evaluation: after each
predicted JSON edit, it re-renders the predicted state before the next request.

No result is claimed until blinded updater/reader responses have been scored.
