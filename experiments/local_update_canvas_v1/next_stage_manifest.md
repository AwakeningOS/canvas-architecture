# Post-AR Follow-up Manifest

Frozen after the first autoregressive run and before either follow-up is evaluated.

## Unknown-size local-rule test

- Train/demonstrate local move and collision rules only on a 4x4 board.
- Evaluate without changed prompts on 6x6 and 8x8 boards.
- Compare `canvas_2d`, `slots_1d`, `text_table`, and `coordinate_shuffle`.
- Score target edit accuracy, non-target preservation, and final all-object reconstruction.
- A Canvas result counts only when it exceeds both slots and text table at the same object count and uses the transformed board's correct answer.

## AITOAI state-contamination test

- Generate a fixed event log of named entities, commitments, quantities, and explicit corrections.
- Compare a recursively rewritten prose summary with a deterministic object-state Canvas update.
- Blind Reader sees only the final representation.
- Score current-state accuracy, stale-fact rate, contradiction count, unsupported-fact count, and entity conflation.
- The deterministic Canvas editor is an external state-management baseline, not evidence that an LLM learned an internal Writer.

## Guardrails

- The original event log is not provided to the final Reader.
- All visual inputs are anonymous PNGs; no SVG, HTML, filenames, or embedded metadata are exposed to a Reader.
- Meaning-changing transforms receive transformed answer keys.
- Any text-table win is reported as a negative result for this external Canvas grammar.
