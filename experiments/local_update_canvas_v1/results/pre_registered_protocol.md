# Local Update Canvas v1 Protocol

## Primary question

Can a reader/updater maintain state through repeated one-object edits while
leaving the oracle non-target objects unchanged?

## Update contract

The updater receives one state representation and one instruction. It emits one
JSON edit. It cannot return an image or a complete rewritten state. The
deterministic editor validates and applies the edit.

## Measures

- target selection accuracy
- operation accuracy
- attribute-value accuracy
- exact edit accuracy
- non-target preservation: fraction of oracle non-target objects matching after
  the predicted edit
- full-state accuracy

Autoregressive runs use the updater's edited state as the next input; the
teacher-forced asset set is reported separately.

## Conditions

`canvas_2d`, `slots_1d`, `text_table`, and `coordinate_shuffle` run on the
same seeded episodes: 6 objects/5 edits, 12 objects/10 edits, and 20
objects/20 edits.

## Interpretation boundary

The deterministic editor can guarantee locality once a correct JSON command is
chosen. It does not by itself prove that an internal neural Canvas performs
local writing. A Canvas advantage requires better updater/reader outcomes than
all three matched baselines, especially at larger object counts and under
autoregressive accumulation.
