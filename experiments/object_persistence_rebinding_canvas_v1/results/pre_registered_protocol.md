# Object Persistence / Rebinding Canvas v1 Protocol

## Purpose

Test whether a reader can use non-text persistent ID channels to track objects through Canvas time evolution.

## Original Primary Metric

Transformed-state answer accuracy from update-after PNGs.

## Post-hoc Correction (2026-07-18)

`identity_shuffle` is a meaning-changing final-state transformation: the
shape+pattern identity binding changes. Its score therefore requires a
separate transformed-identity answer key. The original v1 key incorrectly
reused the core answer. Reports now show both `transformed_answer_accuracy`
and `original_answer_match`; only the former measures following the exchanged
identity.

`pattern_removed` and `color_only` leave some original questions referring to
removed identity channels. Those rows are not valid tests of channel necessity
or of a reader's transformed-state accuracy. They remain diagnostic artifacts,
not inferential controls.

## Controls

- `core`: identity channels intact.
- `pattern_removed`: internal patterns removed; shape/color/position remain.
  Shape and color alone already disambiguate all 4 base objects, so this
  condition tests sufficiency of the surviving channels, not pattern
  necessity (see `shape_color_uniform` for the necessity test).
- `identity_shuffle`: final-state identity patterns swapped between objects.
- `color_only`: all objects share the same shape/pattern; color remains.
  This validly tests necessity of shape+pattern jointly.
- `shape_color_uniform` (added 2026-07-19): all objects share the same
  shape+color (square+red); pattern remains the only distinguishing channel
  besides position. This is the complement `pattern_removed` could not
  provide, and is the first condition that can support a pattern-necessity
  claim. Excludes the `color_change`/`color_change_move` tasks (P02, P10),
  since uniformizing color erases their tested signal.
- `qonly`: no image.

## Success Signal

Exploratory positive if:

- core identity tracking >= 75%.
- crossing and color-change families remain above chance.
- pattern_removed or identity_shuffle reduces identity questions.
- non-target preservation questions remain high.

## Failure Signal

No object-persistence evidence if:

- answers follow color or final position rather than shape/pattern identity.
- identity_shuffle does not alter answers on identity questions.
- non-target object states are not preserved.

## Claim Limit

This is an external visual-state scout, not internal recursive Canvas training.
