# Object Persistence / Rebinding Canvas v1

This scout tests the next question after coordinate reading:

> Can a Canvas preserve object identity while the object moves or changes?

Color is treated as a mutable attribute. Persistent identity is encoded by non-text visual channels:

- shape
- internal pattern

The VLM-facing input is randomized PNG only. SVG/audit artifacts are not used for evaluation.

## Event Families

- `move_only`: one object changes position while identity and color remain.
- `color_change`: one object keeps identity and position but changes color.
- `crossing`: two objects swap or cross positions; identity must follow shape/pattern, not location.
- `attribute_update`: one object changes size while other state remains.
- `hide_reappear`: one object disappears behind an occluder and reappears elsewhere.
- `adjacent_separate`: two identities become adjacent or separated.

## Questions

Each task asks one of:

- which final object is the same identity as a given initial object
- what changed
- what did not change
- whether unrelated objects preserved their state

## Success Signal

Positive scout signal requires:

- high identity tracking when color changes
- high tracking through crossing
- ability to report unchanged attributes
- QONLY near chance
- degradation when internal patterns are removed or identity channels are shuffled

## Current Status

Core evaluation was positive (10/10), but the original `identity_shuffle`
analysis reused the core answer key after a meaning-changing ID exchange. The
scorer now records both transformed-identity accuracy and original-answer
match. The v1 `pattern_removed` and `color_only` controls are question/image
mismatched and do not test identity-channel necessity.
