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
match.

### Necessity-control fix (2026-07-19)

The v1 `pattern_removed` and `color_only` controls were question/image
mismatched: both reused the `core` question, which names the query object by
shape+pattern even in conditions where the image no longer shows one of those
channels. Beyond wording, the four base objects (A-D) also have mutually
distinct shapes AND distinct colors, so removing only the pattern channel
(`pattern_removed`) can never demonstrate pattern is *necessary* -- shape and
color alone already disambiguate every object, regardless of question
wording. `generate_object_persistence_assets.py` now:

- rewrites the question per condition to name only the channel(s) that
  remain distinguishing (`pattern_removed` -> shape+color; `color_only` ->
  color only, since shape+pattern are uniformized to circle+ring),
- adds a fifth condition, `shape_color_uniform` (shape+color uniformized to
  square+red), which is the missing complement that isolates pattern as the
  *only* remaining distinguishing channel -- this is the first condition
  that can actually support a pattern-necessity claim,
- excludes `color_change`/`color_change_move` tasks (P02, P10) from
  `shape_color_uniform`, since forcing color uniform would erase the very
  color-change signal those questions test,
- records a `condition_note` per answer-key entry stating exactly what each
  (task, condition) cell can and cannot support.

This is a scoped fix: it isolates which of shape/pattern/color/position is
necessary for identity tracking. It is not a claim about 2D Canvas advantage
over other representations (see `docs/CANVAS_VS_VECTOR_DECISION_MEMO.md` for
that separate question).

Assets have been regenerated (48 PNGs across 5 conditions). The existing
`results/evaluation_report.md` `pattern_removed`/`color_only` rows (0.80/0.80)
were scored against the old, invalid question wording and should be treated
as superseded, not re-interpreted under the new questions. A fresh blinded
evaluation against the regenerated `vlm_inputs_png/` has not yet been run.
