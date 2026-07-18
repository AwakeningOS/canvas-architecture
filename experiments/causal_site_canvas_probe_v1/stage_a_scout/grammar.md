# Fixed Canvas Grammar

Canvas is machine-rendered, not model-generated.

## Layout

- x-axis: evidence order, left to right.
- y-axis: pseudo layer/stage, top to bottom.
- Each circle is one pseudo-site.
- Lines connect sites originating from the same evidence item.

## Visual Channels

- Area: causal usefulness score.
- Hue:
  - blue: supports the correct cause/action path
  - red: suppresses or contradicts the correct path
  - yellow: competing hypothesis
  - gray: distractor / low contribution
- Saturation: confidence in feature selection.
- Border:
  - solid black: affects cause
  - double border: affects cause and action
  - dashed: unstable or weak direction
- Labels: only E/C/A anonymous IDs. No answer text is written in the Canvas.

## Continuer Input

The Continuer receives:

- this grammar,
- Canvas image,
- E-ID legend,
- cause candidates C1-C3,
- action candidates A1-A3,
- question: choose cause and next check.

The Continuer does not receive the original diagnosis paragraph.
