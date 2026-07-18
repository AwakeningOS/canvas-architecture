# Coordinate-Required Canvas v1 Evaluation Report

Status: completed scout evaluation with blinded subagent continuers.

## Protocol Correction

Rotation and mirroring are not scored as simple degradation controls.

- Meaning-preserving transform: image and question transform together; answer should remain the same.
- Meaning-changing transform: image transforms while the question stays fixed; score against the transformed-coordinate answer.

The scorer reports transformed-answer accuracy separately from original-answer matching.

## VLM Input Rule

VLM-facing images are randomized PNG files only under `vlm_inputs_png/`.
SVG/HTML files are audit-only and must not be shown to evaluators.

## Results

| Condition | n | Transformed-answer accuracy | Original-answer match rate |
|---|---:|---:|---:|
| core | 12 | 1.00 | 1.00 |
| rotate_90_meaning_preserve | 12 | 1.00 | 1.00 |
| mirror_x_meaning_preserve | 12 | 1.00 | 1.00 |
| coordinate_shuffle | 12 | 1.00 | 0.42 |
| rotate_90_meaning_change | 12 | 1.00 | 0.75 |
| mirror_x_meaning_change | 12 | 1.00 | 0.67 |
| color_shuffle | 12 | 0.33 | 1.00 |

For examples where the transformed answer actually changed:

- `coordinate_shuffle`: 7/7 transformed-answer correct; 7/7 left the original answer.
- `rotate_90_meaning_change`: 3/3 transformed-answer correct; 3/3 left the original answer.
- `mirror_x_meaning_change`: 4/4 transformed-answer correct; 4/4 left the original answer.
- `color_shuffle`: 0/8 transformed-answer correct; 0/8 left the original answer.

## Interpretation

This scout is positive for direct use of coordinates. The blinded evaluators read the PNGs well enough to solve the original coordinate tasks and to track new answers after coordinate shuffle, rotation, and mirroring. This avoids the invalid inference that "accuracy dropped after transform, therefore coordinates were used"; here the transformed-coordinate answer was scored directly.

The color-shuffle condition failed. Evaluators treated visible colors as the queried color identities and did not reinterpret the shuffled color binding. That is a separate color-binding/control issue, not evidence against coordinate reading.

## Claim Limit

This is still a 12-task scout using subagent continuers, not a large external VLM benchmark. It supports: a multimodal reader can use textless PNG coordinate layouts for this fixed grammar. It does not yet show internal recursive Canvas superiority over vector or slot memory.
