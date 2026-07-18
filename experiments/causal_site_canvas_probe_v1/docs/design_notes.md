# Design Notes

This experiment separates two questions:

1. Does causal internal-site selection preserve more resumable state than magnitude/random/bottom site selection?
2. Given the same selected site information, does a 2D Canvas add value over a matched short text/table?

Do not conflate H1 success with Canvas success. If `CAUSAL-CANVAS` beats random/magnitude but not `CAUSAL-TEXT`, the supported claim is causal selector utility, not Canvas Architecture.

## Unit Of Extraction

v1 does not claim semantic features. The unit is `layer x input-token-position causal site`.

## Primary Intervention

Use counterfactual activation patching as primary. Matched mean replacement and zero ablation are supplemental reliability checks.

## Canvas Grammar

- x-axis: input order / time
- y-axis: layer
- cell area: causal score
- hue: pushes or suppresses correct answer
- saturation: agreement across intervention methods
- border: cause/action/both
- lines: same-observation sites across layers
- dotted line: unstable direction

## No-Run Reminder

This directory is a scaffold only until the user explicitly asks to implement after design freeze/GPU return.
