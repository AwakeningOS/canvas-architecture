# Coordinate-Required Canvas v1

This is the first CPU/GPU-free test aimed directly at the unresolved question:

> Can an LLM use 2D coordinates themselves as reasoning state?

The core Canvas forbids text, labels, arrows, and support/suppression edges. It uses only color, position, region, distance, and time-axis placement. The task prompt may explain the fixed visual grammar, but the image must not spell out the answer.

## Visual Grammar

- Canvas is a square coordinate field.
- Colored disks are objects.
- X position is horizontal location.
- Y position is vertical location.
- Pale background bands are regions.
- Small repeated disks show time steps from left to right.
- Disk size is confidence/weight only; it must not directly encode the answer.
- No text, arrows, candidate labels, or relation words are drawn inside the SVG.

## Task Families

- `direction`: decide whether one color is left/right/above/below another.
- `distance`: decide which object is nearest/farthest to a target.
- `region`: decide which region contains an object or whether two objects share a region.
- `temporal`: decide whether a colored object moved toward/away from another over time.
- `composition`: combine two coordinate facts, such as same-region plus relative direction.

## Transforms And Controls

- `coordinate_shuffle`: randomly permute object positions while keeping colors and task text.
- `rotate_90_meaning_change`: rotate coordinates only; score against the transformed-coordinate answer.
- `mirror_x_meaning_change`: mirror coordinates only; score against the transformed-coordinate answer.
- `rotate_90_meaning_preserve`: rotate coordinates and rotate the question relation together; answer should remain unchanged.
- `mirror_x_meaning_preserve`: mirror coordinates and mirror the question relation together; answer should remain unchanged.
- `color_shuffle`: permute colors while keeping coordinates.
- `qonly`: remove the image entirely.

Do not treat simple accuracy degradation under rotation or mirror as evidence of coordinate use. Measure both:

- transformed-answer accuracy: whether the model answers the new coordinate state correctly.
- answer-change tracking: whether the model changes the answer when the transformed state truly changes it.

A useful positive signal requires core and meaning-preserving transforms to score well, QONLY to stay near chance, and meaning-changing transforms to track the transformed answer rather than the original answer.

## Files

- `generate_coordinate_canvas_assets.py`: deterministic generator and SVG renderer.
- `tasks/tasks.json`: generated tasks and answer key metadata.
- `vlm_inputs_png/`: anonymized PNG files and VLM manifest. These are the only image files intended for VLM evaluation.
- `canvases/`: core and transformed SVG/HTML canvases for local audit only; do not feed these to VLMs.
- `controls/`: qonly and transform metadata.
- `results/answer_key.json`: compact answer key for evaluation.
- `score_vlm_responses.py`: scores JSONL VLM responses against transformed answers and separately reports original-answer matching.

## Current Status

Independent blinded-continuer evaluation has been run; see `results/evaluation_report.md` (transformed-answer accuracy 1.00 across core/shuffle/rotate/mirror, color_shuffle failed at 0.33).

**Audit caveat (2026-07-19):** `audits/run_leakage_audit.py` found no path/filename/field-level leakage in the evaluator-facing artifacts, but also found that `qonly` -- pre-registered in `results/pre_registered_protocol.md` as a required success-signal condition ("QONLY is near chance for each answer type") -- was never scored or reported in `results/evaluation_report.md`, even though per-task `controls/T*_qonly.json` files exist. The answer distribution is skewed toward `YES` (6/12 tasks), so a QONLY evaluator defaulting to the majority answer could score near 50% by chance alone. Treat the 1.00 transformed-answer accuracy claim as incomplete until QONLY is actually run and scored against this skew. See `audits/leakage_audit_outputs/audit_summary.md`.
