# Causal Site Canvas Probe v1

Status: **GPU causal-site extraction not started / CPU Stage A scout partially run**.

Instruction source:

- `prompts/causal_site_canvas_probe_v1_instruction_ja.md`

The instruction explicitly says:

- draft before design freeze
- implement after GPU availability returns
- do not implement or execute at the current time

The full causal-site experiment remains unimplemented. A CPU-only Stage A scout was added under `stage_a_scout/` using synthetic diagnosis tasks and pseudo-causal features.

## Core Question

Can causal internal sites from a Thinker model be selected and rendered into a fixed 2D Canvas so that a separate multimodal Continuer can resume diagnosis better than from non-causal sites or matched text?

## Main Hypotheses

- H1: causal site selection beats magnitude/random/bottom site selection.
- H2: fixed 2D Canvas beats matched short text for the same site information.
- H3: coordinate/connection shuffling reduces Canvas usefulness.

## Current Next Step

Do not run GPU/full causal extraction. When the user explicitly resumes this experiment after GPU access/design freeze:

1. Build dev-only synthetic diagnosis generator.
2. Validate QONLY and TRANSLATE leakage checks.
3. Select Thinker model and target layers.
4. Freeze scout manifest before any test evaluation.

## Stage A Scout

- Directory: `stage_a_scout/`
- Report: `stage_a_scout/results/stage_a_scout_report.md`
- Scope: synthetic tasks, fixed Canvas grammar, pseudo-causal sites, shuffled Canvas, causal text control.
- D1 smoke result: CAUSAL_CANVAS, SHUFFLED_CANVAS, and CAUSAL_TEXT all answered correctly. CAUSAL_TEXT had higher confidence. This supports representation usability, not Canvas-specific advantage.
