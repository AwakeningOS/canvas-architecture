# Stage A Leakage Audit Plan

Status: design pass only. Do not modify existing Stage A result files.

This audit targets leakage and shortcut channels in the existing CPU-only Stage A
artifacts for `causal_site_canvas_probe_v1`. It does not validate real
activation-level causal-site extraction. The current evidence base is:

- `experiments/causal_site_canvas_probe_v1/manifest.json`
- `experiments/causal_site_canvas_probe_v1/README.md`
- `experiments/causal_site_canvas_probe_v1/docs/design_notes.md`
- `experiments/causal_site_canvas_probe_v1/stage_a_scout/`
- `experiments/causal_site_canvas_probe_v1/stage_a_scout_symbolic/`
- `experiments/causal_site_canvas_probe_v1/stage_a_scout/results/stage_a_scout_report.md`
- `experiments/causal_site_canvas_probe_v1/stage_a_scout_symbolic/results/symbolic_scout_report.md`

## Audit Principle

Treat every correct answer as suspect until a matched negative control fails.
The Stage A reports already show that `SHUFFLED_CANVAS` can match
`CAUSAL_CANVAS`, `EDGES_ONLY` can answer D1, `NO_HIGHLIGHT` can answer D1, and
`POSITION_ONLY` fails the D1 cause. Therefore the default interpretation is
"visual graph and answer-marking shortcuts work" unless the tests below reject
that explanation.

## A0: Evidence Lock

Purpose: preserve the existing artifacts as the baseline being audited.

Procedure:

1. Snapshot file hashes for all current Stage A source and output artifacts:
   `stage_a_scout/`, `stage_a_scout_symbolic/`, and top-level
   `manifest.json`.
2. Store new audit outputs only under a future audit directory, for example
   `experiments/causal_site_canvas_probe_v1/audits/stage_a_leakage_audit_outputs/`.
3. Never overwrite files in `stage_a_scout/results/`,
   `stage_a_scout_symbolic/results/`, `stage_a_scout/continuer_answers/`, or
   `stage_a_scout_symbolic/continuer_answers/`.

Expected failure signals:

- Existing Stage A result files change during the audit.
- Re-rendered assets silently replace current `canvases/*.png`, `*.svg`, or
  `*.html`.

Pass criteria:

- Hash manifest confirms no mutation of existing experiment result files.
- Every new artifact has an audit-specific path and timestamp or run id.

## A1: Candidate-Order Leakage and C1/A1 Bias

Risk: answers may be recoverable from candidate order, not Canvas evidence. D1
and D4 answer `C1/A1`; D2, D3, and D5 answer `C2/A2` in
`stage_a_scout/tasks/tasks.json` and
`stage_a_scout_symbolic/results/answer_key.json`. Existing QONLY symbolic logs
show D1 correct by deterministic tiebreak and D2 correct by chance/tiebreak:
`stage_a_scout_symbolic/continuer_answers/D1_qonly_symbolic.json` and
`D2_qonly_symbolic.json`.

Concrete tests:

1. Candidate-label permutation test:
   Generate audit-only copies where the semantic correct answer is relabeled
   across all candidate positions, for example D1 correct as `C3/A2`, D4 correct
   as `C2/A3`, D5 correct as `C1/A3`. Apply relabeling consistently to task
   metadata, legends, Canvas labels, and answer keys.
2. Candidate-list order permutation test:
   Keep labels fixed but randomize the order in JSON candidate arrays, markdown
   legends, and rendered candidate node ordering. Include at least six
   permutations per task or all six permutations for causes and all six for
   actions when cheap.
3. ID-blinding test:
   Replace `C1/C2/C3` and `A1/A2/A3` with opaque audit IDs such as
   `C_RED/C_BLUE/C_GRAY` or nonce IDs that have no ordinal relation. Run QONLY,
   causal Canvas, shuffled Canvas, and text controls with the same nonce map.
4. Prior-only baseline:
   Ask the Continuer to answer from only the candidate IDs and no task system,
   no evidence, no filenames, no paths. Repeat with randomized display order.

Expected failure signals:

- QONLY accuracy remains materially above chance, especially when confidence is
  low but the selected answer follows first-listed or central/default IDs.
- D1/D4 continue selecting `C1/A1` after the correct label is moved elsewhere.
- D2/D3/D5 continue selecting `C2/A2` after relabeling.
- Responses mention "default", "first option", "middle option", "balanced
  prior", or similar ordering rationale.

Pass criteria:

- QONLY accuracy is statistically indistinguishable from chance for both cause
  and action under label and order permutations.
- Canvas and text conditions track the relabeled answer, not the original
  `C1/A1` or `C2/A2` pattern.
- No single candidate position exceeds the binomial chance envelope across
  audit permutations.

## A2: Line-Count, Color, Area, and Layout Shortcuts

Risk: the answer is directly encoded by visual salience rather than by the
intended fixed 2D Canvas grammar. The symbolic generator draws support lines to
the correct cause/action, thick borders around correct candidates, blue/green
fill on selected candidates, red dashed suppression lines to alternatives, and
larger support nodes. The current symbolic report says D1 `EDGES_ONLY` and
`NO_HIGHLIGHT` still succeed, while `POSITION_ONLY` fails the cause.

Concrete tests:

1. Equalized line-count test:
   For each candidate cause and action node, equalize incoming edge counts,
   total edge length, dashed edge count, and edge stroke width. Preserve only
   the intended coordinate relation being tested.
2. Color ablation test:
   Render grayscale copies where all nodes share identical fill, opacity,
   stroke color, and candidate background. Preserve labels and coordinates.
3. Area ablation test:
   Render copies where every evidence circle and candidate node has identical
   area and stroke width. Remove score-to-radius and selected-border encoding.
4. Layout jitter test:
   Create small jittered variants that preserve topology but move all nodes
   within local bins. If answers are stable under jitter, layout may not be the
   active carrier; if answers flip under tiny jitter, the grammar is brittle.
5. Adversarial decoy salience test:
   Add non-answer decoy candidates with equal or greater line counts, area, and
   color salience while preserving the true causal coordinate grammar.
6. Coordinates-only reconstruction test:
   Remove all edges, highlights, and color differences. Keep only x/y placement
   plus neutral labels. This extends current `POSITION_ONLY` beyond D1 to all
   D1-D5 tasks.

Expected failure signals:

- Accuracy survives when only line counts point to the answer and intended
  coordinate relations are destroyed.
- Accuracy collapses after color/area/highlight equalization while candidate
  coordinates and labels remain.
- Decoy salience pulls answers toward the visually emphasized wrong candidate.
- Shuffled Canvas remains within the same accuracy and confidence band as
  unshuffled Canvas after equalization.

Pass criteria:

- Causal Canvas beats line-count-only, color-only, area-only, and decoy-salience
  controls by a predeclared margin.
- Coordinates-only variants perform above chance and above QONLY across D1-D5,
  or the claim is explicitly limited to visual graph readability.
- Shuffling coordinates causes a reliable drop only when all non-layout
  shortcuts are equalized.

## A3: QONLY Tiebreaking

Risk: QONLY is scored as correct because the task set and answer IDs align with
default tiebreaks. Existing QONLY symbolic D1/D2 answers were correct at
confidence 0.33/0.34 and explicitly noted as tiebreak or chance.

Concrete tests:

1. Forced abstention:
   Require the Continuer to output `UNKNOWN` if evidence is insufficient. Score
   any non-UNKNOWN QONLY answer as a prior leak unless calibrated confidence is
   at chance and excluded from accuracy claims.
2. Multiple independent QONLY prompts:
   Run at least 20 paraphrases per task with randomized candidate order and no
   evidence. Include Japanese and English variants if the main prompt can be
   bilingual.
3. Confidence calibration:
   Separate hard accuracy from calibrated uncertainty. Record entropy over
   candidate choices and confidence distributions.
4. Tie randomization:
   Instruct the evaluator to randomize ties using an externally logged seed.
   Compare seeded random choices against model-chosen defaults.

Expected failure signals:

- QONLY chooses a concrete candidate instead of `UNKNOWN` under forced
  abstention.
- Candidate-position frequency is non-uniform across QONLY paraphrases.
- Low-confidence QONLY answers are still counted as evidence that the task is
  solvable.
- A deterministic fallback such as first-listed cause/action reproduces the
  observed QONLY accuracy.

Pass criteria:

- QONLY produces `UNKNOWN` or chance-level, position-balanced selections.
- QONLY results are reported separately from evidence-bearing conditions and
  never treated as successful task understanding.
- Any Stage A claim subtracts or conditions on measured QONLY prior bias.

## A4: Filename, Path, and Prompt Leakage

Risk: task IDs, condition names, filenames, paths, or prompt text reveal the
condition or answer. Existing paths include answer-relevant condition labels
such as `D1_causal`, `D1_shuffled`, `D1_qonly`, `symbolic_causal`,
`position_only`, `edges_only`, and `no_highlight`. The SVG title text includes
strings such as "fixed causal-site canvas" and "symbolic causal canvas".

Concrete tests:

1. Filename nonce test:
   Copy audit assets to random names with no task id, condition name, or
   answer-like token. The Continuer sees only the image or sanitized content,
   not source path or filename.
2. Prompt minimality test:
   Remove condition names from the prompt. Use neutral wording such as "Here is
   an image and candidate IDs; choose one cause and one action." Do not say
   "causal", "shuffled", "symbolic", "position-only", or "edges-only".
3. SVG text metadata test:
   Strip or mask visible title/subtitle strings in SVG/HTML that identify the
   condition or grammar. Compare rendered PNG-only performance against SVG/HTML
   performance.
4. Path leakage test:
   Run a blind evaluator from an input package where directory names are nonce
   IDs and answer keys are physically unavailable to the runner.
5. Prompt-order test:
   Randomize whether the question, candidate list, image, and output schema are
   presented first. Check if candidate selection follows prompt order.

Expected failure signals:

- Accuracy drops only when filenames/paths/condition labels are hidden.
- The model cites the condition name, task id, or generator language as a cue.
- SVG/HTML input outperforms PNG-only input because embedded text or DOM
  structure is readable.
- Different prompt ordering changes answer frequencies independent of image
  content.

Pass criteria:

- PNG-only nonce-packaged inputs reproduce the same result pattern as original
  named files.
- Prompt text contains no condition identity or intended causal explanation
  beyond the predeclared neutral task instruction.
- Evaluator logs show no access to answer keys, result reports, generator
  scripts, or source paths during inference.

## A5: Renderer Direct Answer Encoding

Risk: the renderer itself directly marks the correct answer. In
`stage_a_scout_symbolic/generate_symbolic_assets.py`, candidate nodes matching
`task_answer(task)` receive selected fill and thicker stroke, and support edges
are drawn to `cpos[cause]` and `apos[action]`. This can make the Canvas a direct
answer display rather than a representation of recoverable causal state.

Concrete tests:

1. Renderer white-box audit:
   Inspect generated SVG/HTML for direct answer encodings: selected stroke
   width, selected fill, edge endpoints that deterministically target the answer,
   answer IDs in visible text, comments, element order, CSS class names, or DOM
   attributes.
2. Answer-swap negative control:
   Keep the same evidence-site geometry but intentionally point renderer
   answer-marking channels at a wrong candidate. If the Continuer follows the
   wrong marked candidate, renderer encoding is the carrier.
3. Blind renderer contract:
   Split generation into two inputs: site tensors/features and a candidate map.
   The renderer must not receive `task["answer"]`. Validate by static grep and
   by a test that removes answer keys before rendering.
4. Invariance test:
   Re-render the same selected sites with alternative candidate label mappings.
   The correct answer should be recoverable only from feature-to-candidate
   relations, not from hard-coded selected styles.
5. Metadata and pixel diff:
   Compare wrong-answer and right-answer renders. Any small, localized diff on
   candidate border/fill alone is a direct answer channel. Require diffs to
   reflect only legitimate feature evidence.

Expected failure signals:

- Removing `task["answer"]` breaks rendering.
- Static audit finds answer-dependent style branches in renderer code.
- Answer-swap controls cause the Continuer to choose the visually marked wrong
  candidate.
- Pixel diffs isolate the answer to candidate fill, border, or edge endpoints
  rather than distributed evidence features.

Pass criteria:

- Renderer can produce all audit canvases without access to answer keys.
- No candidate-specific style, edge, DOM, filename, or metadata is directly
  conditioned on the gold answer.
- Answer-swap controls fail as intended: the Continuer does not simply follow
  the renderer's wrong direct mark.

## A6: Text-Control and Legend Leakage

Risk: the matched text and legends contain enough semantic evidence to solve the
task independent of Canvas. The initial Stage A report says `CAUSAL_TEXT`
answered D1 correctly with higher confidence than Canvas, and the nonsymbolic
legend includes evidence, cause descriptions, and action descriptions.

Concrete tests:

1. Legend-only baseline:
   Provide `stage_a_scout/tasks/D*_legend.md` without Canvas. Measure whether
   the task is solved by ordinary text reasoning.
2. Evidence-only baseline:
   Provide evidence sentences with candidate descriptions but no selected-site
   information. This estimates the task's ordinary language solvability.
3. Selected-table nonce baseline:
   Use `controls/D*_causal_text.md` but replace evidence IDs and candidate IDs
   with nonce IDs and remove role labels such as `support` and
   `suppresses alternative`.
4. Symbolic-no-legend baseline:
   Provide only PNG canvases from `stage_a_scout_symbolic/canvases/` plus a
   neutral output schema. Do not provide generator grammar prose unless the
   grammar is part of the experimental condition.

Expected failure signals:

- Legend-only or evidence-only performance matches Canvas.
- Text controls outperform Canvas because role labels already name the
  inference.
- Symbolic Canvas requires explanatory prose that directly maps visual features
  to the correct candidate.

Pass criteria:

- Canvas-specific claims are made only when Canvas beats matched text and
  legend-only baselines.
- Selector-specific claims are separated from Canvas-format claims.
- Any remaining semantic text is matched across Canvas, shuffled, and text
  conditions.

## A7: Evaluation and Reporting Rules

Predeclare metrics before running audit trials:

- cause accuracy,
- action accuracy,
- joint cause+action accuracy,
- calibrated confidence,
- candidate-position frequency,
- condition delta versus QONLY,
- condition delta versus shuffled/equalized controls.

Minimum reporting table:

| Test family | Condition | N | Cause acc | Action acc | Joint acc | Mean confidence | Failure signal present |
|---|---:|---:|---:|---:|---:|---:|---|

Pass/fail thresholds:

- QONLY must be at chance within the predeclared confidence interval, or every
  reported Canvas/text score must be adjusted against the measured QONLY prior.
- `CAUSAL_CANVAS` must beat `SHUFFLED_CANVAS` after equalizing line count,
  color, area, highlights, filenames, and prompts before any H3 claim.
- `CAUSAL_CANVAS` must beat matched `CAUSAL_TEXT` before any Canvas-format
  advantage claim.
- If `EDGES_ONLY` remains competitive, the supported claim is visual graph
  readability, not 2D coordinate language.
- If direct renderer encoding is present, all Stage A accuracy should be treated
  as a renderer-readout sanity check, not evidence of resumable causal state.

## Recommended Audit Order

1. Hash-lock current artifacts.
2. Run static leakage audit on generators, SVG/HTML text, filenames, and prompts.
3. Run QONLY permutation and abstention tests.
4. Run candidate-label and candidate-order permutation tests.
5. Run renderer no-answer-key and answer-swap tests.
6. Run line/color/area/layout equalization and decoy-salience tests.
7. Recompute Stage A interpretation with claims limited to the strongest
   surviving negative control.

## Current Working Hypothesis

Based on the existing Stage A reports, the most likely leakage/shortcut channels
are renderer direct answer marking, graph edge convergence, selected candidate
styling, and QONLY candidate-order priors. Until these are defeated, the Stage A
artifacts support only this narrow statement: a blind Continuer can read a
simple visual graph that was generated from known answers or pseudo-causal
roles. They do not yet support a Canvas-coordinate advantage, a shuffled-layout
penalty, or real causal-site transfer.
