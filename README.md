# CanvasArchitecture

Project workspace for Canvas Architecture / TACM experiments, models, datasets, reports, papers, and documentation.

## Current Seed Result

- Report: `reports/tacm_stage1_micro_review_validation_2026-07-18.md`
- Reproduction script: `experiments/tacm_stage1_micro_experiment.py`
- Stage 1.5 report: `reports/tacm_stage1_5_minigrid_state_r2_2026-07-18.md`
- Stage 1.5 instruction: `docs/tacm_stage1_5_executable_canvas_experiment_instruction_ja.md`
- Stage 1.5 evaluator: `experiments/tacm_stage1_5_minigrid_eval.py`
- Stage 1.5 support code: `experiments/mgs.py`, `experiments/mgs_models.py`, `experiments/mgs_train.py`, `experiments/mgs_driver.py`
- Git ignore rules: `.gitignore`
- Python environment: `.venv` with dependencies listed in `requirements.txt`
- Stage 1.6 CPU scout script: `experiments/tacm_stage1_6_cpu_scout.py`
- Stage 1.6 CPU scout report: `reports/tacm_stage1_6_cpu_scout_rel_v1_2026-07-18.md`
- Self-observation canvas probe v1: `experiments/self_observation_canvas_probe_v1/`
- Canvas vs vector decision memo: `docs/CANVAS_VS_VECTOR_DECISION_MEMO.md`
- Internal recursive Canvas design guidelines: `docs/INTERNAL_RECURSIVE_CANVAS_DESIGN_GUIDELINES.md`
- Self-Activation-Oracle recursive Canvas direction: `docs/SELF_ACTIVATION_ORACLE_RECURSIVE_CANVAS_DIRECTION_2026-07-19.md`
- Coordinate-required Canvas v1: `experiments/coordinate_required_canvas_v1/`
- Stage A leakage audit plan: `experiments/causal_site_canvas_probe_v1/audits/stage_a_leakage_audit_plan.md`
- Canvas grammar competition v1 scaffold: `experiments/canvas_grammar_competition_v1/`
- GPU activation Canvas skeleton v1: `experiments/gpu_activation_canvas_skeleton_v1/`
- Object persistence / rebinding Canvas v1: `experiments/object_persistence_rebinding_canvas_v1/`
- Local Update Canvas v1: `experiments/local_update_canvas_v1/`
- Leakage audits (coordinate_required, object_persistence, local_update): `experiments/*/audits/run_leakage_audit.py`
- Object persistence necessity-control fix: `experiments/object_persistence_rebinding_canvas_v1/generate_object_persistence_assets.py`
- M1+ID scout (Gate-0-adjacent): `experiments/tacm_stage1_7_m1_id_manifest.json`, `experiments/mgs_models.py` (`M1ID`), `experiments/tacm_stage1_7_m1_id_smoke.py`
- M1+ID+L_int follow-up (interchange intervention loss): `experiments/tacm_stage1_8_m1_id_lint_manifest.json`, `experiments/mgs_train.py` (`interchange_loss`), result in `reports/tacm_stage1_8_m1_id_lint_scout_2026-07-19.md`
- Self-recursion task pre-registration (model-agnostic, precedes model selection): `docs/SELF_RECURSION_TASK_PREREGISTRATION_2026-07-19.md`
- Gate A implementation, Qwen3.5-0.8B, layer 11: `experiments/self_recursion_gate_a_v1/` (smoke test passed; first Gate A result in `results/gate_a_report.md` did not show self-output-predictive information beyond the model's own answer-distribution bias)

The first recorded result is a TACM Stage-1 micro experiment. It found that passive anti-cipher noise improved accuracy and reduced overlap but did not produce intervention selectivity by itself; an explicit separation loss produced full top-1 cell separation and high intervention selectivity in the toy setting.

The Stage 1.5 MiniGrid-State result was provisional RED: 1D slots with separation outperformed TACM-mini on POS-only accuracy and extrapolation under the available budget, while TACM-mini showed real dependence on 2D adjacency and better intervention selectivity than the no-separation conv baseline. M4 was still improving at cutoff, so GPU Gate 0 must restore REL/VALID and train matched M1/M4 conditions to convergence before a full internal Writer/Reader system is attempted. See `docs/INTERNAL_CANVAS_REEVALUATION_GATE_2026-07-18.md`.

The Stage 1.6 CPU scout tested REL-only on CPU with M1/M4/QONLY for one seed and 2000 steps. It was inconclusive: M1 and M4 both stayed near 0.53 ID accuracy, close to the question-only baseline, so the pre-registered rule marks it as 判定不能 rather than RED.

The self-observation canvas probe v1 is a separate qualitative/functional experiment: existing multimodal LLMs externalize self-reported reasoning state as canvases, and independent continuers attempt to resume reasoning from the canvas alone.

After the first partial run, manually redesigned v2 self-observation canvases were added under `experiments/self_observation_canvas_probe_v1/canvases_v2/`. These are design artifacts for the next evaluation, not scored results.

Causal Site Canvas Probe v1 is scaffolded under `experiments/causal_site_canvas_probe_v1/`. The full GPU causal-site extraction remains deferred until design freeze/GPU return. A CPU-only Stage A scout under `stage_a_scout/` generated synthetic tasks and fixed-grammar canvases; its D1 smoke showed causal Canvas, shuffled Canvas, and causal text all worked, so no Canvas-specific advantage is supported yet.

A stricter symbol-only Stage A follow-up under `stage_a_scout_symbolic/` reduced text leakage. It showed the visual graph is readable, but D1 ablations indicate graph edges carry the decision while coordinates alone fail.

The Canvas vs vector decision memo records the current adoption criterion for internal recursive Canvas: recursion alone is not enough. A 2D Canvas must beat same-capacity recursive vectors and 1D slots on locality, selective intervention, extrapolation, and reusable spatial operations; otherwise Canvas should remain an external memo/visualization technique rather than the main internal state format.

The internal recursive Canvas design guidelines define the intended architecture more concretely: the model's working state is an `H x W x d` numeric Canvas, not a PNG/OCR loop. The core unit is an object block with a stable address; Writer and Reader should operate locally, preserve unrelated regions, support relation channels, and be evaluated against no-recursion, vector, slot, coordinate-shuffle, and broken-locality baselines.

During the GPU waiting period, the work queue is: coordinate-required Canvas experiment, Stage A leakage audit, fixed Canvas grammar competition, then a fake-activation GPU skeleton. The coordinate-required scout used anonymized PNG-only inputs and corrected transform scoring. Blinded subagent continuers reached 100% transformed-answer accuracy on core, meaning-preserving rotation/mirror, coordinate shuffle, and meaning-changing rotation/mirror; color shuffle failed, with evaluators following visible color identity rather than remapped color binding.

The Stage A leakage audit now has mechanical outputs under `experiments/causal_site_canvas_probe_v1/audits/stage_a_leakage_audit_outputs/`. It found substantial path/source/text leakage risk in existing Stage A artifacts, including condition terms in filenames/source and qonly tie/chance behavior. Existing Stage A positives remain exploratory until rerun with nonce PNG-only inputs, candidate relabeling, salience equalization, and forced-abstention QONLY.

The object persistence / rebinding Canvas scout tests whether non-text persistent identity channels can track objects across movement and attribute changes. Core and corrected identity-shuffle transformed-answer accuracy were both 1.00; identity-shuffle original-answer match was 0.20. This is a small positive external-Canvas scout for rebinding. Pattern-removed and color-only controls still scored 0.80 but are not valid channel-necessity tests because their questions refer to removed features, and because all four base objects also have mutually distinct shapes and colors, so removing only one channel could never demonstrate necessity regardless of wording. The generator now rewrites each condition's question to name only the channels that remain distinguishing, and adds a fifth condition, `shape_color_uniform` (shape+color uniformized), which is the complement needed to isolate pattern as the sole remaining channel. Assets are regenerated (48 PNGs); a fresh blinded evaluation against them has not yet been run, so the 0.80/0.80 numbers above are superseded, not reinterpreted.

Mechanical leakage audits (2026-07-19) were run against coordinate_required, object_persistence, and local_update using the causal_site audit methodology. No path/filename/field-level leakage reached the evaluator-facing artifacts in any of the three. Two separate findings did surface: (1) `qonly` was pre-registered as a required chance-floor condition for both coordinate_required and object_persistence but was never scored or reported in either `evaluation_report.md`, and coordinate_required's answer distribution is skewed toward `YES` (6/12), so the existing 1.00 accuracy claims are incomplete until QONLY is run; (2) local_update's `make_blinded_batches.py` leaves an explicit `representation` field and a condition-revealing `image_path` in its evaluator-facing batch files despite its docstring's blinding claim. See each experiment's `audits/leakage_audit_outputs/audit_summary.md`.

An M1+ID scout (`experiments/tacm_stage1_7_m1_id_manifest.json`, result in `reports/tacm_stage1_7_m1_id_scout_2026-07-19.md`) tested whether an architecturally-enforced persistent-ID/mutable-state channel split on plain 1D slots (`M1ID` in `mgs_models.py`: each slot's channels are split into an ID sub-vector writable only on INIT and a state sub-vector writable on every command) recovers the intervention selectivity that Stage 1.5 found only in the 2D conv model, without adding 2D geometry. A 20-step smoke test passed with no crashes and put the full 3-seed x 4800-step run at roughly 20-30 CPU-minutes, so it was run to completion (all of M0/M1/M1_ID/M2/M3/M4 finished; the Stage 1.5 M1/M4/M0/M2/M3 numbers reproduced within noise). **Result: the hypothesis was not supported.** M1_ID's T-ID/T-LONG/T-SIZE stayed within seed-noise of plain M1 (0.726 vs 0.754 T-ID), Delete selectivity barely moved (0.031 to 0.041), and Interchange selectivity moved *further negative* (-0.225 to -0.310), consistently across all 3 seeds (stdev 0.020, tighter than M1's own seed spread). Freezing a slot's identity sub-vector after INIT was not sufficient to make its content portable across episodes; the design guidelines' emphasis on an explicit interchange-intervention training loss, not just architecture, is reinforced.

A follow-up, M1_ID_LINT, added that interchange-intervention loss (L_int) directly to the same architecture (`reports/tacm_stage1_8_m1_id_lint_scout_2026-07-19.md`). Result was mixed: T-ID/T-LONG/T-SIZE improved substantially and reproducibly across all 3 seeds (T-ID 0.726 to 0.873, stdev 0.002-0.030), an unplanned side effect, but Interchange selectivity did not reproduce (mean -0.057 hides +0.198/-0.195/-0.173 per seed, stdev 0.221). Applying the multi-seed-reproducibility bar adopted in `docs/SELF_RECURSION_TASK_PREREGISTRATION_2026-07-19.md`, the original claim (L_int recovers portability) is not supported, though the accuracy gain is real and reproducible.

The self-recursion track's first Gate A pass ran on Qwen3.5-0.8B (a real, verified hybrid Gated-DeltaNet/attention VLM released 2026-03, confirmed via the HF Hub API and the installed transformers 5.14.1 source rather than taken on faith), pinned to a fixed revision with hashed provenance. All 6 plumbing smoke-test checks passed (hidden-state extraction, hook parity, no-op/zero-injection identity, small-injection sensitivity, and confirmation that the pure-text class never instantiates a vision module). The first Gate A result itself (`experiments/self_recursion_gate_a_v1/results/gate_a_report.md`) did not support self-output predictability: a Reader trained on layer-11, last-token hidden states matched the model's own answer exactly as often as a trivial majority-class baseline (44%), because the frozen model's own answers are themselves heavily skewed toward one value regardless of the episode -- the Reader learned that bias, not anything episode-specific. Confounds (small training set, layer/token choice, task difficulty) are not yet ruled out. This is still POS-only, same limitation as Stage 1.5, and is a narrower, faster precursor to Gate 0 in `docs/INTERNAL_CANVAS_REEVALUATION_GATE_2026-07-18.md`, not a replacement for it -- Gate 0's REL/VALID-at-convergence comparison remains the decisive test.

Local Update Canvas v1 has a blinded teacher-forced Updater scout. Under state-dependent target instructions, 2D Canvas reached 100% exact local edits at 12 and 20 objects, versus 60%/55% for 1D slots and 10%/15% for coordinate-shuffled Canvas. A compact text table was also 100%. In the completed 20-object/20-step autoregressive chain, strict JSON scoring gave 2/20 for 2D and 20/20 for text, but a post-run diagnosis found operation-synonym mismatch in visual conditions. Diagnostic-only normalization gives 2D 17/20 target selections, versus slots/shuffle 0/20; text remains 20/20. This is a narrow single-run routing signal, not evidence that Canvas beats text or maintains state. See `experiments/local_update_canvas_v1/results/teacher_forced_report.md`, `experiments/local_update_canvas_v1/autoregressive/results/autoregressive_report.md`, and `step_failure_diagnosis.md`.

The GPU activation Canvas skeleton uses fake activation records to verify file contracts and pipeline plumbing only. It generates patch target lists, Canvas SVGs, matched controls, fake score CSV, bootstrap summary, frozen manifest hashes, and mechanical SVG-source leakage checks. Replace `fake_activations/` with real activation extraction before making empirical claims.
