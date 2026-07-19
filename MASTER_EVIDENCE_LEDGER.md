# Master Evidence Ledger

Status: frozen synthesis as of 2026-07-19. This ledger distinguishes measured
facts, rejected claims, and untested hypotheses. It does not replace the cited
reports.

## Summary

| Claim | Status | Best current evidence | Scope limit |
|---|---|---|---|
| Internal state is externally readable | **Established, narrow** | Gate A formal PASS | one 0.8B model, one task, layer 11 |
| Internal state can causally move an answer | **Established, narrow** | Gate B formal PASS at layer 15 | transplantation, not beneficial self-reuse |
| Simple raw-state mixing/reinjection helps | **Not supported; harmful here** | Gate C v1 FAIL | one injection construction and task |
| Translator aligns plain/step states | **Untested** | balanced data/harness only | no activation collection or training |
| J-lens selection improves reuse | **Untested** | design-only preregistration | no lens fit or model execution |
| Internal numerical Canvas helps | **Untested** | staged design only | no closed internal LLM loop |
| External image Canvas is suitable for autoregressive self-update | **Rejected as primary route** | lost to structured text; confounded exploratory result | does not reject every visual task |
| Behavior changes with model scale | **On hold** | multi-model harness fake-tested only | no 3B/7B–9B real run |

## E1. Internal state is readable — established in a narrow sense

**Source:**
`experiments/self_recursion_gate_a_v1/results/gate_a_report.md`  
**Commit:** `63780a2`  
**Model/site:** Qwen3.5-0.8B, layer 11, final input-token activation.

- Train 2,000; test 1,300; minimum test class 59.
- Train/test overlap was audited to zero after eight accidental overlaps were
  detected, removed, and replenished.
- Linear Reader balanced accuracy over three seeds:
  **0.3545 ± 0.0004**, versus chance 0.20.
- Per-seed values: 0.3549 / 0.3546 / 0.3541.
- Shuffled-label control: **0.191 ± 0.039**.
- Seed-0 bootstrap 95% CI: **[0.327, 0.384]**.

Allowed claim: the selected activation already contains linearly readable
information about the model's later output. It does not establish self-
understanding, causal use, portability, or utility after reinjection.

## E2. Internal state can causally move answers — established narrowly

**Source:**
`experiments/self_recursion_gate_a_v1/results/gate_b_v2_layer15_summary.md`  
**Commit:** `6e97ab1`  
**Site:** layer 15 confirmation, 29 trios, norm-matched controls.

- Clean answers differed in 25 eligible trios.
- Value-state patch flipped to the donor answer in **20/25**.
- Mean donor-progress alpha: **0.748**; split halves 0.75 / 0.74.
- Self: alpha 0.000, flips 0/25.
- Irrelevant: alpha 0.019, flips 0/25.
- Norm-matched noise: alpha 0.028, flips 2/25.
- Norm-matched random direction: alpha 0.041, flips 2/25.
- All six preregistered criteria were met; formal Gate B PASS.

Allowed claim: a value-bearing activation displacement at a later layer can
causally redirect the output and exceeds matched controls. This does not show
that the model can generate, translate, or safely reuse that state itself.
Layer 11 causal patching was unsupported; the positive site was later.

## E3. Simple raw-state reinjection — not supported and harmful here

**Source:**
`experiments/self_recursion_gate_a_v1/results/gate_c_v1_injection_summary.md`  
**Commit:** `171ef07`  
**Dataset:** 126 items; clean plain accuracy 0.508.

- Main C2 (`alpha=0.5`): 2 wrong answers fixed, 25 correct answers broken;
  net **−0.183**.
- C2 net bootstrap 95% CI: **[−0.254, −0.111]**.
- Norm-matched random control: net +0.008.
- Text/decomposed baseline: 54 fixed, 5 broken; net **+0.389**.
- Gate C criteria S1, S2, S3, and S5 were not met; Gate C FAIL.

Allowed conclusion: this raw recheck-state mixing rule degraded answers and did
not beat random or text. Do not generalize this into “all activation reuse is
impossible”; Translator has not been tested.

## E4. The old Translator task was not a fair decisive test

The old movement-task data failed class-balance minima. Thresholds and splits
were not relaxed. The balanced numerical-task line then established a static
dataset, but the 0.8B model failed before activation collection:

- balanced dataset static audit PASS at commit `d5f5574`;
- v2.5 free step generation: all fixed prompt candidates failed, commit
  `6272ace`;
- v2.6 scoring audit correctly preserved an out-of-range model choice and
  stopped, commit `d076923`.

Therefore Translator is **unverified**, not negative. No Translator was trained
on the new balanced series, and no hidden states were collected there.

## E5. GPU multi-model infrastructure — engineering verified, science pending

**Source:** `experiments/gpu_multi_model_gate_harness_v2_7/`  
**Commit:** `5017670`.

- Fresh set: 28 items, four per class; frozen ID hash
  `386ccdf431a3c04b3993362ecb6727499f71e467ca986168124b04777ae14a24`.
- Required overlap checks: zero.
- Static audit: PASS.
- Mandatory fake scoring audit: 7/7.
- Unit tests: 9/9.
- Fake smoke: 28/28 saved and scored.
- Timeout, resume, corrupt-save rejection, out-of-range scoring, model-specific
  result separation, and no automatic Gate transition were tested.

This establishes harness behavior only. No real 3B or 7B–9B model has run, so
there is no model-scale result.

## E6. J-lens — preregistered, untested

**Source:**
`experiments/j_lens_canvas_preregistration_v1/PREREGISTRATION.md`  
**Commit:** `19b1e98`.

The independent series freezes no-intervention, raw, Translator, J component,
non-J residual, matched random, and J-Canvas comparisons. It defines staged
1/10/100-prompt fitting approval, information/compute accounting, causal and
recursion metrics, success conditions, and claim downgrades.

No model, forward, backward, Jacobian, lens, activation, or Canvas calculation
has been performed. The source paper's result is motivation, not evidence that
this project's chosen open model has a useful J-space.

## E7. External image Canvas — not the autoregressive route

**Sources:** `docs/INTERNAL_CANVAS_REEVALUATION_GATE_2026-07-18.md` and
`docs/SELF_ACTIVATION_ORACLE_RECURSIVE_CANVAS_DIRECTION_2026-07-19.md`  
**Key corrective commit:** `d2300d8`.

- Strict autoregressive external 2D Canvas scored **2/20**, versus structured
  text **20/20**.
- Operation-schema synonyms confounded that headline.
- Normalized diagnosis found 2D target selection **17/20**, versus 0/20 for
  slots/shuffle; a teacher-forced routing scout reached 100% exact local edits.

The narrow routing observation is exploratory. It does not establish robust
state maintenance or superiority over text. PNG/OCR/external-image
autoregressive updating is not the primary self-recursion path. The intended
future Canvas, if reached, is an internal numerical state with a visualization
only for observers.

## E8. Internal Canvas and recurrence — untested

Existing documents and scaffolds specify stable identity, local updates,
controlled injection, and closed-loop metrics. They are designs, not evidence
that a frozen LLM can write a stable internal Canvas or benefit from repeated
read/write cycles.

Required order remains:

1. real-model Gate 0;
2. readable state (Gate A);
3. causal single transplantation (Gate B);
4. Translator comparison;
5. J-lens selection comparison;
6. Canvas storage/reinjection;
7. repeated self-recursion.

A positive result at any earlier step cannot be reported as evidence for a
later one.

## Evidence update rule

Every new row must cite an immutable result path and commit, include raw
denominators and controls, state whether it was preregistered, and distinguish
PASS, FAIL, STOP, and UNTESTED. Partial runs and smoke tests never become
scientific results. Contradictory evidence is appended rather than overwriting
the earlier record.
