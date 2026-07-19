# GPU Return Execution Runbook

Status: **FROZEN OPERATING ORDER — NO GPU RUN AUTHORIZED**  
Created: 2026-07-19  
Target GPU: repaired GeForce RTX 3090, 24 GB

## 1. Non-negotiable order

1. RTX 3090 stability qualification at low power
2. approximately 3B model: Gate 0
3. the same model: Gate A, then Gate B
4. approximately 7B–9B model: repeat Gate 0, Gate A, Gate B
5. Translator experiment
6. J-lens independent experiment
7. internal Canvas, then self-recursion

Each numbered transition requires a new, explicit human **GO**. A PASS only
makes the next request permissible; it never starts the next stage. The 0.8B
model is retired and must not be rerun. No result may be used to tune a frozen
earlier split or threshold.

## 2. Before power-on qualification

Record the following in a dated, immutable session directory:

- GPU board name, serial if available, VBIOS, driver, CUDA runtime, kernel
- PSU model/rating and the physical power-cable arrangement
- repair date and repair description
- ambient temperature and case-panel/fan state
- git commit, dirty-worktree status, host uptime
- `nvidia-smi -q`, the supported power-limit range, and idle telemetry
- kernel log baseline, especially NVIDIA Xid, PCIe/AER, NVRM, and GPU reset

Do not silently install or upgrade the driver, CUDA, stress software, model, or
Python packages during qualification. Any such change starts a new baseline.

## 3. Initial power and telemetry contract

The initial power limit is **200 W**. If the VBIOS refuses 200 W, use its
reported minimum, but stop if that minimum exceeds **250 W**. Do not raise the
limit during the 10/30/60-minute qualification. A later increase is a separate
hardware decision, not part of an AI Gate.

Poll at least once every 2 seconds and save timestamped CSV plus the raw
start/end `nvidia-smi -q` output:

- power draw and enforced power limit
- GPU temperature
- memory-junction temperature when the driver exposes it; record `unavailable`
  rather than substituting GPU temperature
- graphics and memory clocks
- utilization, allocated VRAM, fan speed, performance state
- throttle reasons
- corrected/uncorrected ECC if exposed
- PCIe replay/error counters if exposed
- kernel Xid, NVRM, PCIe AER, GPU reset, and application error messages

Absence of a sensor is not a PASS. It is a documented observability limitation.

## 4. Hardware stability ladder

Use a deterministic local diagnostic whose output can be verified. Do not use
the research dataset or a model as the first stress test.

| Stage | Duration | Load | Entry condition | Pass condition |
|---|---:|---|---|---|
| H0 | 5 min idle | no compute | driver recognizes GPU | telemetry/logging complete; no new errors |
| H1 | 10 min | moderate compute + VRAM allocation | H0 PASS + explicit GO | no stop event; output verification passes |
| H2 | 30 min | same deterministic load | H1 report accepted + explicit GO | no stop event; metrics remain stable |
| H3 | 60 min | same load, same 200 W cap | H2 report accepted + explicit GO | no stop event; clean release and idle recovery |

After each stage, stop the load, wait five minutes, save logs, confirm VRAM is
released and no process still owns the GPU, then report and stop. Never launch
the next duration automatically.

### Immediate hardware stop events

Any one event yields `STOP_GPU_UNSTABLE`; do not continue with a model:

- host/UI freeze, lost SSH/TTY responsiveness, forced reboot, watchdog reset
- GPU disappearance, driver reset, new Xid/NVRM/PCIe AER error
- verified calculation or memory error, NaN/Inf from a finite diagnostic
- GPU temperature **80°C or higher**
- memory-junction temperature **92°C or higher**
- fan failure or repeated clock collapse not explained by the fixed power cap
- telemetry gap longer than 10 seconds while the host remains running
- process cannot be terminated and GPU resources cannot be released safely

Thermal thresholds here are conservative project stop thresholds, not claims
about manufacturer damage limits. A freeze itself is a failure even if no log
survives. After a failure, preserve the last files and reboot record; do not
resume automatically or shorten the stage to obtain a PASS.

## 5. Model candidates and VRAM admission

Exact model IDs and immutable revisions are frozen only after hardware H3.
Candidates must be from one architecture family where possible, permit hidden
state capture/patching, and use the same tokenizer/chat-template policy within
a comparison. The table gives planning envelopes, not measured requirements.

| Campaign | Candidate | BF16 weight floor | Practical 24-GB planning envelope | Admission |
|---|---|---:|---:|---|
| M3 | Qwen-family ~3B instruct | ~6 GB | 10–14 GB for Gate 0/A/B | preferred first model |
| M7 | Qwen-family ~7B instruct | ~14 GB | 18–22 GB for inference/patching | admit only after measured smoke |
| M9 | Qwen-family ~8B–9B instruct | ~16–18 GB | 22–24+ GB; little margin | optional; stop if cap cannot be held |

The envelope includes framework/KV/activation overhead only approximately.
Gate A/B captures and J-lens backward can require materially more memory.
Quantization, CPU offload, shorter contexts, or a different dtype changes the
experimental condition and needs preregistration. Do not compare a quantized
large model against a BF16 small model as a pure size comparison.

Before downloading anything, record license, expected download size, expected
weight VRAM, free disk, exact revision, and SHA/hash mechanism, then request GO.
Model weights remain outside git.

## 6. Gate 0 procedure for each model

Source of truth:
`experiments/gpu_multi_model_gate_harness_v2_7/` at commit `5017670`.

1. Copy `configs/model_template.yaml` to a model-specific immutable config.
2. Fill exact ID/revision, tokenizer, dtype, device, hidden/layer counts,
   maximum input length, VRAM cap, and result directory.
3. Keep one worker. Set the model-specific hard runtime cap no higher than
   **8 minutes** for the frozen 28-item run.
4. Verify the manifest hash and that there are exactly 28 fresh items, four per
   answer class.
5. Run the mandatory seven-class scoring audit first.
6. Run a smoke subset fixed before seeing its results. Smoke must finish,
   fsync every item, unload cleanly, stay below the VRAM and thermal limits,
   and leave no residual GPU process.
7. Report smoke and stop. Full 28 requires explicit GO.
8. Full run uses explicit `resume` only. Never overwrite or silently skip a
   corrupt JSONL record.

Gate 0 records full-vocabulary greedy next token as primary. `0`–`6` are valid;
all other tokens, including `7`, negative/text tokens, or whitespace-only, are
out-of-range errors. Restricted `0`–`6` argmax is diagnostic and never replaces
the primary token.

Gate 0 thresholds must be filled and approved before smoke. Null thresholds
cannot produce a PASS. Required reports include total and classwise plain/step
accuracy, both-correct pairs, out-of-range and repetition rates, latency,
throughput, peak VRAM, temperatures, clocks, errors, and unload status.

## 7. Gate A and Gate B procedure

Gate A and Gate B each require their own frozen protocol and GO for each model.
The old 0.8B results are evidence about the method, not thresholds that a new
model inherits.

### Gate A: readout

- Entry: Gate 0 PASS for that exact model/revision/config.
- Freeze readout layers, token position, reader class, train/validation split,
  seeds, shuffled-label control, and class minima before activation capture.
- Runtime cap: **30 minutes per job**, one worker, checkpoint at least every
  completed layer/seed; report and request resume if incomplete.
- Stop on data overlap, class-minimum failure, missing positive/negative
  controls, nonfinite values, hardware stop event, or cap.
- PASS authorizes only a Gate B request.

### Gate B: causal transplantation

- Entry: accepted Gate A report and separate GO.
- Freeze donor eligibility, layer/position, norm matching, self/irrelevant/
  noise/random controls, and success criteria.
- Runtime cap: **30 minutes per job** and **60 minutes total campaign cap**
  before a new approval.
- Require clean donor/recipient behavior and report eligible denominators.
- Stop on unmatched intervention norms, donor leakage, failed positive control,
  missing control, hardware event, or cap.
- PASS does not authorize Translator collection or training.

## 8. Cross-model comparison table

Append one row only after a frozen report exists. Never backfill a PASS from a
partial run.

| Field | ~3B | ~7B–9B |
|---|---|---|
| model ID / revision | pending | pending |
| dtype / quantization | pending | pending |
| tokenizer / chat template | pending | pending |
| power limit | 200 W initially | 200 W initially |
| Gate 0 plain / step | pending | pending |
| Gate 0 per-class minima | pending | pending |
| out-of-range / both-correct | pending | pending |
| throughput / peak VRAM | pending | pending |
| Gate A layer / balanced accuracy / controls | pending | pending |
| Gate B eligible flips / controls | pending | pending |
| runtime / thermals / errors | pending | pending |
| decision and report commit | pending | pending |

Model-size claims require both rows under comparable precision, prompts,
scoring, data, and Gate definitions. Otherwise report a configuration
difference, not a scale effect.

## 9. Translator, J-lens, Canvas, recursion

Translator begins only after an accepted model completes Gate A/B and a fresh
approval freezes activation collection. It uses the balanced dataset and must
retain answer-code memorization controls. Collection, training, validation,
and test opening are separate approvals.

J-lens is a separate series governed by
`experiments/j_lens_canvas_preregistration_v1/PREREGISTRATION.md` at commit
`19b1e98`. Its order is J1 one-prompt feasibility, J2 ten-prompt lens, J3
100-prompt lens, J4 single intervention, and only then J5 Canvas/recursion.
Each stage reports and stops.

Internal Canvas is considered only after Translator and J-lens comparisons.
External PNG/OCR Canvas is not reintroduced as the model's recursive state.
Self-recursion starts last, with 1/2/4/8 cycles and explicit norm/error-growth
stops; a single intervention result is not evidence of recurrent stability.

## 10. Results, resume, and incident handling

Use a directory key containing campaign, model key, immutable revision, dtype,
gate, and run ID. Save config, manifest/hash, git commit, environment, telemetry,
stdout/stderr, per-item JSONL, summary, decision, and residual-process check.
Every item is fsynced. Summary files are atomic. A resume reads existing IDs,
rejects malformed/truncated records, and never launches automatically after a
timeout or reboot.

On freeze/reboot, record `ABRUPT_HOST_FAILURE`, last telemetry timestamp, boot
time, previous-boot kernel logs when available, and unflushed-file status.
Partial scientific results are not a PASS. Resume requires explicit approval
after the hardware incident is resolved.

## 11. Final checklist before every GO request

- exact scope, item count, model/revision, config hash, git commit
- prior Gate report and decision
- smoke marker where required
- estimated time, hard cap, power/VRAM/thermal caps
- output path is new and model-specific
- resume behavior and fsync verified
- stop conditions printed
- no automatic next-Gate command or scheduler dependency
- explicit statement of what this run cannot establish

