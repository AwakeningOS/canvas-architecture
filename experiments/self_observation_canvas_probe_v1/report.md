# Self Observation Canvas Probe v1 Report

Status: completed partial run.  
Date: 2026-07-18.  
Instruction source: `prompts/self_observation_canvas_probe_v1_prompt_ja.md`

## Final Classification

**Partial / exploratory positive, not a valid full CanvasArchitecture success.**

The run produced evidence that self-reported visual canvases can support reasoning restart on some tasks, but it did not complete the full protocol. C2/C3 controls were not independently run, only one C1 canvas per task was completed, and one task3 Thinker used update information too early.

## Canvas Images

- Task1 C1: `canvases/task1/thinker_A.png`
- Task2 C1: `canvases/task2/thinker_A.png`
- Task3 C1: `canvases/task3/thinker_B.png`
- Task3 update: `updates/task3_update_thinker_A.png`
- Task3 intervention: `interventions/task3_hide_Y_bottleneck.png`

## Continuer Results

| Task | Canvas | Continuers | Result |
|---|---|---:|---|
| Task1 cooling cause | C1 thinker_A | 2 | 8/8 restart questions correct; high agreement |
| Task2 schedule | C1 thinker_A | 2 | partial; roughly 4/8; bottleneck/risk recovered, exact schedule not recovered |
| Task3 inventory | C1 thinker_B | 2 | 8/8 restart questions correct; high agreement |
| Task3 update | update thinker_A | 1 | 3/3 update questions correct |
| Task3 hide-Y intervention | edited task3 | 1 | target answer did not change; visible arithmetic allowed recovery |

## Observations

Task1 worked well. Both continuers inferred that the strongest branch was flow/filter related, that flow remeasurement was the next check, and that meter/software alternatives were weaker.

Task2 was weaker. The canvas conveyed deadline pressure, sequencing, and risk, but it did not preserve enough exact timing to reconstruct the full schedule. The first task2 answers were additionally confounded by a too-small PNG render; the rerendered answers are the ones used for scoring.

Task3 worked well. Both continuers recovered usable quantities, required quantities, no shortage, and remaining stock. The update canvas also made the updated Y shortage clear.

The local intervention was weak. Hiding the Y margin did not change the answer because the visible usable and required rows still allowed Y=70-70=0 to be recomputed. This shows redundancy/robustness, not targeted causal locality.

## Controls

C2 ordinary diagram and C3 short text memo controls were scaffolded but not independently executed in this pass. Therefore this run cannot claim C1 superiority over ordinary diagrams or text memos.

## What Worked

- Candidate/uncertainty/next-check encoding worked in Task1.
- Ledger-style numerical state worked in Task3.
- Update-state canvas preserved enough arithmetic state for a new continuer to detect Y shortage.
- Independent continuers showed high agreement on Task1 and Task3.

## What Failed Or Remains Incomplete

- Full protocol replication was not met: one C1 canvas per task instead of three Thinkers per task.
- C2/C3 controls were not run.
- Task2 exact timing was not recoverable.
- One task3 Thinker used update information prematurely.
- Only one intervention was run, and it did not produce a targeted answer change.

## Allowed Claims

- C1 canvases showed promising restart utility in this partial run.
- For Task1 and Task3, continuers could recover important task-relevant reasoning from the canvas alone.
- The task3 canvas preserved visible structure that supported recalculation after a local edit.

## Not Allowed Claims

- Do not claim full experimental success.
- Do not claim CanvasArchitecture beats controls.
- Do not claim hidden state or attention was visualized.
- Do not claim general reliability across tasks.
- Do not claim the full protocol was completed.

## Next Run

Run the full protocol with:

- three independent Thinkers per task,
- two Continuers per canvas,
- independent C2 and C3 controls,
- fixed readable PNG rendering from the start,
- stronger interventions that remove non-redundant information,
- prewritten scoring forms before seeing answers.

## Manual v2 Canvas Redesign

After reviewing the first-run images, the original C1 canvases were judged too close to ordinary diagrams or compact tables. A manual v2 redesign was added under `canvases_v2/`.

These v2 images are **not evaluated results**. They are design artifacts for the next run.

- `canvases_v2/task1/self_observation_v2.png`
- `canvases_v2/task2/self_observation_v2.png`
- `canvases_v2/task3/self_observation_v2.png`

The v2 design attempts to represent reasoning state more explicitly:

- current focus,
- evidence flow,
- competing hypotheses,
- weak/rejected alternatives,
- uncertainty,
- bottlenecks,
- next operations.

They still do not claim direct internal hidden-state observation. They are stronger self-reported reasoning-state canvases to test in a follow-up run.
