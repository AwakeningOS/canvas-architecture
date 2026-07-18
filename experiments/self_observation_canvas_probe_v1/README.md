# Self Observation Canvas Probe v1

Instruction source:

- `prompts/self_observation_canvas_probe_v1_prompt_ja.md`

Purpose: test whether an existing multimodal LLM can externalize its current self-reported reasoning state into a visual canvas that a separate continuer can use to resume reasoning without the original materials.

Required structure follows the instruction file:

- `prompts/`
- `tasks/`
- `canvases/task1/`
- `canvases/task2/`
- `canvases/task3/`
- `private_design_notes/`
- `continuer_answers/`
- `updates/`
- `interventions/`
- `controls/`
- `scores.json`
- `report.md`

Important limitation: this experiment does not read hidden states or attention directly. Any positive result only supports functional use of self-reported visual state, not direct visualization of internal vectors.
