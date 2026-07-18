# VLM Response Collection

Responders must use only anonymized PNGs from `vlm_inputs_png/` and the question assigned for each PNG.

Forbidden for responders:

- `results/answer_key.json`
- `canvases/*.svg`
- `canvases/*.html`
- generator source code
- task metadata beyond the assigned question

Response JSONL schema:

```json
{"png":"anonymous.png","answer":"YES","confidence":0.75,"used_visual_evidence":"relative color-position evidence"}
```

Answers must be one of `YES`, `NO`, `RED`, `BLUE`, `GREEN`, `GOLD`.
