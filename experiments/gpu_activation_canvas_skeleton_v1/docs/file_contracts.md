# File Contracts

## Activation Record

Each line in `fake_activations/*.jsonl` is one JSON object:

```json
{
  "example_id": "E001",
  "layer": 12,
  "token_index": 34,
  "site_id": "L12_T34_S07",
  "activation": [0.1, -0.2, 0.3, 0.0],
  "causal_score": 0.82,
  "magnitude_score": 0.41,
  "j_space": true,
  "candidate_effect": {"A": 0.7, "B": -0.2, "C": 0.0}
}
```

## Patch Target

`patch_targets/patch_targets.json` lists patchable sites:

```json
{
  "targets": [
    {"site_id": "L12_T34_S07", "layer": 12, "token_index": 34, "operation": "ablate"}
  ]
}
```

## Score Row

`scores/scores.csv` uses:

```text
example_id,condition,answer,expected,correct,confidence
```

For fake data, answers are simulated from the selected sites. For real runs, this file should be produced by the evaluator/VLM harness.
