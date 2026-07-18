# GPU Activation Canvas Skeleton v1

Status: fake-data implementation skeleton. No GPU or real model activations are used here.

## Purpose

Prepare the execution path needed after GPU return:

1. activation save format
2. patch target list
3. Canvas rendering
4. matched controls
5. automatic scoring
6. bootstrap confidence interval
7. manifest freeze
8. resume-friendly output layout
9. leakage checks

The fake data can later be replaced by real activations without changing the downstream file contracts.

## File Contracts

- `fake_activations/*.jsonl`: one activation record per line.
- `patch_targets/patch_targets.json`: layer/token/site definitions to patch or ablate.
- `canvases/*.svg`: rendered fixed Canvas from selected sites.
- `controls/*.json`: qonly, random-site, magnitude-site, shuffled-coordinate, color-shuffle controls.
- `scores/scores.csv`: condition-level scored examples.
- `bootstrap/bootstrap_summary.json`: bootstrap mean and confidence interval.
- `results/manifest_frozen.json`: manifest plus hashes of source contracts.
- `results/leakage_checks.json`: mechanical leakage checks.

## Current Claim Limit

This skeleton verifies plumbing only. It does not claim causal-site extraction, hidden-state interpretability, or Canvas advantage.
