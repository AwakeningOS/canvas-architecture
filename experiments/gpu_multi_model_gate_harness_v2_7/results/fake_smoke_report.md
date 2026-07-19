# Fake Model Smoke Report

Date: 2026-07-19

## Result

- Static harness audit: PASS
- Unit tests: 9/9 PASS
- Mandatory scoring audit: 7/7 classes PASS
- Frozen fresh-set fake smoke: 28/28 items saved and scored
- Plain fake accuracy: 28/28
- Step fake accuracy: 28/28
- Both correct: 28/28
- Out-of-range: 0 in the all-correct smoke
- Peak fake VRAM: 0 bytes
- Automatic Gate A/B/C transition: false
- Gate 0 decision: `GATE0_REQUIRES_EXPLICIT_CRITERIA`

The null Gate decision is intentional: campaign thresholds are not yet
approved, so even an all-correct fake model cannot authorize Gate A.

## Exercised failure and safety cases

- correct answer
- ordinary wrong answer
- out-of-range numeric token
- non-numeric text token
- whitespace-only token
- whitespace-prefixed valid digit
- hypothetical multi-token number (only the first greedy token is primary)
- timeout and partial save
- explicit resume without duplicating saved IDs
- corrupt JSONL rejection
- smoke-required stop
- explicit Gate 0 threshold failure and no automatic transition
- separate result directories for distinct model keys
- Gate A/B activation methods rejected without approval

No real model, tokenizer, forward pass, activation, Translator, or J-lens was
used.
