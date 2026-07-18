# Scoring Status

Teacher-forced blinded updater evaluation has run. See `teacher_forced_report.md` and `teacher_forced/*/`.

No final all-object Reader evaluation has run yet. No true autoregressive Updater evaluation has run yet: command replay is not an autoregressive model evaluation.

On 2026-07-18, the generator, scorer, and autoregressive renderer were checked
using the oracle edits themselves. That smoke check produced 1.00 for every
metric across 35 updates, as expected. It verifies the plumbing only. Its CSV,
JSON summary, and rendered chain were intentionally removed so they cannot be
mistaken for a model result.
