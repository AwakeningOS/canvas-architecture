# Autoregressive Local Update Sessions

`session.py` is a blind gateway. It stores the oracle privately, renders the
Updater's own predicted state at each step, and only then issues the next oracle
instruction. A response error therefore persists into all later inputs.

The evaluator must use only `next` output, submit one JSON edit, then request
the next step. It must not inspect `sessions/<name>.json` or source/oracle
files. `report` is coordinator-only.
