"""Score updater JSON commands against local-update oracle trajectories."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from generate_assets import apply_edit


ROOT = Path(__file__).resolve().parent


def state_by_id(state):
    return {o["id"]: o for o in state}


def parse_edit(row):
    try:
        raw = row.get("edit", row)
        # `diag` is visually a slash; normalize that label-only synonym without
        # changing any semantic target or edit operation.
        target = str(raw["target"]).replace("_slash", "_diag")
        return {"target": target, "operation": str(raw["operation"]), "value": str(raw["value"])}
    except (KeyError, TypeError):
        return {"target": "__invalid__", "operation": "__invalid__", "value": "__invalid__"}


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 score_updates.py updater_responses.jsonl")
    oracle = json.loads((ROOT / "tasks" / "oracle_trajectories.json").read_text(encoding="utf-8"))
    expected = {(r["episode"], r["step"]): r for r in oracle}
    responses = {}
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line); responses[(r["episode"], int(r["step"]))] = parse_edit(r)
    scored = []
    for key, row in expected.items():
        pred = responses.get(key, {"target":"__missing__","operation":"__missing__","value":"__missing__"})
        truth = {k: str(v) for k, v in row["edit"].items()}
        actual = apply_edit(row["before"], pred)
        want = state_by_id(row["after"]); got = state_by_id(actual)
        non_target = [ident for ident in want if ident != truth["target"]]
        preserved = sum(want[i] == got[i] for i in non_target) / len(non_target)
        scored.append({
            "episode": row["episode"], "step": row["step"],
            "target_selection_accuracy": int(pred["target"] == truth["target"]),
            "operation_accuracy": int(pred["operation"] == truth["operation"]),
            "attribute_value_accuracy": int(pred["value"] == truth["value"]),
            "exact_edit_accuracy": int(pred == truth),
            "non_target_preservation": preserved,
            "full_state_accuracy": int(want == got),
        })
    out = ROOT / "results" / "updater_step_scores.csv"
    with out.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(scored[0])); w.writeheader(); w.writerows(scored)
    summary = {k: sum(float(r[k]) for r in scored)/len(scored) for k in list(scored[0])[2:]}
    summary["n_steps"] = len(scored)
    (ROOT / "results" / "updater_score_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
