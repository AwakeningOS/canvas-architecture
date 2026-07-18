"""Score final states and first divergence for autoregressive updater chains."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 score_chains.py REPRESENTATION")
    rep = sys.argv[1]
    oracle = json.loads((ROOT / "tasks" / "oracle_trajectories.json").read_text(encoding="utf-8"))
    out = {}
    for episode in sorted({r["episode"] for r in oracle}):
        expected = [r for r in oracle if r["episode"] == episode]
        trace_path = ROOT / "results" / f"chain_{episode}_{rep}" / "trace.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        first_error = len(expected)
        for i, (got, want) in enumerate(zip(trace, expected)):
            if got["state"] != want["after"]:
                first_error = i
                break
        got = {o["id"]: o for o in trace[-1]["state"]}
        want = {o["id"]: o for o in expected[-1]["after"]}
        object_acc = sum(got[k] == want[k] for k in want) / len(want)
        fields = ("x", "y", "color", "size", "count")
        attr_acc = sum(got[k][f] == want[k][f] for k in want for f in fields) / (len(want) * len(fields))
        out[episode] = {"final_exact": int(got == want), "final_object_accuracy": object_acc, "final_attribute_accuracy": attr_acc, "correct_prefix_steps": first_error, "total_steps": len(expected)}
    path = ROOT / "results" / "autoregressive_summary.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[rep] = out
    path.write_text(json.dumps(existing,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
