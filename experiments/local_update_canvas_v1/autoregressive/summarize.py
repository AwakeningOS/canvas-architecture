"""Summarize completed blinded autoregressive sessions without altering them."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SESSIONS = {"canvas_2d": "ar_canvas20", "slots_1d": "ar_slots20", "coordinate_shuffle": "ar_shuffle20", "text_table": "ar_text20"}


def main():
    rows = []
    for representation, name in SESSIONS.items():
        session = json.loads((ROOT / "sessions" / f"{name}.json").read_text())
        log = session["log"]
        wrong = []
        exact = 0
        for event in log:
            exact += event["pred_edit"] == event["truth_edit"]
            pred = {item["id"]: item for item in event["pred_after"]}
            truth = {item["id"]: item for item in event["oracle_after"]}
            wrong.append(sum(pred[key] != truth[key] for key in truth))
        rows.append({
            "representation": representation,
            "steps": len(log),
            "exact_edit_accuracy": exact / len(log),
            "final_wrong_objects": wrong[-1],
            "max_wrong_objects": max(wrong),
            "correct_prefix_steps": next((i for i, n in enumerate(wrong) if n), len(wrong)),
            "wrong_objects_by_step": ";".join(map(str, wrong)),
        })
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "autoregressive_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    table = "\n".join(f"| {r['representation']} | {r['exact_edit_accuracy']:.2f} | {r['final_wrong_objects']} | {r['max_wrong_objects']} | {r['correct_prefix_steps']} |" for r in rows)
    (out / "autoregressive_report.md").write_text(f"""# Local Update Canvas v1: Autoregressive Chain\n\n## Protocol\n\nA blinded evaluator received only its rendered current state and one local update instruction at each of 20 steps. Its submitted edit was deterministically applied to the next state; the oracle was never fed back. The state had 20 objects on a 6x6 grid. One run per representation, seed 901.\n\n## Strict Schema Score\n\n`exact_edit_accuracy` uses exact JSON equality.\n\n| Representation | Exact edit | Final wrong objects | Maximum wrong objects | Correct prefix steps |\n|---|---:|---:|---:|---:|\n{table}\n\n## Post-Run Correction\n\nThe strict score is retained, but it is not an adequate stand-alone measure of representation-dependent target routing. All three visual conditions repeatedly used `set_size`, `set_color`, and `set_quantity` where the gateway required `size`, `color`, and `count`. Diagnostic-only synonym normalization gives 2D Canvas **17/20** exact edits and **17/20** correct target selections; slots and coordinate-shuffle remain **0/20** target selections. Text table remains **20/20**.\n\nSee `step_failure_diagnosis.md` for the per-step evidence. It does not alter the strict CSV.\n\n## Interpretation\n\nThis single evaluator-mediated run supports a narrow 2D target-routing signal over slots and shuffled coordinates. It does not establish superiority over a structured text table, and it does not test a learned internal Canvas. The session gateway stored full oracle trajectories in workspace session files; evaluator instructions prohibited access, but static auditing cannot prove compliance. A rerun must use enforced structured operation outputs and stronger isolation.\n""")


if __name__ == "__main__":
    main()
