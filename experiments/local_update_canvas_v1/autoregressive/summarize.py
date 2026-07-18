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
    (out / "autoregressive_report.md").write_text(f"""# Local Update Canvas v1: Autoregressive Chain\n\n## Protocol\n\nA blinded evaluator received only its own current rendered state and one natural-language local update instruction at each of 20 steps. Its submitted edit was deterministically applied to the next state; the oracle was never fed back. The state had 20 objects on a 6x6 grid. One run per representation, seed 901.\n\n`exact_edit_accuracy` uses exact JSON equality. In particular, unsupported operation labels such as `set_size` are errors; no post-hoc normalization was applied.\n\n| Representation | Exact edit | Final wrong objects | Maximum wrong objects | Correct prefix steps |\n|---|---:|---:|---:|---:|\n{table}\n\n## Result\n\nThis is a negative result for the present external visual Canvas grammar: it did not outperform a short JSON state table for autoregressive local update. The text-table evaluator maintained all 20 edits; Canvas reached 2/20 exact edits and both slots and shuffled Canvas reached 0/20. The result is exploratory, single-run, evaluator-mediated, and does not measure a trained internal Writer/Reader.\n\nThe error curves are recorded in `autoregressive_summary.csv`. A wrong edit was applied only through the deterministic state transition; it did not directly overwrite unrelated objects. Therefore the reported wrong-object counts measure accumulated state disagreement, not visual redraw corruption.\n""")


if __name__ == "__main__":
    main()
