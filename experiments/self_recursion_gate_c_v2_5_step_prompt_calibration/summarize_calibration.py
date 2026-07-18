"""Final static summary, including full-input repetition re-audit."""
from __future__ import annotations

import json
from pathlib import Path

import run_calibration as calibration

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def main() -> int:
    items = json.loads((ROOT / "calibration_items.json").read_text())
    examples = json.loads((ROOT / "fewshot_examples.json").read_text())
    by_id = {row["id"]: row for row in items}
    candidates = {}
    for name in ("A", "B", "C"):
        path = OUT / f"candidate_{name.lower()}_results.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        corrected_repetition = 0
        for result in rows:
            row = by_id[result["id"]]
            input_prompt = calibration.prompt(name, row, examples)
            significant = [line for line in input_prompt.splitlines()
                           if line.startswith(("Start at ", "Trace: start ",
                                               "Complete the trace"))]
            corrected_repetition += any(line in result["generated_text"] for line in significant)
        report = calibration.evaluate(rows)
        report["totals"]["input_repetition"] = corrected_repetition
        report["gates"]["repetition_0"] = corrected_repetition == 0
        report["passed"] = len(rows) == 14 and all(report["gates"].values())
        candidates[name] = report

    runtime_first = 699.703171000001
    runtime_resume = json.loads((OUT / "runtime_metrics.json").read_text())["wall_seconds"]
    final = {
        "class_distribution": {str(answer): 2 for answer in range(7)},
        "executed_candidates": ["A", "B", "C"],
        "candidates": candidates,
        "total_wall_seconds_across_runs": runtime_first + runtime_resume,
        "first_run_wall_seconds": runtime_first,
        "resume_run_wall_seconds": runtime_resume,
        "process_cpu_utilization_percent_final_run": json.loads(
            (OUT / "runtime_metrics.json").read_text())["process_cpu_utilization_percent"],
        "decision": "STOP_NO_PROMPT_PASSED",
        "adopted_format": None,
        "formal_preflight_run": False,
        "note": "Repetition counts use any significant line from the full input, including few-shot examples.",
    }
    (OUT / "final_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    lines = ["# Gate C v2.5 Step Prompt Calibration", "",
             "Calibration set: 14 items, exactly 2 per answer class.", ""]
    for name in ("A", "B", "C"):
        report, totals = candidates[name], candidates[name]["totals"]
        lines += [f"## Candidate {name}", "",
                  f"- answer extracted: {totals['answer_extracted']}/14",
                  f"- correct: {totals['correct']}/14",
                  f"- correct by class: {report['correct_by_class']}",
                  f"- Trace compliant: {totals['trace_compliant']}/14",
                  f"- intermediate/final consistent: {totals['intermediate_final_consistent']}/14",
                  f"- input repetition: {totals['input_repetition']}/14",
                  f"- 192-token cap reached: {totals['token_cap_reached']}/14",
                  f"- passed: {report['passed']}", ""]
    lines += ["## Runtime and decision", "",
              f"- first run: {runtime_first:.1f}s",
              f"- resume run: {runtime_resume:.1f}s",
              f"- total wall time: {runtime_first + runtime_resume:.1f}s",
              f"- final-run process CPU utilization: {final['process_cpu_utilization_percent_final_run']:.1f}%",
              "- residual calibration processes: 0", "- adopted format: none", "",
              "Decision: **STOP_NO_PROMPT_PASSED**", "",
              "No formal Preflight, activation collection, Translator implementation, or training was run."]
    (OUT / "final_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
