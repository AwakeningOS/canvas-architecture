"""Independent static audit for Gate C v2.1 artifacts. No model imports."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXPECTED = {
    "train": {("+", "-"), ("-", "+")},
    "validation": {("+", "+"), ("-", "-")},
    "test": {("+", "-", "+"), ("-", "+", "-"), ("+", "+", "-"), ("-", "-", "+")},
}
MINIMUM = {"train": 100, "validation": 20, "test": 20}


def parse_step(row: dict) -> tuple[bool, int | None]:
    lines = row["step_prompt"].splitlines()
    current = row["start"]
    if lines[0] != f"Start: {current}":
        return False, None
    for index, op in enumerate(row["operations"], 1):
        expected = current + op
        line = f"Step {index}: {current} {'+' if op > 0 else '-'} {abs(op)} = {expected}"
        if lines[index] != line:
            return False, None
        current = expected
    return lines[-1] == f"Final answer: {current}", current


def main() -> int:
    manifest = json.loads((ROOT / "dataset_manifest.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "candidate_tasks.jsonl").read_text().splitlines() if line]
    fewshots = json.loads((ROOT / "fewshot_reservations.json").read_text())
    by_split = {split: [r for r in rows if r["split"] == split] for split in EXPECTED}

    prompt_dupes = len(rows) * 2 - len({(kind, r[f"{kind}_prompt"]) for r in rows for kind in ("plain", "step")})
    keys = [(r["start"], tuple(r["operations"])) for r in rows]
    problem_dupes = len(keys) - len(set(keys))
    ids = [r["id"] for r in rows]
    id_dupes = len(ids) - len(set(ids))
    shot_keys = {(r["start"], tuple(r["operations"])) for r in fewshots}
    fewshot_overlap = sum(key in shot_keys for key in keys)
    structures_bad = sum(tuple(r["sign_structure"]) not in EXPECTED[r["split"]] for r in rows)
    range_bad = sum(not all(0 <= x <= 6 for x in r["intermediates"]) for r in rows)
    arithmetic_bad = 0
    meaning_bad = 0
    for row in rows:
        step_ok, step_answer = parse_step(row)
        arithmetic_bad += not step_ok
        plain_match = re.fullmatch(r"Start at (\d)\. Apply ([+\-]\d(?:, then [+\-]\d)*?)\. Answer with one digit from 0 to 6\.", row["plain_prompt"])
        plain_answer = row["start"] + sum(row["operations"])
        meaning_bad += (not plain_match or plain_answer != row["answer"] or step_answer != row["answer"])
    answer_leakage = sum(bool(re.search(r"(?:answer|truth|label|class)[_-]?[0-6]", r["id"], re.I)) for r in rows)
    filename_leakage = sum(bool(re.search(r"(?:answer|truth|label|class)[_-]?[0-6]", p.name, re.I))
                           for p in ROOT.iterdir() if p.is_file())

    class_counts = {split: dict(sorted(Counter(r["answer"] for r in split_rows).items()))
                    for split, split_rows in by_split.items()}
    balance_diff = {split: max(counts.values()) - min(counts.values())
                    for split, counts in class_counts.items()}
    minima_met = {split: min(counts.values()) >= MINIMUM[split]
                  for split, counts in class_counts.items()}
    gates = {
        "minimum_counts": all(minima_met.values()),
        "perfect_class_balance": all(value == 0 for value in balance_diff.values()),
        "structure_separation": structures_bad == 0,
        "zero_duplicates": prompt_dupes == problem_dupes == id_dupes == 0,
        "plain_step_semantics_match": meaning_bad == arithmetic_bad == range_bad == 0,
        "zero_answer_leakage": answer_leakage == filename_leakage == 0,
        "fewshot_separation": fewshot_overlap == 0,
    }
    all_pass = all(gates.values()) and manifest["dataset_issued"]
    report = {
        "scope": "static candidate-space audit; no model operations",
        "dataset_issued": manifest["dataset_issued"],
        "totals": {s: len(v) for s, v in by_split.items()},
        "class_counts": class_counts, "required_per_class": MINIMUM,
        "operation_structures": {s: sorted([list(x) for x in v]) for s, v in EXPECTED.items()},
        "duplicates": {"prompt": prompt_dupes, "problem": problem_dupes, "cross_split_id": id_dupes},
        "leakage_detections": answer_leakage + filename_leakage,
        "fewshot_overlaps": fewshot_overlap,
        "semantic_errors": {"plain_step_mismatch": meaning_bad, "step_arithmetic": arithmetic_bad,
                            "range": range_bad},
        "class_balance_difference": balance_diff, "minimums_met": minima_met,
        "gates": gates, "all_stop_conditions_pass": all_pass,
        "decision": "MAY_REQUEST_CLEAN_PREFLIGHT" if all_pass else "STOP_INSUFFICIENT_UNIQUE_SPACE",
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "static_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Gate C v2.1 Static Audit", "", "No model was loaded or executed.", ""]
    for split in EXPECTED:
        lines += [f"## {split}", "", f"- candidate total: {report['totals'][split]}",
                  f"- per-class counts: {class_counts[split]}",
                  f"- required per class: {MINIMUM[split]}",
                  f"- minimum met: {minima_met[split]}",
                  f"- class-count difference: {balance_diff[split]}", ""]
    lines += ["## Integrity", "", f"- duplicates: {report['duplicates']}",
              f"- leakage detections: {report['leakage_detections']}",
              f"- few-shot overlaps: {fewshot_overlap}",
              f"- semantic errors: {report['semantic_errors']}",
              f"- structure violations: {structures_bad}", "", "## Decision", "",
              f"All stopping conditions PASS: **{all_pass}**", "",
              f"Decision: **{report['decision']}**", "",
              "The unique finite space is too small in Train and Validation. No balanced dataset was issued."]
    (RESULTS / "static_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

