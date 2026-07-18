"""Static range feasibility survey for Gate C; performs no model operations."""
from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATTERNS = {
    "train": ((1, -1), (-1, 1)),
    "validation": ((1, 1), (-1, -1)),
    "test": ((1, -1, 1), (-1, 1, -1), (1, 1, -1), (-1, -1, 1)),
}
REQUIRED = {"train": 100, "validation": 20, "test": 20}
OPERATION_MAGNITUDES = tuple(range(1, 11))
FINAL_ANSWERS = tuple(range(7))
REQUESTED_RANGES = (7, 10, 14, 20)
EXHAUSTIVE_RANGE = range(7, 61)


def counts_for(n_values: int, patterns: tuple[tuple[int, ...], ...]) -> list[int]:
    counts = Counter()
    for signs in patterns:
        for start in range(n_values):
            for magnitudes in itertools.product(OPERATION_MAGNITUDES, repeat=len(signs)):
                value = start
                for sign, magnitude in zip(signs, magnitudes):
                    value += sign * magnitude
                    if not 0 <= value < n_values:
                        break
                else:
                    if value in FINAL_ANSWERS:
                        counts[value] += 1
    return [counts[answer] for answer in FINAL_ANSWERS]


def main() -> int:
    rows = []
    for n_values in EXHAUSTIVE_RANGE:
        counts = {split: counts_for(n_values, patterns)
                  for split, patterns in PATTERNS.items()}
        passed = {split: min(values) >= REQUIRED[split]
                  for split, values in counts.items()}
        rows.append({"n_values": n_values, "allowed_range": [0, n_values - 1],
                     "class_counts": counts, "split_minima_met": passed,
                     "all_minima_met": all(passed.values())})

    first_passing = next((row for row in rows if row["all_minima_met"]), None)
    plateau = rows[-1]["class_counts"]
    plateau_start = None
    for index, row in enumerate(rows):
        if all(later["class_counts"] == plateau for later in rows[index:]):
            plateau_start = row["n_values"]
            break
    report = {
        "scope": "model-independent feasibility count only",
        "range_definition": "N values means start/intermediates in 0..N-1",
        "final_answers": list(FINAL_ANSWERS),
        "operation_magnitudes": [1, 10],
        "structures": {split: [["+" if sign > 0 else "-" for sign in pattern]
                               for pattern in patterns]
                       for split, patterns in PATTERNS.items()},
        "required_per_class": REQUIRED,
        "requested_range_rows": [row for row in rows if row["n_values"] in REQUESTED_RANGES],
        "exhaustive_sweep": {"first_n_values": rows[0]["n_values"],
                             "last_n_values": rows[-1]["n_values"],
                             "rows": rows},
        "first_passing_n_values": first_passing["n_values"] if first_passing else None,
        "plateau_from_n_values": plateau_start,
        "plateau_class_counts": plateau,
        "decision": "RANGE_FOUND" if first_passing else "STOP_RANGE_WIDENING_INSUFFICIENT",
        "model_operations_performed": False,
        "dataset_generated": False,
    }
    (ROOT / "feasibility_counts.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["# Gate C v2.2 Range Feasibility", "",
             "Static enumeration only; no model was loaded and no dataset was selected.", "",
             "| N values | Allowed range | Train classes 0..6 | Validation classes 0..6 | Test classes 0..6 | All pass |",
             "|---:|---:|---|---|---|---|"]
    for row in report["requested_range_rows"]:
        c = row["class_counts"]
        lines.append(f"| {row['n_values']} | 0..{row['n_values'] - 1} | {c['train']} | {c['validation']} | {c['test']} | {row['all_minima_met']} |")
    lines += ["", "## Result", "",
              f"An exhaustive sweep of N=7..60 found no passing range. Counts plateau from N={plateau_start}.", "",
              f"Plateau Train counts: `{plateau['train']}` (requires at least 100 in every class).",
              f"Plateau Validation counts: `{plateau['validation']}`.",
              f"Plateau Test counts: `{plateau['test']}`.", "",
              "With final answers fixed to 0..6 and operation magnitudes capped at 10, widening only the allowed start/intermediate range cannot create additional Train paths for low final classes after saturation.", "",
              "Decision: **STOP_RANGE_WIDENING_INSUFFICIENT**", "",
              "No balanced dataset was generated; clean preflight remains prohibited."]
    (ROOT / "feasibility_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if first_passing else 2


if __name__ == "__main__":
    raise SystemExit(main())

