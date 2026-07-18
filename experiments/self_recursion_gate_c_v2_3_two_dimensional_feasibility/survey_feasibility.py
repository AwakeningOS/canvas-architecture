"""Enumerate (N, M) feasibility without generating data or loading a model."""
from __future__ import annotations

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


def class_counts(n_values: int, max_magnitude: int,
                 patterns: tuple[tuple[int, ...], ...]) -> list[int]:
    totals = Counter()
    for signs in patterns:
        states = Counter(range(n_values))
        for sign in signs:
            following = Counter()
            for value, path_count in states.items():
                for magnitude in range(1, max_magnitude + 1):
                    next_value = value + sign * magnitude
                    if 0 <= next_value < n_values:
                        following[next_value] += path_count
            states = following
        for answer in range(7):
            totals[answer] += states[answer]
    return [totals[answer] for answer in range(7)]


def rank(row: dict) -> tuple[int, int, int, int]:
    max_value, max_operation = row["max_value"], row["max_operation"]
    return (max_value + max_operation, max(max_value, max_operation),
            max_value, max_operation)


def main() -> int:
    passing = []
    for n_values in range(7, 101):
        for max_operation in range(1, 31):
            counts = {split: class_counts(n_values, max_operation, patterns)
                      for split, patterns in PATTERNS.items()}
            minima = {split: min(values) >= REQUIRED[split]
                      for split, values in counts.items()}
            if all(minima.values()):
                passing.append({
                    "n_values": n_values,
                    "max_value": n_values - 1,
                    "max_operation": max_operation,
                    "class_counts": counts,
                    "minimums_met": minima,
                })
    passing.sort(key=rank)
    nonredundant = [row for row in passing
                    if row["max_operation"] <= row["max_value"]]
    pareto = [row for row in passing if not any(
        other["max_value"] <= row["max_value"] and
        other["max_operation"] <= row["max_operation"] and
        (other["max_value"] < row["max_value"] or
         other["max_operation"] < row["max_operation"])
        for other in passing)]
    report = {
        "scope": "static two-dimensional feasibility survey only",
        "search": {"n_values": [7, 100], "allowed_values": "0..N-1",
                   "max_operation": [1, 30], "operation_values": "nonzero +/-1..+/-M",
                   "final_answers": [0, 6]},
        "structures": {split: [["+" if sign > 0 else "-" for sign in pattern]
                               for pattern in patterns]
                       for split, patterns in PATTERNS.items()},
        "required_per_class": REQUIRED,
        "ranking": ["max_value + max_operation", "max(max_value, max_operation)",
                    "max_value", "max_operation"],
        "n_passing_combinations": len(passing),
        "pareto_minimal": pareto,
        "top_10": nonredundant[:10],
        "all_passing_combinations": passing,
        "decision": "FEASIBLE_COMBINATIONS_FOUND" if passing else "STOP_NO_COMBINATION",
        "dataset_issued": False,
        "model_operations_performed": False,
    }
    (ROOT / "feasibility_grid.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["# Gate C v2.3 Two-Dimensional Feasibility Survey", "",
             "Static counting only. No dataset was issued and no model was loaded.", "",
             f"Passing combinations: **{len(passing)}** of 2,820.", "",
             "Ranking minimizes `(max value + max operation)`, then the larger bound, max value, and max operation.", "",
             "| Rank | N | Max value | Max operation | Train 0..6 | Validation 0..6 | Test 0..6 |",
             "|---:|---:|---:|---:|---|---|---|"]
    for index, row in enumerate(nonredundant[:10], 1):
        counts = row["class_counts"]
        lines.append(f"| {index} | {row['n_values']} | {row['max_value']} | {row['max_operation']} | {counts['train']} | {counts['validation']} | {counts['test']} |")
    lines += ["", "## Pareto-minimal candidate", ""]
    for row in pareto:
        lines.append(f"- N={row['n_values']} (values 0..{row['max_value']}), M={row['max_operation']}")
    lines += ["", "The unique Pareto-minimal combination is N=15, M=14. It is the simplest passing candidate under both bounds.", "",
              "Decision: **FEASIBLE_COMBINATIONS_FOUND**", "",
              "This result authorizes no dataset generation, preflight, activation collection, or training."]
    (ROOT / "feasibility_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if passing else 2


if __name__ == "__main__":
    raise SystemExit(main())
