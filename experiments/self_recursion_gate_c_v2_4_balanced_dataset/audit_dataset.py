"""Independent static audit of the issued Gate C v2.4 dataset."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_TOTAL = {"train": 700, "preflight": 28, "validation": 245, "test": 140}
EXPECTED_PER_CLASS = {"train": 100, "preflight": 4, "validation": 35, "test": 20}
EXPECTED_STRUCTURES = {
    "train": {("+", "-"), ("-", "+")},
    "preflight": {("+", "+"), ("-", "-")},
    "validation": {("+", "+"), ("-", "-")},
    "test": {("+", "-", "+"), ("-", "+", "-"), ("+", "+", "-"), ("-", "-", "+")},
}


def canonical(row: dict) -> tuple[int, tuple[int, ...]]:
    return row["start"], tuple(row["operations"])


def expected_step_target(row: dict) -> str:
    previous, lines = row["start"], []
    for index, operation in enumerate(row["operations"], 1):
        value = previous + operation
        lines.append(f"Step {index}: {previous} {'+' if operation > 0 else '-'} {abs(operation)} = {value}")
        previous = value
    lines.append(f"Final answer: {previous}")
    return "\n".join(lines)


def digest(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    rows = [json.loads(line) for line in (ROOT / "balanced_dataset.jsonl").read_text().splitlines() if line]
    unused = [json.loads(line) for line in (ROOT / "unselected_candidates.jsonl").read_text().splitlines() if line]
    shots = json.loads((ROOT / "fewshot_reservations.json").read_text())
    frozen = json.loads((ROOT / "split_hashes.json").read_text())
    by_split = {split: [row for row in rows if row["split"] == split] for split in EXPECTED_TOTAL}

    ids = [row["id"] for row in rows]
    paths = [canonical(row) for row in rows]
    prompts = [(kind, row[f"{kind}_prompt"]) for row in rows for kind in ("plain", "step")]
    unused_ids = {row["id"] for row in unused}
    unused_paths = {canonical(row) for row in unused}
    shot_paths = {canonical(row) for row in shots}
    duplicates = {
        "ids": len(ids) - len(set(ids)),
        "calculation_paths": len(paths) - len(set(paths)),
        "model_prompts": len(prompts) - len(set(prompts)),
        "selected_unselected_ids": len(set(ids) & unused_ids),
        "selected_unselected_paths": len(set(paths) & unused_paths),
    }
    class_counts = {split: dict(sorted(Counter(row["answer"] for row in split_rows).items()))
                    for split, split_rows in by_split.items()}
    totals_ok = {split: len(by_split[split]) == total for split, total in EXPECTED_TOTAL.items()}
    balance_ok = {split: all(class_counts[split].get(answer) == EXPECTED_PER_CLASS[split]
                             for answer in range(7)) for split in EXPECTED_TOTAL}
    structure_errors = sum(tuple(row["sign_structure"]) not in EXPECTED_STRUCTURES[row["split"]]
                           for row in rows)
    range_errors = sum(not all(0 <= value <= 14 for value in row["intermediate_values"])
                       or row["answer"] not in range(7) for row in rows)
    semantic_errors = sum(row["start"] + sum(row["operations"]) != row["answer"] for row in rows)
    step_errors = sum(row["step_target"] != expected_step_target(row) for row in rows)
    fewshot_overlap = sum(path in shot_paths for path in paths)
    prompt_answer_leakage = sum(
        bool(re.search(r"(?:Final answer\s*:\s*[0-6]|Answer\s*:\s*[0-6])", row["plain_prompt"] + "\n" + row["step_prompt"], re.I))
        for row in rows)
    id_filename_leakage = sum(bool(re.search(r"(?:answer|truth|label|class)[_-]?[0-6]", row["id"], re.I))
                              for row in rows) + sum(
        bool(re.search(r"(?:answer|truth|label|class)[_-]?[0-6]", path.name, re.I))
        for path in ROOT.iterdir() if path.is_file())
    hash_errors = sum(
        frozen["splits"][split]["n_ids"] != len(split_rows) or
        frozen["splits"][split]["sha256"] != digest([row["id"] for row in split_rows])
        for split, split_rows in by_split.items())

    gates = {
        "exact_totals": all(totals_ok.values()), "perfect_class_balance": all(balance_ok.values()),
        "zero_duplicates": all(value == 0 for value in duplicates.values()),
        "structure_separation": structure_errors == 0,
        "semantic_and_step_correctness": semantic_errors == step_errors == range_errors == 0,
        "fewshot_separation": fewshot_overlap == 0,
        "zero_model_facing_answer_leakage": prompt_answer_leakage == id_filename_leakage == 0,
        "frozen_hashes_match": hash_errors == 0,
    }
    passed = all(gates.values())
    report = {
        "scope": "static dataset audit only", "totals": {s: len(v) for s, v in by_split.items()},
        "class_counts": class_counts, "structures": {s: sorted([list(x) for x in v])
                                                       for s, v in EXPECTED_STRUCTURES.items()},
        "duplicates": duplicates, "leakage_detections": prompt_answer_leakage + id_filename_leakage,
        "fewshot_overlaps": fewshot_overlap, "structure_errors": structure_errors,
        "semantic_errors": semantic_errors, "step_errors": step_errors, "range_errors": range_errors,
        "unselected_candidates": len(unused), "hash_errors": hash_errors,
        "gates": gates, "all_static_gates_pass": passed,
        "decision": "DATASET_FROZEN_MAY_REQUEST_PREFLIGHT" if passed else "STOP_STATIC_AUDIT_FAILED",
        "model_operations_performed": False,
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "static_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Gate C v2.4 Balanced Dataset Static Audit", "",
             "No model was loaded or executed.", ""]
    for split in EXPECTED_TOTAL:
        lines += [f"- {split}: {report['totals'][split]} total; classes {class_counts[split]}; structures {report['structures'][split]}"]
    lines += ["", f"- duplicates: {duplicates}", f"- leakage detections: {report['leakage_detections']}",
              f"- few-shot overlaps: {fewshot_overlap}", f"- unselected candidates retained: {len(unused)}",
              f"- semantic/step/range errors: {semantic_errors}/{step_errors}/{range_errors}",
              f"- hash errors: {hash_errors}", "", f"All static gates PASS: **{passed}**", "",
              f"Decision: **{report['decision']}**"]
    (results / "static_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

