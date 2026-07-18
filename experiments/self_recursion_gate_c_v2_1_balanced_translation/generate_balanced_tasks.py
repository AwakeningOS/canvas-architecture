"""Enumerate Gate C v2.1 candidates and issue data only if all gates can pass."""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SPLITS = {
    "train": ((1, -1), (-1, 1)),
    "validation": ((1, 1), (-1, -1)),
    "test": ((1, -1, 1), (-1, 1, -1), (1, 1, -1), (-1, -1, 1)),
}
MINIMUM = {"train": 100, "validation": 20, "test": 20}


def canonical(start: int, operations: tuple[int, ...]) -> str:
    return f"start={start};ops={','.join(f'{x:+d}' for x in operations)}"


def opaque_id(split: str, key: str) -> str:
    return f"{split[:3]}_{hashlib.sha256(key.encode()).hexdigest()[:16]}"


def render(start: int, operations: tuple[int, ...]) -> tuple[str, str, int, list[int]]:
    values, current = [], start
    for op in operations:
        current += op
        values.append(current)
    op_text = ", then ".join(f"{op:+d}" for op in operations)
    plain = f"Start at {start}. Apply {op_text}. Answer with one digit from 0 to 6."
    lines = [f"Start: {start}"]
    previous = start
    for index, (op, value) in enumerate(zip(operations, values), 1):
        lines.append(f"Step {index}: {previous} {'+' if op > 0 else '-'} {abs(op)} = {value}")
        previous = value
    lines.append(f"Final answer: {current}")
    return plain, "\n".join(lines), current, values


def enumerate_split(split: str, patterns: tuple[tuple[int, ...], ...]) -> list[dict]:
    rows = []
    for signs in patterns:
        for start in range(7):
            for magnitudes in itertools.product(range(1, 7), repeat=len(signs)):
                operations = tuple(s * m for s, m in zip(signs, magnitudes))
                plain, step, answer, intermediates = render(start, operations)
                if not all(0 <= value <= 6 for value in intermediates):
                    continue
                key = canonical(start, operations)
                rows.append({
                    "id": opaque_id(split, key), "split": split, "start": start,
                    "operations": list(operations), "sign_structure": ["+" if x > 0 else "-" for x in operations],
                    "answer": answer, "intermediates": intermediates,
                    "plain_prompt": plain, "step_prompt": step,
                })
    return sorted(rows, key=lambda row: row["id"])


def fewshots() -> list[dict]:
    specs = [(1, (-1,))] + [(0, (answer,)) for answer in range(1, 7)]
    rows = []
    for start, operations in specs:
        plain, step, answer, intermediates = render(start, operations)
        key = canonical(start, operations)
        rows.append({"id": opaque_id("fewshot", key), "start": start,
                     "operations": list(operations), "answer": answer,
                     "intermediates": intermediates, "plain_prompt": plain,
                     "step_prompt": step})
    return rows


def digest(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    candidates = {split: enumerate_split(split, patterns) for split, patterns in SPLITS.items()}
    shots = fewshots()
    capacity = {split: dict(sorted(Counter(row["answer"] for row in rows).items()))
                for split, rows in candidates.items()}
    enough = {split: min(counts.values()) >= MINIMUM[split]
              for split, counts in capacity.items()}

    with (ROOT / "candidate_tasks.jsonl").open("w", encoding="utf-8") as handle:
        for split in SPLITS:
            for row in candidates[split]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    (ROOT / "fewshot_reservations.json").write_text(
        json.dumps(shots, indent=2) + "\n", encoding="utf-8")

    issued = all(enough.values())
    selected = {}
    if issued:
        for split, rows in candidates.items():
            by_answer = {answer: [r for r in rows if r["answer"] == answer] for answer in range(7)}
            selected[split] = [row for answer in range(7)
                               for row in by_answer[answer][:MINIMUM[split]]]
        (ROOT / "balanced_tasks.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n"
                    for split in SPLITS for row in selected[split]), encoding="utf-8")

    frozen_source = selected if issued else candidates
    hashes = {
        "status": "issued_balanced_dataset" if issued else "frozen_candidate_universe_only",
        "algorithm": "sha256(sorted opaque IDs as compact JSON)",
        "splits": {split: {"n_ids": len(rows), "sha256": digest([r["id"] for r in rows]),
                            "ids": sorted(r["id"] for r in rows)}
                   for split, rows in frozen_source.items()},
        "fewshot": {"n_ids": len(shots), "sha256": digest([r["id"] for r in shots]),
                    "ids": sorted(r["id"] for r in shots)},
    }
    (ROOT / "split_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "version": "gate_c_v2_1_balanced_translation",
        "dataset_issued": issued,
        "decision": "READY_FOR_STATIC_AUDIT" if issued else "STOP_INSUFFICIENT_UNIQUE_SPACE",
        "model_operations_performed": False,
        "candidate_counts": {s: len(r) for s, r in candidates.items()},
        "candidate_class_counts": capacity,
        "required_per_class": MINIMUM,
        "split_capacity_met": enough,
        "operation_structures": {s: [["+" if x > 0 else "-" for x in p] for p in patterns]
                                 for s, patterns in SPLITS.items()},
        "fewshot_policy": "seven reserved depth-1 examples; excluded structurally",
        "artifacts": {"candidates": "candidate_tasks.jsonl", "fewshots": "fewshot_reservations.json",
                      "issued_dataset": "balanced_tasks.jsonl" if issued else None,
                      "hashes": "split_hashes.json"},
    }
    (ROOT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0 if issued else 2


if __name__ == "__main__":
    raise SystemExit(main())

