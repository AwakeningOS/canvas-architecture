"""Generate the frozen Gate C v2.4 balanced dataset without model use."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20260719
N_VALUES = 15
MAX_OPERATION = 14
PATTERNS = {
    "train": ((1, -1), (-1, 1)),
    "validation_pool": ((1, 1), (-1, -1)),
    "test": ((1, -1, 1), (-1, 1, -1), (1, 1, -1), (-1, -1, 1)),
}
QUOTAS = {"train": 100, "preflight": 4, "validation": 35, "test": 20}


def canonical(start: int, operations: tuple[int, ...]) -> str:
    return f"start={start};ops={','.join(f'{value:+d}' for value in operations)}"


def opaque_id(source: str, key: str) -> str:
    digest = hashlib.sha256(f"gate-c-v2.4|{source}|{key}".encode()).hexdigest()[:20]
    return f"g24_{digest}"


def render(start: int, operations: tuple[int, ...]) -> tuple[str, str, int, list[int], str]:
    values, current = [], start
    for operation in operations:
        current += operation
        values.append(current)
    operation_text = ", then ".join(f"{value:+d}" for value in operations)
    plain = f"Start at {start}. Apply {operation_text}. Answer with one digit from 0 to 6."
    step = (f"Start: {start}\nOperations: {operation_text}\n"
            "Show each arithmetic step in order, then write Final answer as one digit from 0 to 6.")
    previous, target_lines = start, []
    for index, (operation, value) in enumerate(zip(operations, values), 1):
        target_lines.append(
            f"Step {index}: {previous} {'+' if operation > 0 else '-'} {abs(operation)} = {value}")
        previous = value
    target_lines.append(f"Final answer: {current}")
    return plain, step, current, values, "\n".join(target_lines)


def enumerate_pool(source: str, patterns: tuple[tuple[int, ...], ...]) -> list[dict]:
    rows = []
    for signs in patterns:
        for start in range(N_VALUES):
            for magnitudes in itertools.product(range(1, MAX_OPERATION + 1), repeat=len(signs)):
                operations = tuple(sign * magnitude for sign, magnitude in zip(signs, magnitudes))
                plain, step, answer, intermediate, step_target = render(start, operations)
                if answer not in range(7) or not all(0 <= value < N_VALUES for value in intermediate):
                    continue
                key = canonical(start, operations)
                rows.append({
                    "id": opaque_id(source, key), "source_pool": source,
                    "start": start, "operations": list(operations),
                    "sign_structure": ["+" if value > 0 else "-" for value in operations],
                    "answer": answer, "intermediate_values": intermediate,
                    "plain_prompt": plain, "step_prompt": step,
                    "step_target": step_target,
                })
    return sorted(rows, key=lambda row: row["id"])


def fewshots() -> list[dict]:
    specs = [(1, (-1,))] + [(0, (answer,)) for answer in range(1, 7)]
    rows = []
    for start, operations in specs:
        plain, step, answer, intermediate, step_target = render(start, operations)
        key = canonical(start, operations)
        rows.append({"id": opaque_id("fewshot", key), "start": start,
                     "operations": list(operations), "answer": answer,
                     "intermediate_values": intermediate, "plain_prompt": plain,
                     "step_prompt": step, "step_target": step_target})
    return rows


def shuffled_class(rows: list[dict], source: str, answer: int) -> list[dict]:
    selected = sorted((row for row in rows if row["answer"] == answer), key=lambda row: row["id"])
    rng = random.Random(f"{SEED}|{source}|{answer}")
    rng.shuffle(selected)
    return selected


def digest(ids: list[str]) -> str:
    packed = json.dumps(sorted(ids), separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def main() -> int:
    pools = {source: enumerate_pool(source, patterns) for source, patterns in PATTERNS.items()}
    selected = {split: [] for split in QUOTAS}
    unused = []
    for answer in range(7):
        train = shuffled_class(pools["train"], "train", answer)
        selected["train"] += train[:QUOTAS["train"]]
        unused += train[QUOTAS["train"]:]

        heldout = shuffled_class(pools["validation_pool"], "validation_pool", answer)
        preflight_end = QUOTAS["preflight"]
        validation_end = preflight_end + QUOTAS["validation"]
        selected["preflight"] += heldout[:preflight_end]
        selected["validation"] += heldout[preflight_end:validation_end]
        unused += heldout[validation_end:]

        test = shuffled_class(pools["test"], "test", answer)
        selected["test"] += test[:QUOTAS["test"]]
        unused += test[QUOTAS["test"]:]

    for split, rows in selected.items():
        for row in rows:
            row["split"] = split
    unused.sort(key=lambda row: (row["source_pool"], row["id"]))
    shots = fewshots()

    (ROOT / "balanced_dataset.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n"
                for split in ("train", "preflight", "validation", "test")
                for row in selected[split]), encoding="utf-8")
    (ROOT / "unselected_candidates.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in unused), encoding="utf-8")
    (ROOT / "fewshot_reservations.json").write_text(
        json.dumps(shots, indent=2) + "\n", encoding="utf-8")

    hashes = {
        "seed": SEED, "algorithm": "sha256(sorted opaque IDs as compact JSON)",
        "splits": {split: {"n_ids": len(rows), "sha256": digest([row["id"] for row in rows]),
                            "ids": sorted(row["id"] for row in rows)}
                   for split, rows in selected.items()},
        "unselected": {"n_ids": len(unused), "sha256": digest([row["id"] for row in unused])},
        "fewshot": {"n_ids": len(shots), "sha256": digest([row["id"] for row in shots])},
    }
    (ROOT / "split_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "version": "gate_c_v2_4_balanced_dataset", "selection_seed": SEED,
        "n_values": N_VALUES, "max_value": N_VALUES - 1,
        "max_operation": MAX_OPERATION, "final_answers": [0, 6],
        "quotas_per_class": QUOTAS,
        "candidate_class_counts": {
            source: dict(sorted(Counter(row["answer"] for row in rows).items()))
            for source, rows in pools.items()},
        "issued_totals": {split: len(rows) for split, rows in selected.items()},
        "unselected_total": len(unused), "fewshot_total": len(shots),
        "dataset_issued": True, "static_audit_required": True,
        "model_operations_performed": False,
    }
    (ROOT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

