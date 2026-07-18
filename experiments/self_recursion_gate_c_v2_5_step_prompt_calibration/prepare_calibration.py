"""Freeze 14 calibration items and six examples without model execution."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V24 = ROOT.parent / "self_recursion_gate_c_v2_4_balanced_dataset"
SEED = 20260719


def digest(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    unused = [json.loads(line) for line in (V24 / "unselected_candidates.jsonl").read_text().splitlines() if line]
    train = [row for row in unused if row["source_pool"] == "train"]
    selected = []
    for answer in range(7):
        pool = sorted((row for row in train if row["answer"] == answer), key=lambda row: row["id"])
        rng = random.Random(f"gate-c-v2.5|{SEED}|calibration|{answer}")
        rng.shuffle(pool)
        if len(pool) < 2:
            raise RuntimeError(f"insufficient unused Train candidates for answer {answer}")
        for row in pool[:2]:
            row = dict(row)
            row["split"] = "prompt_calibration"
            selected.append(row)
    selected.sort(key=lambda row: (row["answer"], row["id"]))

    example_specs = [
        (1, (-1,)),   # answer 0, negative
        (0, (1,)),    # answer 1, positive
        (3, (-1,)),   # answer 2, negative
        (0, (4,)),    # answer 4, positive
        (6, (-1,)),   # answer 5, negative
        (0, (6,)),    # answer 6, positive
    ]
    examples = []
    for index, (start, operations) in enumerate(example_specs):
        answer = start + sum(operations)
        examples.append({"id": f"g25_example_{index}", "start": start,
                         "operations": list(operations), "answer": answer,
                         "direction": "+" if operations[0] > 0 else "-"})

    (ROOT / "calibration_items.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    (ROOT / "fewshot_examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    frozen = {
        "selection_seed": SEED, "source": "v2.4 unselected Train candidates only",
        "n_items": len(selected), "class_counts": dict(sorted(Counter(row["answer"] for row in selected).items())),
        "ids": [row["id"] for row in selected], "ids_sha256": digest([row["id"] for row in selected]),
        "fewshot_ids": [row["id"] for row in examples],
        "fewshot_sha256": digest([row["id"] for row in examples]),
        "old_preflight_items_used": 0, "model_operations_performed": False,
    }
    (ROOT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

