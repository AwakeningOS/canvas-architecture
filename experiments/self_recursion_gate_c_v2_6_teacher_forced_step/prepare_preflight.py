"""Freeze a new balanced 28-item preflight without model operations."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V24 = ROOT.parent / "self_recursion_gate_c_v2_4_balanced_dataset"
V25 = ROOT.parent / "self_recursion_gate_c_v2_5_step_prompt_calibration"
SEED = 20260719


def digest(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def prompts(row: dict) -> tuple[str, str]:
    operations = row["operations"]
    operation_text = ", then ".join(f"{value:+d}" for value in operations)
    intermediate = row["start"] + operations[0]
    plain = f"Start at {row['start']}. Apply {operation_text}.\nFinal answer: "
    step = (f"Start at {row['start']}.\n"
            f"After the first operation ({operations[0]:+d}), the value is {intermediate}.\n"
            f"Now apply {operations[1]:+d}.\nFinal answer: ")
    return plain, step


def main() -> int:
    unused = [json.loads(line) for line in (V24 / "unselected_candidates.jsonl").read_text().splitlines() if line]
    pool = [row for row in unused if row["source_pool"] == "validation_pool"]
    selected = []
    for answer in range(7):
        candidates = sorted((row for row in pool if row["answer"] == answer), key=lambda row: row["id"])
        rng = random.Random(f"gate-c-v2.6|{SEED}|{answer}")
        rng.shuffle(candidates)
        if len(candidates) < 4:
            raise RuntimeError(f"insufficient unused Validation candidates for answer {answer}")
        for row in candidates[:4]:
            row = dict(row)
            row["split"] = "v2_6_preflight"
            row["plain_prompt"], row["step_prompt"] = prompts(row)
            selected.append(row)
    selected.sort(key=lambda row: (row["answer"], row["id"]))

    formal = [json.loads(line) for line in (V24 / "balanced_dataset.jsonl").read_text().splitlines() if line]
    calibration = json.loads((V25 / "calibration_items.json").read_text())
    selected_paths = {(row["start"], tuple(row["operations"])) for row in selected}
    formal_paths = {(row["start"], tuple(row["operations"])) for row in formal}
    calibration_paths = {(row["start"], tuple(row["operations"])) for row in calibration}
    if selected_paths & formal_paths or selected_paths & calibration_paths:
        raise RuntimeError("cross-experiment path overlap")
    if any(row["step_target"] in row["step_prompt"] for row in selected):
        raise RuntimeError("answer target leaked into Step prompt")

    (ROOT / "preflight_items.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    frozen = {
        "selection_seed": SEED, "source": "v2.4 unselected Validation pool",
        "n_items": len(selected), "class_counts": dict(sorted(Counter(row["answer"] for row in selected).items())),
        "ids": [row["id"] for row in selected], "ids_sha256": digest([row["id"] for row in selected]),
        "formal_overlap": 0, "old_preflight_overlap": 0, "v2_5_calibration_overlap": 0,
        "fewshot_overlap": 0, "model_operations_performed": False,
    }
    (ROOT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

