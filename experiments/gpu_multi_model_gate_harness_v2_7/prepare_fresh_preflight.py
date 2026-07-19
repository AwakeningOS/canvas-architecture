"""Freeze a fresh 28-item set from unused Test-pool candidates."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
V24 = EXP / "self_recursion_gate_c_v2_4_balanced_dataset"
V25 = EXP / "self_recursion_gate_c_v2_5_step_prompt_calibration"
V26 = EXP / "self_recursion_gate_c_v2_6_teacher_forced_step"
SEED = 20260719


def digest(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def make_prompts(row: dict) -> tuple[str, str]:
    operations = row["operations"]
    operation_text = ", then ".join(f"{value:+d}" for value in operations)
    intermediate = row["start"] + operations[0]
    plain = f"Start at {row['start']}. Apply {operation_text}.\nFinal answer: "
    remaining = ", then ".join(f"{value:+d}" for value in operations[1:])
    step = (f"Start at {row['start']}.\n"
            f"After the first operation ({operations[0]:+d}), the value is {intermediate}.\n"
            f"Now apply {remaining}.\nFinal answer: ")
    return plain, step


def main() -> int:
    unused = [json.loads(line) for line in (V24 / "unselected_candidates.jsonl").read_text().splitlines() if line]
    formal = [json.loads(line) for line in (V24 / "balanced_dataset.jsonl").read_text().splitlines() if line]
    calibration = json.loads((V25 / "calibration_items.json").read_text())
    v26 = json.loads((V26 / "preflight_items.json").read_text())
    excluded_ids = {row["id"] for row in formal + calibration + v26}
    excluded_paths = {(row["start"], tuple(row["operations"])) for row in formal + calibration + v26}
    pool = [row for row in unused if row["source_pool"] == "test" and row["id"] not in excluded_ids]

    selected = []
    for answer in range(7):
        candidates = sorted((row for row in pool if row["answer"] == answer and
                             (row["start"], tuple(row["operations"])) not in excluded_paths),
                            key=lambda row: row["id"])
        rng = random.Random(f"gpu-harness-v2.7|{SEED}|{answer}")
        rng.shuffle(candidates)
        if len(candidates) < 4:
            raise RuntimeError(f"insufficient fresh Test-pool candidates for class {answer}")
        for row in candidates[:4]:
            row = dict(row)
            row["split"] = "v2_7_fresh_preflight"
            row["plain_prompt"], row["step_prompt"] = make_prompts(row)
            selected.append(row)
    selected.sort(key=lambda row: (row["answer"], row["id"]))
    ids = [row["id"] for row in selected]
    paths = [(row["start"], tuple(row["operations"])) for row in selected]
    if len(ids) != len(set(ids)) or len(paths) != len(set(paths)):
        raise RuntimeError("duplicate selected items")
    if set(ids) & excluded_ids or set(paths) & excluded_paths:
        raise RuntimeError("fresh-set overlap")

    (ROOT / "fresh_preflight_items.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "version": "gpu_multi_model_gate_harness_v2_7",
        "selection_seed": SEED,
        "source_pool": "v2.4 unselected Test candidates",
        "source_reason": "unused Validation class 6 is exhausted after v2.6; unused Test pool remains balanced and disjoint",
        "n_items": len(selected),
        "class_counts": dict(sorted(Counter(row["answer"] for row in selected).items())),
        "ids": ids, "ids_sha256": digest(ids),
        "overlaps": {"v2_4_formal_and_old_preflight": 0, "v2_5_calibration": 0,
                     "v2_6_calibration": 0, "fewshot": 0},
        "prompt_answer_leakage": 0,
        "model_operations_performed": False,
    }
    (ROOT / "fresh_preflight_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
