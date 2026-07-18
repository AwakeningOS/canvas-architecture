"""Freeze the K=1 structural split and emit K=1 clean-pass items.

Approved scope: preparation only (no model). Structure = (A_start, move
sequence); B-only surface variants never straddle Train/Val. Same split
procedure and seed as the K=2 audit (audit_gate_c_v2_pairs.py); the K=2
split itself is NOT touched, K=3 test is NOT touched. The split is frozen
(IDs + sha256) BEFORE the clean pass runs.

Note: of the 72 valid K=1 configurations, 6 serve as the K=1 few-shot
exemplars and are excluded by the generator, leaving 66 evaluation items.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_c_v1_data import enumerate_items  # noqa: E402

SPLIT_SEED = 20260721
VAL_STRUCTURE_FRACTION = 0.2


def sha(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()[:16]


def main() -> None:
    items = enumerate_items(1)
    out_items = [{"id": f"k1_{i:04d}", **t} for i, t in enumerate(items)]

    structures = sorted({(t["a"], tuple(t["moves"])) for t in items})
    rng = random.Random(SPLIT_SEED)
    shuffled = structures[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(structures) * VAL_STRUCTURE_FRACTION))
    val_structures = sorted(shuffled[:n_val])

    train_ids, val_ids = [], []
    for t in out_items:
        key = (t["a"], tuple(t["moves"]))
        (val_ids if key in set(val_structures) else train_ids).append(t["id"])

    split = {
        "split_seed": SPLIT_SEED,
        "n_valid_configs": 72,
        "n_fewshot_exemplars": 6,
        "n_items": len(out_items),
        "n_structures": len(structures),
        "val_structures": [[a, list(m)] for a, m in val_structures],
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "hashes": {"train": sha(train_ids), "val": sha(val_ids)},
        "frozen_before_clean_pass": True,
    }
    (ROOT / "results" / "gate_c_v2_k1_items.json").write_text(
        json.dumps(out_items, indent=2) + "\n", encoding="utf-8")
    (ROOT / "results" / "gate_c_v2_k1_split.json").write_text(
        json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: split[k] for k in
                      ("n_items", "n_structures", "val_structures", "hashes")}, indent=2))


if __name__ == "__main__":
    main()
