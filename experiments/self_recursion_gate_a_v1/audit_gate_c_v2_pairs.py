"""Gate C v2 static pair audit - approved scope ONLY (no model, no forwards).

From the committed K=2 clean results, before any activation harvesting:
  - structural Train/Val split of K=2 (structure = (A_start, move sequence);
    B-only variants never straddle the split), deterministic seed
  - eligible translator pairs per split under the strict rule
    (plain correct AND decomposed correct AND answers agree) and under the
    relaxed rule (self-answers agree, truth ignored)
  - per-answer-class counts with minima (train >= 5, val >= 3 per class)
  - low-rank parameter counts for rank 1/2/4/8/16
  - frozen ID lists + sha256 hashes for Train / Val / K=3 Test
    (K=3 items are frozen BY ID ONLY - their activations are deliberately
    not collected until the translator design is locked)
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_c_v1_data import enumerate_items  # noqa: E402

SPLIT_SEED = 20260721
VAL_STRUCTURE_FRACTION = 0.2
DIM = 1024
RANKS = (1, 2, 4, 8, 16)
MIN_TRAIN_PER_CLASS = 5
MIN_VAL_PER_CLASS = 3


def sha(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()[:16]


def main() -> None:
    items = json.loads((ROOT / "results" / "gate_c_v1_items.json").read_text(encoding="utf-8"))
    clean = {}
    for line in (ROOT / "results" / "gate_c_v1_clean_run" / "results.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                clean[row["id"]] = row["payload"]

    structures = sorted({(t["a"], tuple(t["moves"])) for t in items})
    rng = random.Random(SPLIT_SEED)
    shuffled = structures[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(structures) * VAL_STRUCTURE_FRACTION))
    val_structures = set(shuffled[:n_val])

    split = {"train": [], "val": []}
    for t in items:
        key = "val" if (t["a"], tuple(t["moves"])) in val_structures else "train"
        split[key].append(t)

    def classify(rows):
        strict, relaxed = [], []
        per_class_strict = {str(d): 0 for d in range(7)}
        agree = 0
        for t in rows:
            c = clean[t["id"]]
            answers_agree = (c["decomposed_answer"] is not None
                             and c["plain_answer"] == c["decomposed_answer"])
            agree += answers_agree
            if answers_agree:
                relaxed.append(t["id"])
                if c["plain_correct"] and c["decomposed_correct"]:
                    strict.append(t["id"])
                    per_class_strict[str(t["truth"])] += 1
        return strict, relaxed, per_class_strict, agree

    report = {"split_seed": SPLIT_SEED,
              "n_structures": len(structures),
              "n_val_structures": n_val,
              "splits": {}}
    minima_ok = True
    for key, minimum in (("train", MIN_TRAIN_PER_CLASS), ("val", MIN_VAL_PER_CLASS)):
        strict, relaxed, per_class, agree = classify(split[key])
        classes_ok = {cls: count >= minimum for cls, count in per_class.items()}
        minima_ok &= all(classes_ok.values())
        report["splits"][key] = {
            "n_items": len(split[key]),
            "n_answers_agree": agree,
            "n_eligible_strict": len(strict),
            "n_eligible_relaxed": len(relaxed),
            "strict_per_answer_class": per_class,
            "class_minimum": minimum,
            "classes_meeting_minimum": classes_ok,
        }

    report["rank_params"] = {
        str(r): {"low_rank_only": 2 * DIM * r, "with_layernorm": 2 * DIM * r + 2 * DIM}
        for r in RANKS}
    report["class_minima_all_met_strict"] = minima_ok

    k3_ids = [f"k3_{i:04d}" for i in range(len(enumerate_items(3)))]
    report["frozen_ids"] = {
        "train_ids": sorted(t["id"] for t in split["train"]),
        "val_ids": sorted(t["id"] for t in split["val"]),
        "k3_test_ids": k3_ids,
        "hashes": {
            "train": sha([t["id"] for t in split["train"]]),
            "val": sha([t["id"] for t in split["val"]]),
            "k3_test": sha(k3_ids),
        },
        "note": "K=3 test frozen by ID only; activations not collected until design locked",
    }
    (ROOT / "results" / "gate_c_v2_pair_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["# Gate C v2 Static Pair Audit (no model, no forwards)", "",
             f"K=2 structures: {len(structures)} (val {n_val}); split seed {SPLIT_SEED}.", ""]
    for key in ("train", "val"):
        s = report["splits"][key]
        lines += [f"## {key}: {s['n_items']} items",
                  f"- answers agree: {s['n_answers_agree']}",
                  f"- eligible strict (both correct + agree): {s['n_eligible_strict']}",
                  f"- eligible relaxed (agree only): {s['n_eligible_relaxed']}",
                  f"- strict per class: {s['strict_per_answer_class']} "
                  f"(minimum {s['class_minimum']}/class)",
                  f"- classes meeting minimum: "
                  f"{sum(s['classes_meeting_minimum'].values())}/7", ""]
    lines += ["## Low-rank parameter counts", ""]
    for r in RANKS:
        p = report["rank_params"][str(r)]
        lines.append(f"- rank {r}: {p['low_rank_only']:,} (+LN: {p['with_layernorm']:,})")
    lines += ["", f"Class minima all met (strict): **{minima_ok}**",
              "", f"Frozen ID hashes: {report['frozen_ids']['hashes']}"]
    (ROOT / "results" / "gate_c_v2_pair_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
