"""Static K=1 + K=2 pair audit (no model, activations, or training).

K=1 uses its pre-clean frozen structural split. K=2 uses the IDs already
frozen by audit_gate_c_v2_pairs.py; this script never resamples either split
and does not read, generate, or modify K=3 data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DIM = 1024
RANKS = (1, 2, 4, 8, 16)
MINIMUMS = {"train": 5, "val": 3}


def sha(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()[:16]


def load_clean(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                rows[str(row["id"])] = row["payload"]
    return rows


def main() -> int:
    k1_items = json.loads((RESULTS / "gate_c_v2_k1_items.json").read_text())
    k1_split = json.loads((RESULTS / "gate_c_v2_k1_split.json").read_text())
    k1_clean = load_clean(RESULTS / "gate_c_v2_k1_clean_run" / "results.jsonl")

    k2_items = json.loads((RESULTS / "gate_c_v1_items.json").read_text())
    k2_audit = json.loads((RESULTS / "gate_c_v2_pair_audit.json").read_text())
    k2_clean = load_clean(RESULTS / "gate_c_v1_clean_run" / "results.jsonl")

    by_k = {
        1: {"items": {x["id"]: x for x in k1_items}, "clean": k1_clean,
            "split": {p: k1_split[f"{p}_ids"] for p in ("train", "val")}},
        2: {"items": {x["id"]: x for x in k2_items}, "clean": k2_clean,
            "split": {p: k2_audit["frozen_ids"][f"{p}_ids"] for p in ("train", "val")}},
    }
    for k, data in by_k.items():
        expected = set(data["split"]["train"]) | set(data["split"]["val"])
        if expected - set(data["clean"]):
            raise RuntimeError(f"K={k} clean results incomplete: {len(expected - set(data['clean']))} missing")

    report = {
        "scope": "K=1 + K=2 static clean-pair audit only",
        "k1_population": {"all_valid_configurations": 72, "fewshot_exemplars": 6,
                          "evaluation_items": len(k1_items)},
        "split_policy": "frozen K=1 split plus unchanged frozen K=2 split",
        "splits": {},
    }
    all_met = True
    for part in ("train", "val"):
        strict_ids, relaxed_ids = [], []
        strict_by_k = {"1": 0, "2": 0}
        relaxed_by_k = {"1": 0, "2": 0}
        per_class = {str(i): 0 for i in range(7)}
        total_by_k = {}
        frozen = []
        for k, data in by_k.items():
            ids = data["split"][part]
            total_by_k[str(k)] = len(ids)
            for item_id in ids:
                tagged = f"k{k}:{item_id}"
                frozen.append(tagged)
                item, clean = data["items"][item_id], data["clean"][item_id]
                agree = (clean["decomposed_answer"] is not None and
                         clean["plain_answer"] == clean["decomposed_answer"])
                if agree:
                    relaxed_ids.append(tagged)
                    relaxed_by_k[str(k)] += 1
                    if clean["plain_correct"] and clean["decomposed_correct"]:
                        strict_ids.append(tagged)
                        strict_by_k[str(k)] += 1
                        per_class[str(item["truth"])] += 1
        minimum = MINIMUMS[part]
        classes_ok = {c: n >= minimum for c, n in per_class.items()}
        all_met &= all(classes_ok.values())
        report["splits"][part] = {
            "n_items_by_k": total_by_k,
            "n_eligible_strict": len(strict_ids),
            "n_eligible_strict_by_k": strict_by_k,
            "n_eligible_relaxed": len(relaxed_ids),
            "n_eligible_relaxed_by_k": relaxed_by_k,
            "strict_per_answer_class": per_class,
            "class_minimum": minimum,
            "classes_meeting_minimum": classes_ok,
            "strict_ids": strict_ids,
            "relaxed_ids": relaxed_ids,
            "frozen_item_ids": sorted(frozen),
            "frozen_item_ids_hash": sha(frozen),
            "strict_scalar_regression_targets": len(strict_ids) * DIM,
            "strict_independent_input_states": len(strict_ids),
        }
    report["rank_params"] = {
        str(r): {"low_rank_only": 2 * DIM * r,
                 "with_layernorm": 2 * DIM * r + 2 * DIM} for r in RANKS
    }
    report["capacity_interpretation"] = (
        "Each eligible pair supplies a 1024-dimensional regression target, so scalar-loss "
        "count is pairs x 1024. Independent input states still equal the pair count; the "
        "small number of independent states leaves substantial generalization and answer-code "
        "memorization risk. Parameter count must not be compared to pair count alone."
    )
    report["class_minima_all_met_strict"] = all_met
    report["decision"] = "PROCEED_ELIGIBLE" if all_met else "STOP_CLASS_MINIMA_NOT_MET"

    (RESULTS / "gate_c_v2_k1_k2_pair_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Gate C v2 K=1 + K=2 Static Pair Audit", "",
             "No activations, training, or K=3 evaluation were performed.", "",
             "K=1 population: 72 valid configurations, 6 few-shot exemplars mechanically excluded, 66 evaluation items.", ""]
    for part in ("train", "val"):
        s = report["splits"][part]
        lines += [f"## {part}", "",
                  f"- items by K: {s['n_items_by_k']}",
                  f"- strict eligible: {s['n_eligible_strict']} ({s['n_eligible_strict_by_k']})",
                  f"- relaxed eligible: {s['n_eligible_relaxed']} ({s['n_eligible_relaxed_by_k']})",
                  f"- strict class distribution: {s['strict_per_answer_class']}",
                  f"- classes meeting minimum {s['class_minimum']}: {sum(s['classes_meeting_minimum'].values())}/7",
                  f"- strict regression supervision: {s['strict_scalar_regression_targets']:,} scalar targets from {s['strict_independent_input_states']} independent input states",
                  ""]
    lines += ["## Capacity interpretation", "", report["capacity_interpretation"], "",
              f"Strict class minima all met: **{all_met}**", "",
              f"Decision: **{report['decision']}**"]
    (RESULTS / "gate_c_v2_k1_k2_pair_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_met else 2


if __name__ == "__main__":
    raise SystemExit(main())
