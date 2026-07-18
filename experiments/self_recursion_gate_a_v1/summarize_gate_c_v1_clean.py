"""Definitive P3-P6 judgment from the Gate C v1 clean pass (126 items).

No injection has run. This settles, with measured values over ALL items:
  P3: plain accuracy in [0.50, 0.80]
  P4: decomposed accuracy - plain accuracy >= +0.10
  P5: clean-wrong >= 50 AND clean-correct >= 50 (the v1.1 hard requirement)
  P6: C3/C4 eligible-donor coverage >= 0.90 (v1.1 amendment-2 rules)
Plus: zero duplicate items, decomposed format compliance, and per-item
timing to plan the reduced injection run.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_c_v1_data import audit_donor_eligibility  # noqa: E402

RUN_DIR = ROOT / "results" / "gate_c_v1_clean_run"
BAND = (0.50, 0.80)


def main() -> None:
    items = json.loads((ROOT / "results" / "gate_c_v1_items.json").read_text(encoding="utf-8"))
    rows = {}
    for line in (RUN_DIR / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                rows[row["id"]] = row["payload"]

    missing = [t["id"] for t in items if t["id"] not in rows]
    keys = [(t["a"], t["b"], tuple(t["moves"])) for t in items]
    n_duplicates = len(keys) - len(set(keys))

    ordered = [rows[t["id"]] for t in items if t["id"] in rows]
    n = len(ordered)
    plain_correct = sum(p["plain_correct"] for p in ordered)
    plain_wrong = n - plain_correct
    plain_acc = plain_correct / n
    dec_acc = sum(p["decomposed_correct"] for p in ordered) / n
    compliance = sum(p["decomposed_compliant"] for p in ordered) / n

    clean_answers = [p["plain_answer"] for p in ordered]
    donor_audit = audit_donor_eligibility(
        [t for t in items if t["id"] in rows], clean_answers)

    per_item_s = [p["total_item_s"] for p in ordered]
    verdicts = {
        "p3_plain_accuracy_in_band": BAND[0] <= plain_acc <= BAND[1],
        "p4_decomposed_advantage_ge_0.10": dec_acc - plain_acc >= 0.10,
        "p5_wrong_ge_50_and_correct_ge_50": plain_wrong >= 50 and plain_correct >= 50,
        "p6_donor_coverage_ge_0.90": (donor_audit["c3_coverage"] >= 0.90
                                      and donor_audit["c4_coverage"] >= 0.90),
        "zero_duplicates": n_duplicates == 0,
        "all_items_completed": not missing,
    }
    summary = {
        "n_items_expected": len(items),
        "n_items_completed": n,
        "missing_ids": missing,
        "n_duplicates": n_duplicates,
        "plain_correct": plain_correct,
        "plain_wrong": plain_wrong,
        "plain_accuracy": plain_acc,
        "decomposed_accuracy": dec_acc,
        "decomposed_advantage": dec_acc - plain_acc,
        "decomposed_compliance": compliance,
        "donor_audit": donor_audit,
        "timing": {
            "mean_item_s": statistics.mean(per_item_s),
            "max_item_s": max(per_item_s),
        },
        "verdicts": verdicts,
        "definitive_p3_to_p6_pass": all(verdicts.values()),
        "injection_status": "NOT RUN - prohibited pending explicit approval",
    }
    (ROOT / "results" / "gate_c_v1_clean_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Gate C v1 Clean Pass - Definitive P3-P6 (no injection run)", "",
        f"Items: {n}/{len(items)} completed, duplicates {n_duplicates}.", "",
        f"- plain: {plain_correct} correct / {plain_wrong} wrong "
        f"(accuracy {plain_acc:.3f}; band {BAND[0]}-{BAND[1]})",
        f"- decomposed: accuracy {dec_acc:.3f} (advantage {dec_acc - plain_acc:+.3f}; "
        f"format compliance {compliance:.3f})",
        f"- donor pools: C3 coverage {donor_audit['c3_coverage']:.3f} "
        f"(min pool {donor_audit['c3_min_pool']}), C4 coverage "
        f"{donor_audit['c4_coverage']:.3f} (min pool {donor_audit['c4_min_pool']})",
        f"- timing: mean {summary['timing']['mean_item_s']:.1f}s/item, "
        f"max {summary['timing']['max_item_s']:.1f}s", "",
        "| Verdict | Result |", "|---|---|",
    ]
    for key, value in verdicts.items():
        lines.append(f"| {key} | {'PASS' if value else 'FAIL'} |")
    lines += ["", f"Definitive P3-P6: **{'PASS' if summary['definitive_p3_to_p6_pass'] else 'FAIL'}**",
              "", "Injection: NOT RUN (prohibited pending explicit approval)."]
    (ROOT / "results" / "gate_c_v1_clean_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
