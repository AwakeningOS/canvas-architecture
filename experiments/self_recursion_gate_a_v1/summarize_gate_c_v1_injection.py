"""Summarize Gate C v1 injection runs (smoke or production).

C0 is the committed clean pass (carried inside each item payload); it is
never recomputed. Per condition and per item:
    fixed  = clean wrong  -> patched right
    broken = clean right  -> patched wrong
    net    = (fixed - broken) / n
plus donor-answer adoption for C3/C4, verification identities (alpha=0 and
self must equal the same-run clean logits bitwise), and a per-item norm
audit (random displacement must equal the C2 donor distance).

Pre-registered S1-S6 (v1.1) are evaluated only when the run covers >= 100
items; smaller runs are reported as smoke facts without judgment.
Bootstrap: paired, item-level, 10,000 resamples, 95% percentile CI.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("c2_a0.5", "c3_a0.5", "c4_a0.5", "random_a0.5",
              "c2_a0.25", "c2_a1.0", "text")
MIN_ITEMS_FOR_CRITERIA = 100
BOOTSTRAP_N = 10_000


def bootstrap_ci(deltas: list[int], seed: int = 20260720) -> list[float]:
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(BOOTSTRAP_N))
    return [means[int(0.025 * BOOTSTRAP_N)], means[int(0.975 * BOOTSTRAP_N)]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "results" / "gate_c_v1_injection_run")
    parser.add_argument("--tag", default="injection")
    args = parser.parse_args()

    rows = []
    for line in (args.run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                rows.append(row)
    n = len(rows)

    per_condition: dict[str, dict] = {}
    deltas_by_condition: dict[str, list[int]] = {c: [] for c in CONDITIONS}
    for cond in CONDITIONS:
        fixed = broken = adopted = 0
        for row in rows:
            p = row["payload"]
            clean_ok = p["clean_plain_answer"] == p["truth"]
            pred = (p["text_baseline_argmax"] if cond == "text"
                    else p["condition_argmax"][cond])
            patched_ok = pred == p["truth"]
            fixed += (not clean_ok) and patched_ok
            broken += clean_ok and (not patched_ok)
            deltas_by_condition[cond].append(int(patched_ok) - int(clean_ok))
            if cond == "c3_a0.5":
                adopted += pred == p["c3_donor_answer"]
            if cond == "c4_a0.5":
                adopted += pred == p["c4_donor_answer"]
        entry = {
            "fixed_wrong_to_right": fixed,
            "broken_right_to_wrong": broken,
            "net_improvement": (fixed - broken) / n if n else 0.0,
            "patched_accuracy": sum(
                1 for d, row in zip(deltas_by_condition[cond], rows)
                if d + (row["payload"]["clean_plain_answer"] == row["payload"]["truth"])) / n
            if n else 0.0,
        }
        if cond in ("c3_a0.5", "c4_a0.5"):
            entry["donor_answer_adoption_rate"] = adopted / n if n else 0.0
        per_condition[cond] = entry

    verification = {"n_checked": 0, "alpha0_exact_vs_now": 0, "self_exact_vs_now": 0,
                    "alpha0_exact_vs_stored_clean": 0}
    for row in rows:
        p = row["payload"]
        v = p.get("verification")
        if not v:
            continue
        verification["n_checked"] += 1
        verification["alpha0_exact_vs_now"] += v["alpha0_logits"] == p["clean_plain_logits_now"]
        verification["self_exact_vs_now"] += v["self_logits"] == p["clean_plain_logits_now"]
        verification["alpha0_exact_vs_stored_clean"] += (
            v["alpha0_logits"] == p["clean_plain_logits_stored"])

    norm_mismatch = max(
        (abs(row["payload"]["norms"]["random_donor_dist"]
             - row["payload"]["norms"]["c2_donor_dist"])
         for row in rows), default=0.0)

    clean_acc = sum(
        row["payload"]["clean_plain_answer"] == row["payload"]["truth"] for row in rows) / n
    summary = {
        "tag": args.tag,
        "n_items": n,
        "clean_accuracy_over_these_items": clean_acc,
        "conditions": per_condition,
        "verification": verification,
        "max_abs_random_vs_c2_dist_mismatch": norm_mismatch,
        "mean_item_s": statistics.mean(r["payload"]["total_item_s"] for r in rows) if rows else None,
    }

    if n >= MIN_ITEMS_FOR_CRITERIA:
        c2 = per_condition["c2_a0.5"]
        ci = bootstrap_ci(deltas_by_condition["c2_a0.5"])
        criteria = {
            "S1_fixed_gt_broken": c2["fixed_wrong_to_right"] > c2["broken_right_to_wrong"],
            "S2_net_ge_0.05": c2["net_improvement"] >= 0.05,
            "S3_above_random": c2["net_improvement"] > per_condition["random_a0.5"]["net_improvement"],
            "S4_distinct_from_wrong_donor": (
                per_condition["c4_a0.5"]["net_improvement"] <= 0
                or c2["net_improvement"] > per_condition["c4_a0.5"]["net_improvement"]),
            "S5_bootstrap_ci_lower_gt_0": ci[0] > 0,
            "S6_alpha0_and_self_exact": (
                verification["n_checked"] > 0
                and verification["alpha0_exact_vs_now"] == verification["n_checked"]
                and verification["self_exact_vs_now"] == verification["n_checked"]),
        }
        summary["c2_net_bootstrap_95ci"] = ci
        summary["pre_registered_criteria"] = criteria
        summary["gate_c_pass"] = all(criteria.values())
        if per_condition["text"]["net_improvement"] >= c2["net_improvement"]:
            summary["text_comparison_note"] = (
                "Latent injection did not beat the text baseline: it worked (if "
                "criteria met) but was not shown to be advantageous over text.")
    else:
        summary["note"] = (f"smoke mode ({n} items < {MIN_ITEMS_FOR_CRITERIA}): "
                           "facts only, pre-registered criteria not evaluated")

    out_json = ROOT / "results" / f"gate_c_v1_{args.tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [f"# Gate C v1 {args.tag} summary", "",
             f"Items {n}, clean accuracy {clean_acc:.3f}.", "",
             "| Condition | fixed | broken | net | adoption |", "|---|---:|---:|---:|---:|"]
    for cond, entry in per_condition.items():
        adoption = entry.get("donor_answer_adoption_rate")
        lines.append(
            f"| {cond} | {entry['fixed_wrong_to_right']} | {entry['broken_right_to_wrong']} | "
            f"{entry['net_improvement']:+.3f} | "
            f"{f'{adoption:.2f}' if adoption is not None else '-'} |")
    lines += ["", f"Verification: {verification}",
              f"Max |random-C2| distance mismatch: {norm_mismatch:.2e}"]
    if "pre_registered_criteria" in summary:
        lines += ["", f"C2 net 95% CI: {summary['c2_net_bootstrap_95ci']}", ""]
        for key, met in summary["pre_registered_criteria"].items():
            lines.append(f"- {key}: {'MET' if met else 'NOT MET'}")
        lines.append(f"\nGate C pass: **{summary['gate_c_pass']}**")
        if "text_comparison_note" in summary:
            lines.append(f"\n{summary['text_comparison_note']}")
    else:
        lines.append(f"\n{summary['note']}")
    (ROOT / "results" / f"gate_c_v1_{args.tag}_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
