"""Summarize the layer-15 confirmation run against pre-registered criteria.

Criteria fixed BEFORE the run (2026-07-19, after the 5-trio layer descent):
  1. self alpha == 0 exactly (no-op sanity)
  2. value alpha mean >= 0.3
  3. value alpha mean > alpha mean of irrelevant, noise, random_dir
  4. |alpha mean| < 0.15 for irrelevant, noise, random_dir
  5. value argmax flips to donor in >= 50% of trios whose clean argmaxes
     differ; irrelevant/noise/random_dir flip in <= 10%
  6. split-half (even/odd item index) value alpha means both > 0
shuffled is REPORTED ONLY, not a pass/fail gate: a different problem's real
activation moving output toward its own answer would itself be evidence of a
portable decision state, so it cannot serve as a negative control.

alpha/perp/entropy definitions match reanalyze_gate_b_v2_geometry.py.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "results" / "gate_b_v2_layer15_run"
CONDITIONS = ("self", "value", "irrelevant", "noise", "random_dir", "shuffled")
CONTROLS = ("irrelevant", "noise", "random_dir")


def sub(x, y):
    return [a - b for a, b in zip(x, y)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(dot(x, x))


def entropy(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    z = sum(exps)
    return -sum((e / z) * math.log(e / z) for e in exps)


def main() -> None:
    rows = [
        json.loads(line)
        for line in (RUN_DIR / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ok = [r for r in rows if r.get("ok")]
    per = {c: [] for c in CONDITIONS}
    for row in ok:
        payload = row["payload"]
        r = payload["clean_logits"]["recipient"]
        r_arg = payload["clean_argmax"]["recipient"]
        for cond in CONDITIONS:
            donor_role = "shuffled_donor" if cond == "shuffled" else "value_donor"
            d = payload["clean_logits"][donor_role]
            d_arg = payload["clean_argmax"][donor_role]
            p = payload["patched_logits"][cond]
            p_arg = payload["patched_argmax"][cond]
            dr = sub(d, r)
            pr = sub(p, r)
            dr2 = dot(dr, dr)
            alpha = dot(pr, dr) / dr2 if dr2 > 0 else float("nan")
            per[cond].append({
                "alpha": alpha,
                "perp": norm([a - alpha * b for a, b in zip(pr, dr)]),
                "entropy_change": entropy(p) - entropy(r),
                "eligible": int(r_arg != d_arg),
                "flip_to_donor": int(r_arg != d_arg and p_arg == d_arg),
            })

    def stats_of(cond):
        items = per[cond]
        alphas = [t["alpha"] for t in items]
        eligible = sum(t["eligible"] for t in items)
        return {
            "alpha_mean": statistics.mean(alphas),
            "alpha_stdev": statistics.stdev(alphas) if len(alphas) > 1 else 0.0,
            "alpha_median": statistics.median(alphas),
            "alpha_split_half_means": [
                statistics.mean(a for i, a in enumerate(alphas) if i % 2 == 0),
                statistics.mean(a for i, a in enumerate(alphas) if i % 2 == 1),
            ],
            "perp_mean": statistics.mean(t["perp"] for t in items),
            "entropy_change_mean": statistics.mean(t["entropy_change"] for t in items),
            "eligible_trios": eligible,
            "flips_to_donor": sum(t["flip_to_donor"] for t in items),
            "flip_rate_among_eligible": (
                sum(t["flip_to_donor"] for t in items) / eligible if eligible else None),
        }

    cond_stats = {c: stats_of(c) for c in CONDITIONS}
    v = cond_stats["value"]
    criteria = {
        "1_self_alpha_zero": cond_stats["self"]["alpha_mean"] == 0.0
        and cond_stats["self"]["alpha_stdev"] == 0.0,
        "2_value_alpha_mean_ge_0.3": v["alpha_mean"] >= 0.3,
        "3_value_above_each_control": all(
            v["alpha_mean"] > cond_stats[c]["alpha_mean"] for c in CONTROLS),
        "4_controls_alpha_below_0.15": all(
            abs(cond_stats[c]["alpha_mean"]) < 0.15 for c in CONTROLS),
        "5_flips": (
            v["flip_rate_among_eligible"] is not None
            and v["flip_rate_among_eligible"] >= 0.5
            and all((cond_stats[c]["flip_rate_among_eligible"] or 0.0) <= 0.10
                    for c in CONTROLS)),
        "6_value_split_halves_positive": all(
            m > 0 for m in v["alpha_split_half_means"]),
    }
    summary = {
        "layer": 15,
        "n_trios": len(ok),
        "n_failed_items": len(rows) - len(ok),
        "mean_value_displacement_norm": statistics.mean(
            r["payload"]["value_displacement_norm"] for r in ok),
        "mean_h_recipient_norm": statistics.mean(
            r["payload"]["h_recipient_norm"] for r in ok),
        "conditions": cond_stats,
        "pre_registered_criteria": criteria,
        "gate_b_formal_pass": all(criteria.values()),
        "shuffled_note": "reported only, not a pass/fail gate (see docstring)",
    }
    (ROOT / "results" / "gate_b_v2_layer15_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Gate B v2 Layer-15 Confirmation (29 trios, norm-matched controls)", "",
        f"Trios: {len(ok)} (failures {summary['n_failed_items']}). Mean value "
        f"displacement norm {summary['mean_value_displacement_norm']:.2f} vs "
        f"||h_rec|| {summary['mean_h_recipient_norm']:.2f}; noise/random_dir "
        "displacements are matched to the value displacement per trio.", "",
        "| Condition | alpha mean | alpha median | split-half | perp | entropy ch. | flips (eligible) |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for cond in CONDITIONS:
        s = cond_stats[cond]
        halves = "/".join(f"{m:.2f}" for m in s["alpha_split_half_means"])
        lines.append(
            f"| {cond} | {s['alpha_mean']:.3f} | {s['alpha_median']:.3f} | {halves} | "
            f"{s['perp_mean']:.3f} | {s['entropy_change_mean']:.3f} | "
            f"{s['flips_to_donor']}/{s['eligible_trios']} |")
    lines += ["", "## Pre-registered criteria", ""]
    for key, met in criteria.items():
        lines.append(f"- {key}: {'MET' if met else 'NOT MET'}")
    lines += ["", f"Gate B formal pass: **{summary['gate_b_formal_pass']}**", "",
              "shuffled is reported only (portable-state evidence, not a negative control)."]
    (ROOT / "results" / "gate_b_v2_layer15_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
