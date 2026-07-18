"""Geometric re-analysis of Gate B v2 patching, no new model computation.

In the 5-digit logit space, with r = clean recipient logits, d = the
reference donor's clean logits, p = patched logits:

    alpha = (p - r) . (d - r) / ||d - r||^2      (projection onto donor direction)
    perp  = || (p - r) - alpha * (d - r) ||      (movement orthogonal to it)

alpha > 0 with small perp = movement toward the donor answer pattern;
large perp = generic disruption regardless of alpha. Also reported per
condition: change in distance to donor, distance moved from recipient, and
softmax-entropy change (destruction tends to raise entropy).

Reference donor d is the value donor for every condition except shuffled,
which uses the shuffled donor's own clean logits.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "results" / "gate_b_v2_patch_run"
CONDITIONS = ("self", "value", "irrelevant", "noise", "random_dir", "shuffled")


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
    per = {c: [] for c in CONDITIONS}
    for row in rows:
        if not row.get("ok"):
            continue
        p_load = row["payload"]
        r = p_load["clean_logits"]["recipient"]
        for cond in CONDITIONS:
            d = p_load["clean_logits"][
                "shuffled_donor" if cond == "shuffled" else "value_donor"
            ]
            p = p_load["patched_logits"][cond]
            dr = sub(d, r)
            pr = sub(p, r)
            dr2 = dot(dr, dr)
            alpha = dot(pr, dr) / dr2 if dr2 > 0 else float("nan")
            perp_vec = [a - alpha * b for a, b in zip(pr, dr)]
            per[cond].append({
                "alpha": alpha,
                "perp": norm(perp_vec),
                "moved_from_recipient": norm(pr),
                "dist_to_donor_change": norm(sub(p, d)) - norm(dr),
                "entropy_change": entropy(p) - entropy(r),
            })

    def agg(vals):
        return {
            "mean": statistics.mean(vals),
            "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "median": statistics.median(vals),
        }

    summary = {
        "n_trios": len(per["value"]),
        "conditions": {
            cond: {key: agg([t[key] for t in items]) for key in items[0]}
            for cond, items in per.items()
        },
    }
    (ROOT / "results" / "gate_b_v2_geometry_reanalysis.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Gate B v2 Geometric Re-analysis (same 29 trios, no new compute)", "",
        "alpha: projection of (patched - recipient) onto (donor - recipient), "
        "1.0 = arrived at donor logits. perp: orthogonal movement (disruption). ", "",
        "| Condition | alpha mean | alpha median | perp mean | moved-from-recipient | dist-to-donor change | entropy change |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in CONDITIONS:
        c = summary["conditions"][cond]
        lines.append(
            f"| {cond} | {c['alpha']['mean']:.3f} | {c['alpha']['median']:.3f} | "
            f"{c['perp']['mean']:.3f} | {c['moved_from_recipient']['mean']:.3f} | "
            f"{c['dist_to_donor_change']['mean']:.3f} | {c['entropy_change']['mean']:.3f} |")
    (ROOT / "results" / "gate_b_v2_geometry_reanalysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
