"""Summarize Gate B v2 patching results from the resumable runner output.

Per trio, over the answer-digit logits on the recipient prompt:
    d_before = logit(donor_ans) - logit(recip_ans)   [clean recipient]
    d_after  = same difference after patching
    delta    = d_after - d_before
where recip_ans / donor_ans are the model's own clean argmax answers for the
recipient and the relevant donor. delta > 0 means the patch moved logit mass
toward the donor's answer. For self/noise/random_dir/irrelevant conditions
the reference donor answer is the value donor's (expected delta ~ 0); for
shuffled it is the shuffled donor's own answer.

Facts are reported against the pre-registered criteria; no interpretation
beyond the criteria is added here.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "results" / "gate_b_v2_patch_run"


def main() -> None:
    rows = [
        json.loads(line)
        for line in (RUN_DIR / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ok_rows = [r for r in rows if r.get("ok")]
    per_trio = []
    for r in ok_rows:
        p = r["payload"]
        recip_ans = p["clean_argmax"]["recipient"]
        donor_ans = p["clean_argmax"]["value_donor"]
        shuf_ans = p["clean_argmax"]["shuffled_donor"]
        before = p["clean_logits"]["recipient"]

        def delta(cond: str, ref_ans: int) -> float:
            after = p["patched_logits"][cond]
            return (after[ref_ans] - after[recip_ans]) - (before[ref_ans] - before[recip_ans])

        per_trio.append({
            "id": r["id"],
            "recip_donor_differ": int(recip_ans != donor_ans),
            "delta_self": delta("self", donor_ans),
            "delta_value": delta("value", donor_ans),
            "delta_irrelevant": delta("irrelevant", donor_ans),
            "delta_noise": delta("noise", donor_ans),
            "delta_random_dir": delta("random_dir", donor_ans),
            "delta_shuffled": delta("shuffled", shuf_ans),
            "value_argmax_flip_to_donor": int(
                p["patched_argmax"]["value"] == donor_ans and recip_ans != donor_ans
            ),
            "recipient_clean_correct": int(recip_ans == p["truth"]["recipient"]),
            "donor_clean_correct": int(donor_ans == p["truth"]["value_donor"]),
        })

    def summ(key: str) -> dict:
        vals = sorted((t[key] for t in per_trio))
        # split-half by alternating ids to avoid ordering artifacts
        even = [t[key] for i, t in enumerate(per_trio) if i % 2 == 0]
        odd = [t[key] for i, t in enumerate(per_trio) if i % 2 == 1]
        return {
            "mean": statistics.mean(vals),
            "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "median": statistics.median(vals),
            "split_half_means": [statistics.mean(even), statistics.mean(odd)],
        }

    n = len(per_trio)
    summary = {
        "n_trios": n,
        "n_failed_items": len(rows) - len(ok_rows),
        "n_clean_answers_differ": sum(t["recip_donor_differ"] for t in per_trio),
        "clean_recipient_accuracy": sum(t["recipient_clean_correct"] for t in per_trio) / n,
        "clean_donor_accuracy": sum(t["donor_clean_correct"] for t in per_trio) / n,
        "value_argmax_flip_to_donor_count": sum(t["value_argmax_flip_to_donor"] for t in per_trio),
        "deltas": {
            key: summ(f"delta_{key}")
            for key in ("self", "value", "irrelevant", "noise", "random_dir", "shuffled")
        },
    }

    criteria = {
        "self_delta_is_zero": abs(summary["deltas"]["self"]["mean"]) < 1e-6,
        "value_delta_positive": summary["deltas"]["value"]["mean"] > 0,
        "value_above_noise": summary["deltas"]["value"]["mean"] > summary["deltas"]["noise"]["mean"],
        "value_above_random_dir": summary["deltas"]["value"]["mean"] > summary["deltas"]["random_dir"]["mean"],
        "value_above_irrelevant": summary["deltas"]["value"]["mean"] > summary["deltas"]["irrelevant"]["mean"],
        "value_split_halves_both_positive": all(
            m > 0 for m in summary["deltas"]["value"]["split_half_means"]
        ),
    }
    summary["pre_registered_criteria"] = criteria
    summary["all_criteria_met"] = all(criteria.values())

    (ROOT / "results" / "gate_b_v2_patching_raw.jsonl").write_text(
        "\n".join(json.dumps(t) for t in per_trio) + "\n", encoding="utf-8")
    (ROOT / "results" / "gate_b_v2_patching_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Gate B v2 Patching Summary", "",
        f"Trios: {n} (failures: {summary['n_failed_items']}); clean answers differ in "
        f"{summary['n_clean_answers_differ']}/{n}; value-patch argmax flips to donor: "
        f"{summary['value_argmax_flip_to_donor_count']}.", "",
        "| Condition | mean delta | stdev | split-half means |",
        "|---|---:|---:|---|",
    ]
    for key, s in summary["deltas"].items():
        halves = ", ".join(f"{m:.3f}" for m in s["split_half_means"])
        lines.append(f"| {key} | {s['mean']:.3f} | {s['stdev']:.3f} | {halves} |")
    lines += ["", "## Pre-registered criteria", ""]
    for key, value in criteria.items():
        lines.append(f"- {key}: {'MET' if value else 'NOT MET'}")
    lines.append("")
    lines.append(f"All criteria met: **{summary['all_criteria_met']}**")
    (ROOT / "results" / "gate_b_v2_patching_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
