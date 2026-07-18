"""Audit the logical preconditions of Gate B easy pairs without rerunning model inference."""
from __future__ import annotations

import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def pred(logits: list[float]) -> int:
    return max(range(len(logits)), key=lambda index: logits[index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    records = [json.loads(line) for line in (RESULTS / f"gate_b_easy_{args.tag}_pairs.jsonl").read_text().splitlines()]
    rows = []
    for r in records:
        rp, dp = pred(r["recipient_logits"]), pred(r["value_donor_logits"])
        rows.append({
            "trio_id": r["trio_id"],
            "truth_differs": r["recipient_true_A"] != r["value_donor_true_A"],
            "recipient_correct": rp == r["recipient_true_A"],
            "donor_correct": dp == r["value_donor_true_A"],
            "both_correct": rp == r["recipient_true_A"] and dp == r["value_donor_true_A"],
            "argmax_differs": rp != dp,
        })
    n = len(rows)
    aggregate = {key: sum(row[key] for row in rows) / n for key in ("truth_differs", "recipient_correct", "donor_correct", "both_correct", "argmax_differs")}
    invariant_violations = [r for r in rows if r["truth_differs"] and r["both_correct"] and not r["argmax_differs"]]
    assert not invariant_violations, "If both outputs are correct and truths differ, argmaxes must differ."
    examples = []
    for r in records[:10]:
        examples.append({
            "trio_id": r["trio_id"],
            "recipient": {"prompt": r["recipient_prompt"], "truth": r["recipient_true_A"], "logits": r["recipient_logits"], "argmax": pred(r["recipient_logits"])},
            "value_donor": {"prompt": r["value_donor_prompt"], "truth": r["value_donor_true_A"], "logits": r["value_donor_logits"], "argmax": pred(r["value_donor_logits"])},
        })
    report = {
        "status": "precondition_audit",
        "n_trios": n,
        "rates": aggregate,
        "logical_invariant_violations": len(invariant_violations),
        "tag": args.tag,
        "required_before_patching": ["recipient and donor accuracies", "both-correct rate", "truth-different rate", "argmax-disagreement rate", "all-generated-pair eligibility rate"],
        "examples": examples,
    }
    (RESULTS / f"gate_b_easy_{args.tag}_precondition_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"# Gate B Easy {args.tag} Precondition Audit", "", "| Metric | Rate |", "|---|---:|"]
    lines += [f"| {key} | {value:.3f} |" for key, value in aggregate.items()]
    lines += ["", f"Logical invariant violations: {len(invariant_violations)}.", "", "The first ten prompt/truth/logit/argmax records are in the companion JSON audit."]
    (RESULTS / f"gate_b_easy_{args.tag}_precondition_audit.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"rates": aggregate, "invariant_violations": len(invariant_violations)}, indent=2))


if __name__ == "__main__":
    main()
