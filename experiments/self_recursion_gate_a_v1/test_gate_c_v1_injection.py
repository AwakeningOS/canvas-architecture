"""Model-free unit tests for Gate C v1 injection machinery.

Covers (approved scope item 3):
  - alpha=0 interpolation returns h_plain bitwise
  - self interpolation at alpha=0.5 is exact identity
  - random pseudo-donor displacement norm matches the C2 donor distance
  - C3/C4 donor assignment rules (correct/wrong pools, answer constraints,
    no self-assignment, determinism)
  - all 126 items emitted (no post-selection), zero duplicates
  - text-baseline prompt construction and C2 capture-stub stripping

Runs without loading any model. Exits non-zero on first failure.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_c_v1_inject_plugin import interpolate, random_donor, text_baseline_prompt  # noqa: E402

failures = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" - {detail}" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def main() -> int:
    generator = torch.Generator().manual_seed(7)
    h_plain = torch.randn(1024, generator=generator)
    h_c2 = torch.randn(1024, generator=generator)

    out0 = interpolate(h_plain, h_c2, 0.0)
    check("alpha0_bitwise_identity", torch.equal(out0, h_plain) and out0 is h_plain)

    out_self = interpolate(h_plain, h_plain, 0.5)
    check("self_alpha0.5_exact_identity", torch.equal(out_self, h_plain))

    h_rand = random_donor(h_plain, h_c2, seed=123)
    dist_rand = (h_rand - h_plain).norm().item()
    dist_c2 = (h_c2 - h_plain).norm().item()
    check("random_donor_norm_matched", abs(dist_rand - dist_c2) < 1e-4,
          f"{dist_rand} vs {dist_c2}")
    check("random_donor_deterministic",
          torch.equal(h_rand, random_donor(h_plain, h_c2, seed=123)))
    check("random_donor_seed_sensitive",
          not torch.equal(h_rand, random_donor(h_plain, h_c2, seed=124)))

    check("interpolation_midpoint",
          torch.allclose(interpolate(h_plain, h_c2, 0.5), (h_plain + h_c2) / 2))

    # --- donor assignment rules on the real clean data (still model-free) ---
    prep = ROOT / "runner" / "prepare_gate_c_v1_injection_items.py"
    subprocess.run([sys.executable, str(prep)], check=True, capture_output=True)
    first = (ROOT / "results" / "gate_c_v1_injection_items.json").read_text(encoding="utf-8")
    subprocess.run([sys.executable, str(prep)], check=True, capture_output=True)
    second = (ROOT / "results" / "gate_c_v1_injection_items.json").read_text(encoding="utf-8")
    check("donor_assignment_deterministic", first == second)

    inj = json.loads(first)
    items = json.loads((ROOT / "results" / "gate_c_v1_items.json").read_text(encoding="utf-8"))
    clean_rows = {}
    for line in (ROOT / "results" / "gate_c_v1_clean_run" / "results.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                clean_rows[row["id"]] = row["payload"]
    answers = {i: p["plain_answer"] for i, p in clean_rows.items()}
    correct = {i for i, p in clean_rows.items() if p["plain_correct"]}

    check("all_items_emitted_no_post_selection", len(inj) == len(items) == 126)
    check("zero_duplicate_ids", len({t["id"] for t in inj}) == len(inj))

    rule_ok = True
    for t in inj:
        rid, r_ans, r_truth = t["id"], t["clean_plain_answer"], t["truth"]
        c3, c4 = t["c3_donor_id"], t["c4_donor_id"]
        if c3 == rid or c4 == rid:
            rule_ok = False
        if c3 not in correct or c4 in correct:
            rule_ok = False
        for donor_ans in (answers[c3], answers[c4]):
            if donor_ans == r_ans or donor_ans == r_truth:
                rule_ok = False
        if t["c3_donor_answer"] != answers[c3] or t["c4_donor_answer"] != answers[c4]:
            rule_ok = False
    check("donor_rules_c3_correct_c4_wrong_answer_constraints", rule_ok)

    n_verify = sum(t["run_verification_checks"] for t in inj)
    check("verification_subset_every_12th", n_verify == len(range(0, 126, 12)))

    smoke = json.loads((ROOT / "results" / "gate_c_v1_smoke_items.json").read_text(encoding="utf-8"))
    check("smoke_has_3_items_with_verification",
          len(smoke) == 3 and all(t["run_verification_checks"] for t in smoke))
    check("smoke_has_correct_and_wrong_recipient",
          any(t["clean_plain_correct"] for t in smoke)
          and any(not t["clean_plain_correct"] for t in smoke))

    sample = inj[0]
    tb = text_baseline_prompt(sample["plain_prompt"], sample["recheck_text"])
    check("text_baseline_ends_with_answer_line", tb.endswith("\nA is now at:"))
    check("text_baseline_contains_trace", "Trace: start" in tb.split("\n")[-2])

    # The stub must end at a ':' (the final-answer slot) and reconstructing
    # 'stub + " <final answer>"' must reproduce prompt + generated line.
    by_id = {t["id"]: t for t in items}
    stub_ok = True
    for t in inj:
        if not t["c2_capture_stub"].endswith(":"):
            stub_ok = False
            break
        full = by_id[t["id"]]["decomposed_prompt"] + clean_rows[t["id"]]["decomposed_generated_first_line"]
        answer = clean_rows[t["id"]]["decomposed_answer"]
        if answer is not None and t["c2_capture_stub"] + f" {answer}" != full.rstrip():
            stub_ok = False
            break
    check("c2_capture_stub_strips_final_answer", stub_ok)

    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
