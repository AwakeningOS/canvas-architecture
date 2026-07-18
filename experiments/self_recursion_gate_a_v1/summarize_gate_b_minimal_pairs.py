"""Aggregate gate_b_minimal_pair_patching_raw.jsonl into the pre-registered metrics.

Success criteria (user-specified):
  - value_patch moves the answer to the donor's value at a rate well above
    the coincidence baseline (recipient's own answer already matching
    the donor by chance).
  - noise_patch / random_dir_patch do NOT show this elevated match rate.
  - irrelevant_patch does NOT move the answer away from the recipient's
    original value (since the donor's A-content was identical).
  - self_patch is a pure no-op (must equal the unpatched answer, always).
  - shuffled_patch match rate to the *shuffled* donor should track the
    same causal mechanism as value_patch (if it moves toward whichever
    activation is patched in, regardless of identity, that's still real
    content transfer -- shuffled just tests a different, equally real,
    donor); if it instead resembles noise, that's evidence value_patch's
    apparent effect was specific to the true-pairing setup somehow.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def rate(records, cond_key, target_key):
    return sum(1 for r in records if r[cond_key] == r[target_key]) / len(records)


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_b_minimal_pair_patching_raw.jsonl").read_text(encoding="utf-8").splitlines()]
    n = len(records)

    self_patch_is_noop = sum(1 for r in records if r["self_patch_answer"] == r["no_patch_answer"]) / n

    coincidence_baseline = rate(records, "no_patch_answer", "value_donor_self_pred_A")
    value_patch_to_donor = rate(records, "value_patch_answer", "value_donor_self_pred_A")
    value_patch_to_recipient = rate(records, "value_patch_answer", "recipient_self_pred_A")

    irrelevant_patch_to_recipient = rate(records, "irrelevant_patch_answer", "recipient_self_pred_A")
    irrelevant_patch_changed_from_recipient = 1 - irrelevant_patch_to_recipient

    noise_patch_to_donor = rate(records, "noise_patch_answer", "value_donor_self_pred_A")
    noise_patch_to_recipient = rate(records, "noise_patch_answer", "recipient_self_pred_A")

    random_dir_to_donor = rate(records, "random_dir_answer", "value_donor_self_pred_A")
    random_dir_to_recipient = rate(records, "random_dir_answer", "recipient_self_pred_A")

    shuffled_patch_to_shuffled_donor = rate(records, "shuffled_patch_answer", "shuffled_donor_self_pred_A")
    shuffled_patch_to_own_recipient = rate(records, "shuffled_patch_answer", "recipient_self_pred_A")

    results = {
        "n_trios": n,
        "self_patch_is_noop_rate": self_patch_is_noop,
        "coincidence_baseline_rate": coincidence_baseline,
        "value_patch_to_donor_rate": value_patch_to_donor,
        "value_patch_to_recipient_rate": value_patch_to_recipient,
        "excess_over_coincidence": value_patch_to_donor - coincidence_baseline,
        "irrelevant_patch_to_recipient_rate": irrelevant_patch_to_recipient,
        "irrelevant_patch_changed_from_recipient_rate": irrelevant_patch_changed_from_recipient,
        "noise_patch_to_donor_rate": noise_patch_to_donor,
        "noise_patch_to_recipient_rate": noise_patch_to_recipient,
        "random_dir_to_donor_rate": random_dir_to_donor,
        "random_dir_to_recipient_rate": random_dir_to_recipient,
        "shuffled_patch_to_shuffled_donor_rate": shuffled_patch_to_shuffled_donor,
        "shuffled_patch_to_own_recipient_rate": shuffled_patch_to_own_recipient,
        "value_patch_beats_noise": value_patch_to_donor - noise_patch_to_donor,
        "value_patch_beats_random_dir": value_patch_to_donor - random_dir_to_donor,
    }
    out_path = ROOT / "results" / "gate_b_minimal_pair_summary.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
