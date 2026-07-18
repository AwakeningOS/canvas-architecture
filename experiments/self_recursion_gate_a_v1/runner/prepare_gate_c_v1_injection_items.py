"""Build Gate C v1 injection items from the committed clean pass.

Merges gate_c_v1_items.json with the clean-run answers and attaches, per
recipient, deterministic donor assignments under the v1.1 amendment-2 rules:

  C3 (correct donor): a clean-CORRECT item whose clean answer differs from
      the recipient's clean answer AND from the recipient's truth.
  C4 (wrong donor):   a clean-WRONG item under the same two constraints.
  Never self; chosen by a fixed-seed RNG from the full eligible pool.
  No patched-output conditioning exists (only clean answers are used).

Reduced production plan (experimenter-approved):
  - C0 (no injection) is NOT recomputed: the committed clean results are it.
  - alpha=0 and self checks run only on the verification subset
    (deterministic: every 12th item, plus all smoke items).
  - alpha=0.5: C2 (recheck), C3, C4, random. alpha=0.25/1.0: C2 only.
  - text baseline (C6): one extra scored forward, tallied separately.

Also emits a 3-item smoke file: first clean-correct, first clean-wrong,
last item (deterministic; all marked for verification checks).
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DONOR_SEED = 20260720
VERIFY_EVERY = 12


def load_clean() -> dict[str, dict]:
    rows = {}
    for line in (ROOT / "results" / "gate_c_v1_clean_run" / "results.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                rows[row["id"]] = row["payload"]
    return rows


def recheck_trace_text(item: dict, clean: dict) -> str:
    """The model's own full trace line, e.g. 'Trace: start 2, after move 1: 3, ...'."""
    return f"Trace: start {item['a']}, after move 1:" + clean["decomposed_generated_first_line"]


def capture_stub(item: dict, clean: dict) -> str:
    """Decomposed sequence up to just before the final answer digit (the
    C2 capture position, mirroring the plain answer position)."""
    first_line = clean["decomposed_generated_first_line"]
    stripped = re.sub(r"\s*\d+\s*$", "", first_line)
    return item["decomposed_prompt"] + stripped


def main() -> None:
    items = json.loads((ROOT / "results" / "gate_c_v1_items.json").read_text(encoding="utf-8"))
    clean = load_clean()
    missing = [t["id"] for t in items if t["id"] not in clean]
    if missing:
        raise SystemExit(f"clean results missing for {len(missing)} items")

    answers = {t["id"]: clean[t["id"]]["plain_answer"] for t in items}
    correct_ids = [t["id"] for t in items if clean[t["id"]]["plain_correct"]]
    wrong_ids = [t["id"] for t in items if not clean[t["id"]]["plain_correct"]]

    rng = random.Random(DONOR_SEED)
    out = []
    for index, item in enumerate(items):
        rid = item["id"]
        r_ans, r_truth = answers[rid], item["truth"]

        def eligible(pool):
            return [i for i in pool
                    if i != rid and answers[i] != r_ans and answers[i] != r_truth]

        c3_pool = eligible(correct_ids)
        c4_pool = eligible(wrong_ids)
        if not c3_pool or not c4_pool:
            raise SystemExit(f"no eligible donor for {rid} (c3={len(c3_pool)}, c4={len(c4_pool)})")
        c3_id = rng.choice(c3_pool)
        c4_id = rng.choice(c4_pool)

        by_id = {t["id"]: t for t in items}
        c = clean[rid]
        out.append({
            "id": rid,
            "truth": r_truth,
            "clean_plain_answer": r_ans,
            "clean_plain_correct": c["plain_correct"],
            "clean_plain_logits": c["plain_logits"],
            "plain_prompt": item["plain_prompt"],
            "c2_capture_stub": capture_stub(item, c),
            "recheck_text": recheck_trace_text(item, c),
            "c3_donor_id": c3_id,
            "c3_donor_prompt": by_id[c3_id]["plain_prompt"],
            "c3_donor_answer": answers[c3_id],
            "c4_donor_id": c4_id,
            "c4_donor_prompt": by_id[c4_id]["plain_prompt"],
            "c4_donor_answer": answers[c4_id],
            "run_verification_checks": index % VERIFY_EVERY == 0,
        })

    (ROOT / "results" / "gate_c_v1_injection_items.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")

    smoke_ids = {correct_ids[0], wrong_ids[0], items[-1]["id"]}
    smoke = [dict(t, run_verification_checks=True) for t in out if t["id"] in smoke_ids]
    (ROOT / "results" / "gate_c_v1_smoke_items.json").write_text(
        json.dumps(smoke, indent=2) + "\n", encoding="utf-8")
    print(f"emitted {len(out)} injection items and {len(smoke)} smoke items "
          f"(smoke ids: {sorted(smoke_ids)})")


if __name__ == "__main__":
    main()
