"""Gate B, easy-task minimal pairs + pre-conditions check.

Task deliberately made much easier so the frozen 0.8B model actually tracks
the input difference (a causal-plumbing test, not an intelligence test):
  - 2 objects (A, B), positions 0-3 (4 choices), exactly 1 move.
  - recipient vs value_donor differ ONLY in A's move (so only A's final
    position differs). B is byte-identical.
  - irrelevant_donor differs ONLY in B's move (A's final position identical).
  - all ask "Final position of A?".

Before any patching, this script reports the pre-registered pre-conditions:
  - recipient and value-donor accuracy on A >= 0.75-0.80 each
  - both-correct rate >= 0.75-0.80
  - recipient-vs-value_donor argmax disagreement rate >= 0.60
No trio is dropped based on model output; selection is by task construction
only (true A differs by design for value pairs).

Captures, per trio, layer-11 last-token activations AND the full 4-way logit
vector over answer digits for recipient and both donors, so the downstream
patching script can measure a continuous logit shift (delta), not just
argmax flips.
"""

from __future__ import annotations

import json
import random
import argparse
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


ROOT = Path(__file__).resolve().parent
DOWNLOAD_MANIFEST = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
LOCAL_DIR = DOWNLOAD_MANIFEST["local_dir"]
LAYER_IDX = 11
N_POSITIONS = 4
OBJECTS = ["A", "B"]
DIGIT_TOKENS = [str(i) for i in range(N_POSITIONS)]


def step_one(start_pos: dict, mover: str, direction: str) -> dict:
    pos = dict(start_pos)
    delta = -1 if direction == "LEFT" else 1
    new_p = pos[mover] + delta
    occupied = new_p in [pos[o] for o in OBJECTS if o != mover]
    if 0 <= new_p < N_POSITIONS and not occupied:
        pos[mover] = new_p
    return pos


def render(start_pos: dict, move_line: str, target: str) -> str:
    header = [f"{o} starts at position {start_pos[o]}." for o in OBJECTS]
    return (
        "There are two objects, A and B, on a line with positions 0 to 3. "
        "They never share a position. If a move would leave the line or land "
        "on the other object, it fails and the object stays put.\n"
        + " ".join(header) + " " + move_line
        + f"\nQuestion: what is the final position of {target}?"
        + f"\nFinal position of {target}:"
    )


def gen_trio(rng: random.Random) -> dict | None:
    start_pos = {}
    taken = set()
    for o in OBJECTS:
        while True:
            p = rng.randint(0, N_POSITIONS - 1)
            if p not in taken:
                taken.add(p)
                start_pos[o] = p
                break

    # recipient: A moves in some direction.
    for _ in range(10):
        dir_a_rec = rng.choice(["LEFT", "RIGHT"])
        pos_rec = step_one(start_pos, "A", dir_a_rec)
        dir_a_don = "RIGHT" if dir_a_rec == "LEFT" else "LEFT"
        pos_don = step_one(start_pos, "A", dir_a_don)
        # Both variants must execute a real move. Otherwise a model can answer
        # the recipient by copying its initial position and the pair becomes
        # asymmetrically easy, as the original v0 data did.
        if (pos_rec["A"] != start_pos["A"] and pos_don["A"] != start_pos["A"]
                and pos_rec["A"] != pos_don["A"]):
            break
    else:
        return None

    # irrelevant donor: B moves instead, A stays; require A identical, B differs.
    for _ in range(10):
        dir_b = rng.choice(["LEFT", "RIGHT"])
        pos_irr = step_one(start_pos, "B", dir_b)
        if pos_irr["A"] == pos_rec["A"] and pos_irr["B"] != pos_rec["B"]:
            break
    else:
        return None

    return {
        "recipient_prompt": render(start_pos, f"A moves {dir_a_rec}.", "A"),
        "recipient_true_A": pos_rec["A"],
        "value_donor_prompt": render(start_pos, f"A moves {dir_a_don}.", "A"),
        "value_donor_true_A": pos_don["A"],
        "irrelevant_donor_prompt": render(start_pos, f"B moves {dir_b}.", "A"),
        "irrelevant_donor_true_A": pos_irr["A"],
    }


def capture_batch(model, tok, digit_token_ids, prompts):
    """Batched capture; avoids 900 one-item CPU forwards for 300 trios."""
    inputs = tok(prompts, return_tensors="pt", padding=True)
    out = model(**inputs, output_hidden_states=True)
    last = inputs["attention_mask"].sum(1) - 1
    hidden = out.hidden_states[LAYER_IDX + 1][torch.arange(len(prompts)), last].clone()
    logits = out.logits[torch.arange(len(prompts)), last]
    answer_ids = torch.tensor([digit_token_ids[d] for d in DIGIT_TOKENS])
    selected = logits[:, answer_ids]
    return [(hidden[i], int(DIGIT_TOKENS[int(selected[i].argmax())]), selected[i].tolist()) for i in range(len(prompts))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--n-trios", type=int, default=300)
    parser.add_argument("--max-batches", type=int, default=0, help="Smoke/resume test limit; 0 means no limit.")
    parser.add_argument("--fresh", action="store_true", help="Discard only this tag's partial output before starting.")
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)
    rng = random.Random(20260719)
    n_trios = args.n_trios
    if n_trios < 1:
        raise ValueError("--n-trios must be positive")
    trios = []
    while len(trios) < n_trios:
        t = gen_trio(rng)
        if t is not None:
            trios.append(t)

    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}

    out_path = ROOT / "results" / f"gate_b_easy_{args.tag}_pairs.jsonl"
    progress_path = ROOT / "results" / f"gate_b_easy_{args.tag}_progress.json"
    if args.fresh:
        out_path.unlink(missing_ok=True)
        progress_path.unlink(missing_ok=True)
    records = [json.loads(line) for line in out_path.read_text().splitlines()] if out_path.exists() else []
    start = len(records)
    if any(record["trio_id"] != i for i, record in enumerate(records)):
        raise RuntimeError("Partial JSONL has non-sequential trio IDs; use a new tag rather than appending.")
    if start > n_trios:
        raise RuntimeError("Partial JSONL has more records than requested trios.")
    progress_path.write_text(json.dumps({"tag": args.tag, "target_trios": n_trios, "completed_trios": start, "status": "running"}, indent=2) + "\n")
    with torch.no_grad():
        for batch_number, offset in enumerate(range(start, len(trios), args.batch_size)):
            if args.max_batches and batch_number >= args.max_batches:
                break
            batch = trios[offset:offset + args.batch_size]
            captured = capture_batch(model, tok, digit_token_ids, [p for t in batch for p in (t["recipient_prompt"], t["value_donor_prompt"], t["irrelevant_donor_prompt"])])
            new_records = []
            for local_i, t in enumerate(batch):
                h_rec, sp_rec, lg_rec = captured[3 * local_i]
                h_val, sp_val, lg_val = captured[3 * local_i + 1]
                h_irr, sp_irr, lg_irr = captured[3 * local_i + 2]
                i = offset + local_i
                new_records.append({
                    "trio_id": i, **t,
                    "recipient_self_pred_A": sp_rec, "recipient_logits": lg_rec,
                    "value_donor_self_pred_A": sp_val, "value_donor_logits": lg_val,
                    "irrelevant_donor_self_pred_A": sp_irr, "irrelevant_donor_logits": lg_irr,
                    "h_recipient": h_rec.tolist(), "h_value_donor": h_val.tolist(), "h_irrelevant_donor": h_irr.tolist(),
                })
            with out_path.open("a", encoding="utf-8") as handle:
                for record in new_records:
                    handle.write(json.dumps(record) + "\n")
                handle.flush(); os.fsync(handle.fileno())
            records.extend(new_records)
            progress_path.write_text(json.dumps({"tag": args.tag, "target_trios": n_trios, "completed_trios": len(records), "status": "running"}, indent=2) + "\n")
            print(f"{min(offset + len(batch), n_trios)}/{n_trios} done", flush=True)

    # Pre-conditions (no trio dropped by output; report only).
    n = len(records)
    if n != n_trios:
        progress_path.write_text(json.dumps({"tag": args.tag, "target_trios": n_trios, "completed_trios": n, "status": "partial", "resume": True}, indent=2) + "\n")
        print(f"partial checkpoint: {n}/{n_trios}; rerun same tag to resume", flush=True)
        return
    recipient_acc_A = sum(r["recipient_self_pred_A"] == r["recipient_true_A"] for r in records) / n
    donor_acc_A = sum(r["value_donor_self_pred_A"] == r["value_donor_true_A"] for r in records) / n
    both_acc_A = sum(
        r["recipient_self_pred_A"] == r["recipient_true_A"]
        and r["value_donor_self_pred_A"] == r["value_donor_true_A"]
        for r in records
    ) / n
    argmax_disagree = sum(r["recipient_self_pred_A"] != r["value_donor_self_pred_A"] for r in records) / n
    pre = {
        "n_trios": n,
        "recipient_accuracy_on_A": recipient_acc_A,
        "value_donor_accuracy_on_A": donor_acc_A,
        "both_recipient_and_donor_accuracy_on_A": both_acc_A,
        "recipient_vs_value_donor_argmax_disagreement": argmax_disagree,
        "precondition_recipient_accuracy_met (>=0.75)": recipient_acc_A >= 0.75,
        "precondition_value_donor_accuracy_met (>=0.75)": donor_acc_A >= 0.75,
        "precondition_both_accuracy_met (>=0.75)": both_acc_A >= 0.75,
        "precondition_disagreement_met (>=0.60)": argmax_disagree >= 0.60,
    }
    print(json.dumps(pre, indent=2))

    (ROOT / "results" / f"gate_b_easy_{args.tag}_preconditions.json").write_text(json.dumps(pre, indent=2) + "\n", encoding="utf-8")
    progress_path.write_text(json.dumps({"tag": args.tag, "target_trios": n_trios, "completed_trios": n, "status": "complete"}, indent=2) + "\n")
    print(f"wrote {n} trios to {out_path}")


if __name__ == "__main__":
    main()
