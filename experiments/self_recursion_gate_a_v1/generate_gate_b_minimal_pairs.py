"""Gate B, corrected: minimal-pair activation patching on Gate A's exact format.

Root-cause fix from the previous attempt: Gate A validated "post-question,
target-focused" activation (captured right before answering a specific
question). The previous Gate B pass silently switched to "pre-question,
all-objects-held" neutral activation -- a different, harder, unvalidated
capability. This script reverts to Gate A's exact capture point (same layer
11, same last-token-of-prompt position, same "Final position of X:" format)
and instead controls the *pairing* of scenarios to isolate one causal
variable at a time.

For each trio, everything is held fixed except which object's moves differ:
  - recipient: own directions for A, B, C.
  - value_donor: SAME "who moves when" schedule, SAME B and C directions,
    DIFFERENT A directions (so only A's final position differs -- the
    "A=2 vs A=5, B=4 unchanged" example).
  - irrelevant_donor: SAME schedule, SAME A and C directions, DIFFERENT B
    directions (so A's final position is IDENTICAL to recipient's; only the
    irrelevant object B differs). This is the "swap in a donor that changed
    only B, not A" control.

All three are asked the SAME question ("Final position of A?"), so the
prompt differs from the recipient's only in the tokens describing the
differing object's moves -- a genuine minimal pair.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


ROOT = Path(__file__).resolve().parent
DOWNLOAD_MANIFEST = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
LOCAL_DIR = DOWNLOAD_MANIFEST["local_dir"]
LAYER_IDX = 11
N_POSITIONS = 5
OBJECTS = ["A", "B", "C"]
DIGIT_TOKENS = [str(i) for i in range(N_POSITIONS)]


def apply_moves(start_pos: dict, schedule: list[str], directions: dict) -> tuple[dict, list[str]]:
    """schedule: list of which object moves at each step. directions: per-object list of LEFT/RIGHT.
    Returns final positions and the rendered move-line list (in schedule order)."""
    pos = dict(start_pos)
    cursor = {o: 0 for o in OBJECTS}
    lines = []
    for o in schedule:
        d = directions[o][cursor[o]]
        cursor[o] += 1
        delta = -1 if d == "LEFT" else 1
        new_p = pos[o] + delta
        occupied = new_p in pos.values()
        if 0 <= new_p < N_POSITIONS and not occupied:
            pos[o] = new_p
        lines.append(f"{o} moves {d}.")
    return pos, lines


def render_prompt(start_pos: dict, lines: list[str], target: str) -> str:
    header = [f"{o} starts at position {start_pos[o]}." for o in OBJECTS]
    return (
        "There are three objects, A, B, and C, on a line with positions 0 to 4. "
        "No two objects ever share a position. If a move would leave the line "
        "or land on another object, that move fails and the object stays put.\n"
        + " ".join(header) + " " + " ".join(lines)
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
    n_steps = rng.randint(4, 6)
    schedule = [rng.choice(OBJECTS) for _ in range(n_steps)]
    counts = {o: schedule.count(o) for o in OBJECTS}

    def rand_dirs(o):
        return [rng.choice(["LEFT", "RIGHT"]) for _ in range(counts[o])]

    dirs_recipient = {o: rand_dirs(o) for o in OBJECTS}
    pos_recipient, lines_recipient = apply_moves(start_pos, schedule, dirs_recipient)

    # value_donor: same schedule, same B & C directions, different A directions,
    # such that final A position actually differs from recipient's.
    for _ in range(20):
        dirs_a_alt = rand_dirs("A")
        dirs_value_donor = {"A": dirs_a_alt, "B": dirs_recipient["B"], "C": dirs_recipient["C"]}
        pos_value_donor, lines_value_donor = apply_moves(start_pos, schedule, dirs_value_donor)
        if pos_value_donor["A"] != pos_recipient["A"]:
            break
    else:
        return None

    # irrelevant_donor: same schedule, same A & C directions, different B
    # directions, such that A's final position is IDENTICAL, only B differs.
    for _ in range(20):
        dirs_b_alt = rand_dirs("B")
        dirs_irrelevant_donor = {"A": dirs_recipient["A"], "B": dirs_b_alt, "C": dirs_recipient["C"]}
        pos_irrelevant_donor, lines_irrelevant_donor = apply_moves(start_pos, schedule, dirs_irrelevant_donor)
        if pos_irrelevant_donor["A"] == pos_recipient["A"] and pos_irrelevant_donor["B"] != pos_recipient["B"]:
            break
    else:
        return None

    return {
        "recipient_prompt": render_prompt(start_pos, lines_recipient, "A"),
        "recipient_true_A": pos_recipient["A"],
        "value_donor_prompt": render_prompt(start_pos, lines_value_donor, "A"),
        "value_donor_true_A": pos_value_donor["A"],
        "irrelevant_donor_prompt": render_prompt(start_pos, lines_irrelevant_donor, "A"),
        "irrelevant_donor_true_A": pos_irrelevant_donor["A"],
        "irrelevant_donor_true_B": pos_irrelevant_donor["B"],
        "recipient_true_B": pos_recipient["B"],
    }


def capture(model, tok, digit_token_ids, prompt):
    inputs = tok(prompt, return_tensors="pt")
    out = model(**inputs, output_hidden_states=True)
    h = out.hidden_states[LAYER_IDX + 1][0, -1].clone()
    logits = torch.tensor([out.logits[0, -1, digit_token_ids[d]].item() for d in DIGIT_TOKENS])
    self_pred = int(DIGIT_TOKENS[int(logits.argmax())])
    return h, self_pred


def main() -> None:
    rng = random.Random(20260719)
    n_trios = 200
    trios = []
    while len(trios) < n_trios:
        t = gen_trio(rng)
        if t is not None:
            trios.append(t)

    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}

    records = []
    with torch.no_grad():
        for i, t in enumerate(trios):
            h_recipient, self_recipient = capture(model, tok, digit_token_ids, t["recipient_prompt"])
            h_value_donor, self_value_donor = capture(model, tok, digit_token_ids, t["value_donor_prompt"])
            h_irrelevant_donor, self_irrelevant_donor = capture(model, tok, digit_token_ids, t["irrelevant_donor_prompt"])
            records.append({
                "trio_id": i,
                **t,
                "recipient_self_pred_A": self_recipient,
                "value_donor_self_pred_A": self_value_donor,
                "irrelevant_donor_self_pred_A": self_irrelevant_donor,
                "h_recipient": h_recipient.tolist(),
                "h_value_donor": h_value_donor.tolist(),
                "h_irrelevant_donor": h_irrelevant_donor.tolist(),
            })
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{n_trios} done")

    out_path = ROOT / "results" / "gate_b_minimal_pairs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} trios to {out_path}")


if __name__ == "__main__":
    main()
