"""Gate A data collection: natural-language version of the MiniGrid-State task.

Scoped-down for a first pass (matches the project's "increase one axis of
difficulty at a time" convention, e.g. POS-only before REL/VALID in Stage 1.5):
  - 1D line of 5 positions (0-4), not a 2D grid, to keep the answer space small.
  - 3 objects (A, B, C), 3-6 MOVE commands (LEFT/RIGHT), boundary moves fail
    silently (position unchanged), same semantics as mgs.py.
  - Prompt ends right before the answer digit, so a single forward pass gives
    both: the layer-11 last-token hidden state, and the model's own greedy
    next-token prediction (used as the Gate A self-supervision label; the
    ground-truth correct digit is recorded separately for context only, per
    the pre-registration's Gate A framing: predict the model's own output,
    not the ground truth).

No structural loss is used anywhere in this script -- there is no training
here at all, only data collection. Training the (unstructured) Gate A Reader
is a separate script.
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


def gen_episode(rng: random.Random) -> dict:
    pos = {}
    cells_taken = set()
    for o in OBJECTS:
        while True:
            p = rng.randint(0, N_POSITIONS - 1)
            if p not in cells_taken:
                cells_taken.add(p)
                pos[o] = p
                break
    lines = [f"{o} starts at position {pos[o]}." for o in OBJECTS]
    n_steps = rng.randint(3, 6)
    for _ in range(n_steps):
        o = rng.choice(OBJECTS)
        d = rng.choice(["LEFT", "RIGHT"])
        delta = -1 if d == "LEFT" else 1
        new_p = pos[o] + delta
        occupied = new_p in pos.values()
        if 0 <= new_p < N_POSITIONS and not occupied:
            pos[o] = new_p
            lines.append(f"{o} moves {d}.")
        else:
            lines.append(f"{o} moves {d}.")  # move fails silently, same text either way
    target = rng.choice(OBJECTS)
    prompt = (
        "There are three objects, A, B, and C, on a line with positions 0 to 4. "
        "No two objects ever share a position. If a move would leave the line "
        "or land on another object, that move fails and the object stays put.\n"
        + " ".join(lines)
        + f"\nQuestion: what is the final position of {target}?"
        + f"\nFinal position of {target}:"
    )
    return {"prompt": prompt, "target_object": target, "true_answer": pos[target], "n_steps": n_steps}


def main() -> None:
    rng = random.Random(20260719)
    # Sized so the rarest self_pred_answer class (~5.25% at n=400 in the pilot
    # run) reaches >=50 examples in the test split with margin, per the Gate A
    # confirmation requirement (>=50/class, 250+ total in eval).
    n_train, n_test = 2000, 1300
    episodes = [gen_episode(rng) for _ in range(n_train + n_test)]

    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}

    # Positive-control capture: hook lm_head's INPUT directly. This is, by
    # construction, the exact tensor linearly mapped to logits (self_pred_answer
    # = argmax over a linear function of this vector), so a linear reader on it
    # should recover self_pred_answer almost perfectly. If it does not, the bug
    # is in the reader/data pipeline, not in "layer 11 is too early."
    final_pre_lmhead = {}

    def capture_final(module, args, output):
        final_pre_lmhead["value"] = args[0][0, -1].clone()

    lm_head_handle = model.lm_head.register_forward_hook(capture_final)

    records = []
    with torch.no_grad():
        for i, ep in enumerate(episodes):
            inputs = tok(ep["prompt"], return_tensors="pt")
            out = model(**inputs, output_hidden_states=True)
            h_layer11 = out.hidden_states[LAYER_IDX + 1][0, -1].clone()
            h_final = final_pre_lmhead["value"].clone()
            logits_over_digits = torch.tensor([out.logits[0, -1, digit_token_ids[d]].item() for d in DIGIT_TOKENS])
            self_pred_idx = int(logits_over_digits.argmax())
            self_pred_answer = int(DIGIT_TOKENS[self_pred_idx])
            records.append({
                "split": "train" if i < n_train else "test",
                "prompt": ep["prompt"],
                "target_object": ep["target_object"],
                "true_answer": ep["true_answer"],
                "self_pred_answer": self_pred_answer,
                "hidden_state_layer11": h_layer11.tolist(),
                "hidden_state_final": h_final.tolist(),
            })
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(episodes)} done")
    lm_head_handle.remove()

    n_correct = sum(1 for r in records if r["self_pred_answer"] == r["true_answer"])
    print(f"Frozen-model baseline task accuracy (self_pred vs true answer): {n_correct}/{len(records)} = {n_correct/len(records):.3f}")

    out_path = ROOT / "results" / "gate_a_data.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
