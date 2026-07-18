"""Gate B data collection: shared-state activation for multi-object readout.

Gate A's design captured one activation per (episode, single question) pair,
which has no way to express "unrelated information preserved" -- there is
nothing else being asked in that forward pass to preserve. This script fixes
that by capturing ONE "neutral" activation per episode (right after the move
sequence, before any question is asked), and separately querying the model
about all three objects (A, B, C) from three question-specific forward
passes. Three linear read-heads (one per object) are trained on the SAME
neutral activation, mirroring mgs_train.py's read_all() pattern (one shared
state, multiple per-object reads) so the interchange test can check: does
patching the shared state move ALL three readouts toward the donor (expected
under a full raw swap), or only some?

No structural loss anywhere in this script -- this is data collection only.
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


def gen_scenario(rng: random.Random) -> dict:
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
    neutral_prompt = (
        "There are three objects, A, B, and C, on a line with positions 0 to 4. "
        "No two objects ever share a position. If a move would leave the line "
        "or land on another object, that move fails and the object stays put.\n"
        + " ".join(lines)
    )
    return {"neutral_prompt": neutral_prompt, "true_positions": dict(pos), "n_steps": n_steps}


def main() -> None:
    rng = random.Random(20260719)
    n_train, n_test = 250, 150
    scenarios = [gen_scenario(rng) for _ in range(n_train + n_test)]

    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}

    records = []
    with torch.no_grad():
        for i, sc in enumerate(scenarios):
            neutral_inputs = tok(sc["neutral_prompt"], return_tensors="pt")
            neutral_out = model(**neutral_inputs, output_hidden_states=True)
            neutral_activation = neutral_out.hidden_states[LAYER_IDX + 1][0, -1].clone()

            self_preds = {}
            for target in OBJECTS:
                q_prompt = sc["neutral_prompt"] + f"\nQuestion: what is the final position of {target}?\nFinal position of {target}:"
                q_inputs = tok(q_prompt, return_tensors="pt")
                q_out = model(**q_inputs)
                logits_over_digits = torch.tensor([q_out.logits[0, -1, digit_token_ids[d]].item() for d in DIGIT_TOKENS])
                self_preds[target] = int(DIGIT_TOKENS[int(logits_over_digits.argmax())])

            records.append({
                "split": "train" if i < n_train else "test",
                "scenario_id": i,
                "neutral_prompt": sc["neutral_prompt"],
                "true_positions": sc["true_positions"],
                "self_pred_positions": self_preds,
                "neutral_activation_layer11": neutral_activation.tolist(),
            })
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(scenarios)} done")

    out_path = ROOT / "results" / "gate_b_data.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} scenarios to {out_path}")


if __name__ == "__main__":
    main()
