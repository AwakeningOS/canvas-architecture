"""Gate B, corrected: true model-internal activation patching on minimal pairs.

Unlike the previous attempt, this does NOT use a separately-trained external
reader (that introduced an extra, unvalidated component). Instead, it patches
layer 11's output during the RECIPIENT's own forward pass and lets the
model's own remaining layers (12-23 + norm + lm_head) do the decoding -- the
same mechanism verified in smoke_test.py (hook parity, no-op/zero-injection
identity all passed there).

For each minimal-pair trio, five conditions are run against the recipient's
own prompt, all patching layer 11's last-token output:
  1. self_patch: replace with the recipient's OWN activation (no-op sanity
     check -- must reproduce the unpatched answer exactly).
  2. value_patch: replace with the value_donor's activation (the causal
     claim under test: answer should move toward value_donor's answer/value).
  3. irrelevant_patch: replace with the irrelevant_donor's activation (B
     differs, A does not -- answer should NOT move, since the donor's A
     content is identical to the recipient's).
  4. noise_patch: replace with Gaussian noise matched to the recipient's own
     activation norm.
  5. random_direction_patch: recipient + a random vector matched to the norm
     of the actual (value_donor - recipient) difference vector (an additive
     analog of the real patch, isolating magnitude from direction).
  6. shuffled_donor_patch: replace with a DIFFERENT trio's value_donor
     activation (breaks true correspondence; tests whether patching moves
     toward *some* donor regardless of which one, versus the *intended* one).

No structural loss, no trained reader -- pure forward-pass intervention.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


ROOT = Path(__file__).resolve().parent
DOWNLOAD_MANIFEST = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
LOCAL_DIR = DOWNLOAD_MANIFEST["local_dir"]
LAYER_IDX = 11
N_POSITIONS = 5
DIGIT_TOKENS = [str(i) for i in range(N_POSITIONS)]


def make_patch_hook(vec):
    def hook(module, args, output):
        if isinstance(output, tuple):
            hs = output[0].clone()
            hs[:, -1, :] = vec
            return (hs,) + output[1:]
        hs = output.clone()
        hs[:, -1, :] = vec
        return hs
    return hook


def answer_with_patch(model, tok, digit_token_ids, prompt, patch_vec):
    inputs = tok(prompt, return_tensors="pt")
    handle = None
    if patch_vec is not None:
        handle = model.model.layers[LAYER_IDX].register_forward_hook(make_patch_hook(patch_vec))
    try:
        with torch.no_grad():
            out = model(**inputs)
        logits = torch.tensor([out.logits[0, -1, digit_token_ids[d]].item() for d in DIGIT_TOKENS])
        return int(DIGIT_TOKENS[int(logits.argmax())])
    finally:
        if handle is not None:
            handle.remove()


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_b_minimal_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    n = len(records)

    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}

    torch.manual_seed(0)
    shuffled_idx = torch.randperm(n).tolist()
    while any(shuffled_idx[i] == i for i in range(n)):
        shuffled_idx = torch.randperm(n).tolist()

    results = []
    for i, r in enumerate(records):
        h_recipient = torch.tensor(r["h_recipient"])
        h_value_donor = torch.tensor(r["h_value_donor"])
        h_irrelevant_donor = torch.tensor(r["h_irrelevant_donor"])
        h_shuffled_donor = torch.tensor(records[shuffled_idx[i]]["h_value_donor"])

        diff_norm = (h_value_donor - h_recipient).norm().item()
        recipient_norm = h_recipient.norm().item()

        g = torch.Generator().manual_seed(1000 + i)
        noise = torch.randn(h_recipient.shape[0], generator=g)
        noise = noise / noise.norm() * recipient_norm

        rand_dir = torch.randn(h_recipient.shape[0], generator=g)
        rand_dir = rand_dir / rand_dir.norm() * diff_norm

        no_patch_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], None)
        self_patch_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], h_recipient)
        value_patch_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], h_value_donor)
        irrelevant_patch_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], h_irrelevant_donor)
        noise_patch_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], h_recipient + noise)
        random_dir_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], h_recipient + rand_dir)
        shuffled_patch_answer = answer_with_patch(model, tok, digit_token_ids, r["recipient_prompt"], h_shuffled_donor)

        results.append({
            "trio_id": r["trio_id"],
            "recipient_true_A": r["recipient_true_A"],
            "value_donor_true_A": r["value_donor_true_A"],
            "recipient_self_pred_A": r["recipient_self_pred_A"],
            "value_donor_self_pred_A": r["value_donor_self_pred_A"],
            "no_patch_answer": no_patch_answer,
            "self_patch_answer": self_patch_answer,
            "value_patch_answer": value_patch_answer,
            "irrelevant_patch_answer": irrelevant_patch_answer,
            "noise_patch_answer": noise_patch_answer,
            "random_dir_answer": random_dir_answer,
            "shuffled_patch_answer": shuffled_patch_answer,
            "shuffled_donor_self_pred_A": records[shuffled_idx[i]]["value_donor_self_pred_A"],
        })
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{n} done")

    out_path = ROOT / "results" / "gate_b_minimal_pair_patching_raw.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(results)} results to {out_path}")


if __name__ == "__main__":
    main()
