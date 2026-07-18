"""Gate B easy-task patching: continuous logit-shift (delta), all pairs kept.

Runs model-internal activation patching at layer 11's last-token output during
the recipient's own forward pass, then measures a CONTINUOUS shift toward the
donor's answer -- so every trio contributes, regardless of whether the argmax
flips (no survivorship selection on model output).

Per trio, define over the answer-digit logits:
    d_before = logit(donor_answer) - logit(recipient_answer)   [recipient's clean logits]
    d_after  = logit(donor_answer) - logit(recipient_answer)   [after patching in donor activation]
    delta    = d_after - d_before
delta > 0 means patching moved probability mass toward the donor's answer.
"recipient_answer"/"donor_answer" here are the two models' own clean argmax
answers for that trio; trios where they coincide contribute delta≈0 by
construction and are kept (they just can't show movement), so the reported
mean delta is conservative.

Conditions (all patch layer 11 last token during recipient's forward pass):
  - self:        patch in recipient's own activation (no-op sanity).
  - value:       patch in value_donor activation (causal claim).
  - irrelevant:  patch in irrelevant_donor activation (A identical; expect ~0).
  - noise:       recipient + matched-norm Gaussian.
  - random_dir:  recipient + random vector of norm ||value_donor - recipient||.
  - shuffled:    a different trio's value_donor activation.

Success (pre-registered):
  - value delta > 0, clearly above noise/random_dir/irrelevant deltas.
  - self delta == 0 exactly (no-op).
  - reproducible across data splits (reported as split-half mean/stdev).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


ROOT = Path(__file__).resolve().parent
DOWNLOAD_MANIFEST = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
LOCAL_DIR = DOWNLOAD_MANIFEST["local_dir"]
LAYER_IDX = 11
N_POSITIONS = 4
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


def patched_digit_logits(model, tok, digit_token_ids, prompt, patch_vec):
    inputs = tok(prompt, return_tensors="pt")
    handle = model.model.layers[LAYER_IDX].register_forward_hook(make_patch_hook(patch_vec))
    try:
        with torch.no_grad():
            out = model(**inputs)
        return [out.logits[0, -1, digit_token_ids[d]].item() for d in DIGIT_TOKENS]
    finally:
        handle.remove()


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_b_easy_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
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

    def delta(before_logits, after_logits, donor_ans, recip_ans):
        d_before = before_logits[donor_ans] - before_logits[recip_ans]
        d_after = after_logits[donor_ans] - after_logits[recip_ans]
        return d_after - d_before

    per_trio = []
    for i, r in enumerate(records):
        h_rec = torch.tensor(r["h_recipient"])
        h_val = torch.tensor(r["h_value_donor"])
        h_irr = torch.tensor(r["h_irrelevant_donor"])
        h_shuf = torch.tensor(records[shuffled_idx[i]]["h_value_donor"])
        recip_ans = r["recipient_self_pred_A"]
        donor_ans = r["value_donor_self_pred_A"]
        before = r["recipient_logits"]

        g = torch.Generator().manual_seed(2000 + i)
        noise = torch.randn(h_rec.shape[0], generator=g); noise = noise / noise.norm() * h_rec.norm()
        diff_norm = (h_val - h_rec).norm()
        rdir = torch.randn(h_rec.shape[0], generator=g); rdir = rdir / rdir.norm() * diff_norm

        lg_self = patched_digit_logits(model, tok, digit_token_ids, r["recipient_prompt"], h_rec)
        lg_value = patched_digit_logits(model, tok, digit_token_ids, r["recipient_prompt"], h_val)
        lg_irr = patched_digit_logits(model, tok, digit_token_ids, r["recipient_prompt"], h_irr)
        lg_noise = patched_digit_logits(model, tok, digit_token_ids, r["recipient_prompt"], h_rec + noise)
        lg_rdir = patched_digit_logits(model, tok, digit_token_ids, r["recipient_prompt"], h_rec + rdir)
        lg_shuf = patched_digit_logits(model, tok, digit_token_ids, r["recipient_prompt"], h_shuf)
        shuf_donor_ans = records[shuffled_idx[i]]["value_donor_self_pred_A"]

        per_trio.append({
            "trio_id": r["trio_id"],
            "delta_self": delta(before, lg_self, donor_ans, recip_ans),
            "delta_value": delta(before, lg_value, donor_ans, recip_ans),
            "delta_irrelevant": delta(before, lg_irr, donor_ans, recip_ans),
            "delta_noise": delta(before, lg_noise, donor_ans, recip_ans),
            "delta_random_dir": delta(before, lg_rdir, donor_ans, recip_ans),
            "delta_shuffled": delta(before, lg_shuf, shuf_donor_ans, recip_ans),
            "value_argmax_flip_to_donor": int(int(torch.tensor(lg_value).argmax()) == donor_ans and recip_ans != donor_ans),
            "recip_donor_differ": int(recip_ans != donor_ans),
        })
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n} done")

    def summ(key):
        vals = [t[key] for t in per_trio]
        half = len(vals) // 2
        return {
            "mean": statistics.mean(vals),
            "stdev": statistics.stdev(vals),
            "split_half_means": [statistics.mean(vals[:half]), statistics.mean(vals[half:])],
        }

    n_differ = sum(t["recip_donor_differ"] for t in per_trio)
    summary = {
        "n_trios": n,
        "n_trios_where_clean_answers_differ": n_differ,
        "delta_self": summ("delta_self"),
        "delta_value": summ("delta_value"),
        "delta_irrelevant": summ("delta_irrelevant"),
        "delta_noise": summ("delta_noise"),
        "delta_random_dir": summ("delta_random_dir"),
        "delta_shuffled": summ("delta_shuffled"),
        "value_argmax_flip_to_donor_count": sum(t["value_argmax_flip_to_donor"] for t in per_trio),
    }
    (ROOT / "results" / "gate_b_easy_patching_raw.jsonl").write_text(
        "\n".join(json.dumps(t) for t in per_trio) + "\n", encoding="utf-8")
    (ROOT / "results" / "gate_b_easy_patching_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
