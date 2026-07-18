"""Remove train/test prompt-overlap and backfill test with fresh, verified-disjoint episodes.

Cheaper than regenerating all 3300 examples: only regenerates the small number
of colliding episodes (8, from natural random collision in a moderate-size
discrete episode space -- not a generator bug).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from generate_gate_a_data import gen_episode, LAYER_IDX, DIGIT_TOKENS
import random


ROOT = Path(__file__).resolve().parent
DOWNLOAD_MANIFEST = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
LOCAL_DIR = DOWNLOAD_MANIFEST["local_dir"]


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_a_data.jsonl").read_text(encoding="utf-8").splitlines()]
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    train_prompts = {r["prompt"] for r in train}
    all_prompts = {r["prompt"] for r in records}

    kept_test = [r for r in test if r["prompt"] not in train_prompts]
    n_removed = len(test) - len(kept_test)
    print(f"removing {n_removed} duplicate test episodes")

    rng = random.Random(999999)
    new_episodes = []
    while len(new_episodes) < n_removed:
        ep = gen_episode(rng)
        if ep["prompt"] not in all_prompts:
            all_prompts.add(ep["prompt"])
            new_episodes.append(ep)

    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}
    final_pre_lmhead = {}

    def capture_final(module, args, output):
        final_pre_lmhead["value"] = args[0][0, -1].clone()

    handle = model.lm_head.register_forward_hook(capture_final)
    new_records = []
    with torch.no_grad():
        for ep in new_episodes:
            inputs = tok(ep["prompt"], return_tensors="pt")
            out = model(**inputs, output_hidden_states=True)
            h_layer11 = out.hidden_states[LAYER_IDX + 1][0, -1].clone()
            h_final = final_pre_lmhead["value"].clone()
            logits_over_digits = torch.tensor([out.logits[0, -1, digit_token_ids[d]].item() for d in DIGIT_TOKENS])
            self_pred_answer = int(DIGIT_TOKENS[int(logits_over_digits.argmax())])
            new_records.append({
                "split": "test",
                "prompt": ep["prompt"],
                "target_object": ep["target_object"],
                "true_answer": ep["true_answer"],
                "self_pred_answer": self_pred_answer,
                "hidden_state_layer11": h_layer11.tolist(),
                "hidden_state_final": h_final.tolist(),
            })
    handle.remove()

    final_records = train + kept_test + new_records
    final_train_prompts = {r["prompt"] for r in final_records if r["split"] == "train"}
    final_test_prompts = {r["prompt"] for r in final_records if r["split"] == "test"}
    assert not (final_train_prompts & final_test_prompts), "still overlapping after patch"

    out_path = ROOT / "results" / "gate_a_data.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(final_records)} records ({len(train)} train, {len(kept_test) + len(new_records)} test), disjoint confirmed")


if __name__ == "__main__":
    main()
