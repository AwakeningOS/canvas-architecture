"""Profile exactly one Gate B trio; no batch generation and no patching."""
from __future__ import annotations

import argparse
import json
import time
import signal
from pathlib import Path
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from generate_gate_b_easy_pairs import DOWNLOAD_MANIFEST, LOCAL_DIR, LAYER_IDX, DIGIT_TOKENS, gen_trio


ROOT = Path(__file__).resolve().parent


def timed(label, fn, timings):
    start = time.perf_counter(); value = fn(); timings[label] = time.perf_counter() - start; return value


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--threads", type=int, default=1); parser.add_argument("--timeout", type=float, default=600); parser.add_argument("--out", type=Path, default=ROOT / "results/gate_b_one_profile.json"); args = parser.parse_args()
    torch.set_num_threads(args.threads); started = time.perf_counter(); timings = {}
    def timeout_handler(signum, frame): raise TimeoutError(f"hard timeout after {args.timeout}s")
    signal.signal(signal.SIGALRM, timeout_handler); signal.alarm(int(args.timeout))
    tok = timed("tokenizer_load", lambda: AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False), timings)
    model = timed("model_load", lambda: Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32), timings)
    model.eval();
    for parameter in model.parameters(): parameter.requires_grad_(False)
    rng = __import__("random").Random(20260719)
    trio = None
    while trio is None:
        trio = gen_trio(rng)
    digit_token_ids = {d: tok.encode(d, add_special_tokens=False)[-1] for d in DIGIT_TOKENS}
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token

    def one(name, prompt):
        inputs = timed(f"{name}.tokenize", lambda: tok(prompt, return_tensors="pt"), timings)
        with torch.inference_mode():
            out = timed(f"{name}.forward", lambda: model(**inputs, output_hidden_states=True), timings)
        last = int(inputs["attention_mask"].sum(1).item() - 1)
        hidden = out.hidden_states[LAYER_IDX + 1][0, last].clone()
        logits = timed(f"{name}.answer_logit_extract", lambda: [out.logits[0, last, digit_token_ids[d]].item() for d in DIGIT_TOKENS], timings)
        return {"argmax": int(torch.tensor(logits).argmax()), "logits": logits, "hidden_dim": hidden.numel()}

    results = {"recipient": one("recipient", trio["recipient_prompt"]), "value_donor": one("value_donor", trio["value_donor_prompt"]), "irrelevant_donor": one("irrelevant_donor", trio["irrelevant_donor_prompt"])}
    total = time.perf_counter() - started
    payload = {"status": "complete", "total_seconds": total, "timeout_seconds": args.timeout, "threads_requested": args.threads, "model_load_included": True, "timings_last_call_only": timings, "trio_truth": {"recipient": trio["recipient_true_A"], "value_donor": trio["value_donor_true_A"], "irrelevant_donor": trio["irrelevant_donor_true_A"]}, "results": results}
    if total > args.timeout: payload["status"] = "hard_timeout_exceeded"
    signal.alarm(0)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__": main()
