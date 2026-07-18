"""Gate C v1 CLEAN PASS plugin - approved scope only.

Per item: one plain forward (candidate-token answer) and one decomposed
greedy generation (the model writes its own trace; final trace number is
its answer). NO injection, NO patching, NO activation storage. Used to
definitively settle P3-P6 before any injection compute is approved.
"""
from __future__ import annotations

import re
import time
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


def init_worker(config: dict[str, Any]) -> dict[str, Any]:
    local_dir = str(config["local_dir"])
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        local_dir, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return {
        "tokenizer": tokenizer,
        "model": model,
        "digits": list(config["digits"]),
        "token_ids": {d: int(i) for d, i in config["scoring_token_ids"].items()},
        "prefix_ids": [int(i) for i in config["answer_prefix_ids"]],
        "k": int(config["k"]),
    }


def _parse_trace(k: int, generated_text: str) -> tuple[int | None, bool]:
    first_line = generated_text.split("\n")[0]
    values = re.findall(r"(\d+)\s*(?:,\s*after move \d+:|$)", first_line.strip())
    compliant = len(values) == k and all(v.isdigit() for v in values)
    final = int(values[-1]) if values else None
    return final, compliant


def process_item(item: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    tok, model = state["tokenizer"], state["model"]
    digits, token_ids = state["digits"], state["token_ids"]

    inputs = tok(item["plain_prompt"], return_tensors="pt")
    extra = torch.tensor([state["prefix_ids"]])
    inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
    inputs["attention_mask"] = torch.cat(
        [inputs["attention_mask"], torch.ones_like(extra)], dim=1)
    with torch.inference_mode():
        out = model(**inputs)
    plain_logits = [out.logits[0, -1, token_ids[d]].item() for d in digits]
    plain_answer = int(digits[max(range(len(plain_logits)), key=plain_logits.__getitem__)])

    dec_inputs = tok(item["decomposed_prompt"], return_tensors="pt")
    with torch.inference_mode():
        gen = model.generate(
            **dec_inputs, max_new_tokens=8 * state["k"] + 10, do_sample=False,
            pad_token_id=tok.eos_token_id)
    gen_ids = gen[0, dec_inputs["input_ids"].shape[1]:].tolist()
    gen_text = tok.decode(gen_ids)
    dec_answer, compliant = _parse_trace(state["k"], gen_text)

    return {
        "truth": item["truth"],
        "plain_logits": plain_logits,
        "plain_answer": plain_answer,
        "plain_correct": int(plain_answer == item["truth"]),
        "decomposed_generated_first_line": gen_text.split("\n")[0],
        "decomposed_answer": dec_answer,
        "decomposed_compliant": int(compliant),
        "decomposed_correct": int(dec_answer == item["truth"]),
        "total_item_s": time.perf_counter() - started,
    }
