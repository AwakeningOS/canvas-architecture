"""Qwen activation-capture plugin for the bounded resumable runner.

Workers load the frozen model once. Each item is one recipient/value-donor/
irrelevant-donor trio. No worker writes files and no activation patching occurs.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


def _timed(fn):
    started = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - started


def init_worker(config: dict[str, Any]) -> dict[str, Any]:
    local_dir = str(config["local_dir"])
    layer_idx = int(config.get("layer_idx", 11))
    answer_tokens = [str(value) for value in config.get("answer_tokens", ["0", "1", "2", "3"])]

    tokenizer, tokenizer_load_s = _timed(
        lambda: AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    )
    model, model_load_s = _timed(
        lambda: Qwen3_5ForCausalLM.from_pretrained(
            local_dir, trust_remote_code=False, dtype=torch.float32
        )
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    token_ids = {}
    for token in answer_tokens:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if not encoded:
            raise ValueError(f"Answer token has no token ID: {token!r}")
        token_ids[token] = encoded[-1]

    return {
        "tokenizer": tokenizer,
        "model": model,
        "layer_idx": layer_idx,
        "answer_tokens": answer_tokens,
        "token_ids": token_ids,
        "worker_init_timings_s": {
            "tokenizer_load": tokenizer_load_s,
            "model_load": model_load_s,
        },
    }


def _capture(name: str, prompt: str, state: dict[str, Any]) -> dict[str, Any]:
    tokenizer = state["tokenizer"]
    model = state["model"]
    captured: dict[str, torch.Tensor] = {}
    hook_elapsed_s = 0.0

    def hook(_module, _args, output):
        nonlocal hook_elapsed_s
        started = time.perf_counter()
        hidden = output[0] if isinstance(output, tuple) else output
        captured["hidden"] = hidden[:, -1, :].detach().clone()
        hook_elapsed_s += time.perf_counter() - started

    inputs, tokenize_s = _timed(lambda: tokenizer(prompt, return_tensors="pt"))
    handle = model.model.layers[state["layer_idx"]].register_forward_hook(hook)
    try:
        started = time.perf_counter()
        with torch.inference_mode():
            output = model(**inputs)
        forward_s = time.perf_counter() - started
    finally:
        handle.remove()

    if "hidden" not in captured:
        raise RuntimeError("Layer hook did not capture an activation")

    def extract_logits():
        return [
            output.logits[0, -1, state["token_ids"][token]].item()
            for token in state["answer_tokens"]
        ]

    logits, logit_extract_s = _timed(extract_logits)
    argmax_index = max(range(len(logits)), key=logits.__getitem__)
    activation, activation_cpu_serialize_s = _timed(
        lambda: captured["hidden"][0].cpu().tolist()
    )
    return {
        "prompt": prompt,
        "logits": logits,
        "argmax": int(state["answer_tokens"][argmax_index]),
        "activation": activation,
        "activation_dim": captured["hidden"].shape[-1],
        "timings_s": {
            "tokenize": tokenize_s,
            "forward": forward_s,
            "activation_capture_hook": hook_elapsed_s,
            "activation_cpu_serialize": activation_cpu_serialize_s,
            "logit_extract": logit_extract_s,
        },
    }


def process_item(item: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    recipient = _capture("recipient", item["recipient_prompt"], state)
    value_donor = _capture("value_donor", item["value_donor_prompt"], state)
    irrelevant_donor = _capture("irrelevant_donor", item["irrelevant_donor_prompt"], state)
    return {
        "truth": {
            "recipient": item["recipient_true_A"],
            "value_donor": item["value_donor_true_A"],
            "irrelevant_donor": item["irrelevant_donor_true_A"],
        },
        "recipient": recipient,
        "value_donor": value_donor,
        "irrelevant_donor": irrelevant_donor,
        "worker_init_timings_s": state["worker_init_timings_s"],
        "total_item_s": time.perf_counter() - started,
    }
