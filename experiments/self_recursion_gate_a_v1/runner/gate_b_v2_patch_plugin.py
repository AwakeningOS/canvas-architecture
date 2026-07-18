"""Gate B v2 patching plugin for the bounded resumable runner.

Each item is one preflight-approved trio (plus an explicit shuffled-donor
prompt). Per item this plugin runs, at the config layer's last token:
  clean forwards (with activation capture): recipient, value_donor,
      irrelevant_donor, shuffled_donor
  patched forwards on the recipient prompt: self, value, irrelevant,
      noise (norm-matched to recipient), random_dir (norm-matched to
      value-recipient difference), shuffled
Only logits and argmaxes are stored; activations stay in worker memory.

Must only be run on items emitted by preflight_gate_b_v2.py (which verifies
data diversity, scoring-token validity, and task preconditions first).
"""
from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


def init_worker(config: dict[str, Any]) -> dict[str, Any]:
    local_dir = str(config["local_dir"])
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        local_dir, trust_remote_code=False, dtype=torch.float32
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return {
        "tokenizer": tokenizer,
        "model": model,
        "layer_idx": int(config["layer_idx"]),
        "digits": list(config["digits"]),
        "token_ids": {d: int(i) for d, i in config["scoring_token_ids"].items()},
        # Audited by preflight: tokens the model emits before the answer digit
        # (e.g. a lone space). They are appended to every prompt so the last
        # position is the one that decides the digit; capture and patch both
        # act there, keeping donor/recipient positions comparable.
        "prefix_ids": [int(i) for i in config["answer_prefix_ids"]],
    }


def _tokenize(prompt: str, state) -> dict[str, torch.Tensor]:
    inputs = state["tokenizer"](prompt, return_tensors="pt")
    if state["prefix_ids"]:
        extra = torch.tensor([state["prefix_ids"]])
        inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(extra)], dim=1)
    return inputs


def _digit_logits(output, state) -> list[float]:
    return [
        output.logits[0, -1, state["token_ids"][d]].item() for d in state["digits"]
    ]


def _clean_forward(prompt: str, state) -> tuple[list[float], torch.Tensor]:
    model = state["model"]
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["hidden"] = hidden[:, -1, :].detach().clone()

    inputs = _tokenize(prompt, state)
    handle = model.model.layers[state["layer_idx"]].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            output = model(**inputs)
    finally:
        handle.remove()
    if "hidden" not in captured:
        raise RuntimeError("layer hook captured nothing")
    return _digit_logits(output, state), captured["hidden"][0]


def _patched_forward(prompt: str, patch_vec: torch.Tensor, state) -> list[float]:
    model = state["model"]

    def hook(_module, _args, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, -1, :] = patch_vec
            return (hidden,) + output[1:]
        hidden = output.clone()
        hidden[:, -1, :] = patch_vec
        return hidden

    inputs = _tokenize(prompt, state)
    handle = model.model.layers[state["layer_idx"]].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            output = model(**inputs)
    finally:
        handle.remove()
    return _digit_logits(output, state)


def process_item(item: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    clean: dict[str, list[float]] = {}
    acts: dict[str, torch.Tensor] = {}
    for role, key in (
        ("recipient", "recipient_prompt"),
        ("value_donor", "value_donor_prompt"),
        ("irrelevant_donor", "irrelevant_donor_prompt"),
        ("shuffled_donor", "shuffled_donor_prompt"),
    ):
        clean[role], acts[role] = _clean_forward(item[key], state)

    h_rec = acts["recipient"]
    h_val = acts["value_donor"]
    generator = torch.Generator().manual_seed(31000 + int(item["id"]))
    noise = torch.randn(h_rec.shape[0], generator=generator)
    noise = noise / noise.norm() * h_rec.norm()
    random_dir = torch.randn(h_rec.shape[0], generator=generator)
    random_dir = random_dir / random_dir.norm() * (h_val - h_rec).norm()

    recipient_prompt = item["recipient_prompt"]
    patched = {
        "self": _patched_forward(recipient_prompt, h_rec, state),
        "value": _patched_forward(recipient_prompt, h_val, state),
        "irrelevant": _patched_forward(recipient_prompt, acts["irrelevant_donor"], state),
        "noise": _patched_forward(recipient_prompt, h_rec + noise, state),
        "random_dir": _patched_forward(recipient_prompt, h_rec + random_dir, state),
        "shuffled": _patched_forward(recipient_prompt, acts["shuffled_donor"], state),
    }

    def argmax(logits: list[float]) -> int:
        return max(range(len(logits)), key=logits.__getitem__)

    return {
        "truth": {
            "recipient": item["recipient_true_A"],
            "value_donor": item["value_donor_true_A"],
            "irrelevant_donor": item["irrelevant_donor_true_A"],
            "shuffled_donor": item["shuffled_donor_true_A"],
        },
        "clean_logits": clean,
        "clean_argmax": {role: argmax(l) for role, l in clean.items()},
        "patched_logits": patched,
        "patched_argmax": {cond: argmax(l) for cond, l in patched.items()},
        "total_item_s": time.perf_counter() - started,
    }
