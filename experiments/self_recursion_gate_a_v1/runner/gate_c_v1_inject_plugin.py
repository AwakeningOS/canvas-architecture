"""Gate C v1 injection plugin (smoke + reduced production).

Per item, at the config layer's last (answer-deciding) token position:
  captures: h_plain (recipient), h_c2 (own decomposed recheck state),
            h_c3 / h_c4 (assigned donors' plain states; worker-local cache).
  injections on the recipient plain prompt, interpolated
            h' = (1 - alpha) * h_plain + alpha * h_donor:
      alpha=0.5: C2, C3, C4, random  (random donor = h_plain + unit-random
                 * ||h_c2 - h_plain||, so its displacement matches C2's at
                 every alpha; per-item fixed seed)
      alpha=0.25, 1.0: C2 only
  verification subset only (run_verification_checks):
      alpha=0 with C2 donor  -> must equal the stored clean logits
      alpha=0.5 with self    -> must equal the stored clean logits
  C6 text baseline: recipient plain prompt with the model's own recheck
      trace inserted before the answer line; scored, no injection.

C0 is never recomputed here - the committed clean pass is C0.
All helpers are module-level for model-free unit testing.
"""
from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ALPHAS_C2 = (0.25, 0.5, 1.0)
ALPHA_MAIN = 0.5


def interpolate(h_plain: torch.Tensor, h_donor: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha == 0.0:
        return h_plain  # exact identity, bitwise
    return (1.0 - alpha) * h_plain + alpha * h_donor


def random_donor(h_plain: torch.Tensor, h_c2: torch.Tensor, seed: int) -> torch.Tensor:
    """A pseudo-donor at exactly the C2 donor distance in a random direction,
    so interpolation at any alpha displaces as much as C2 does."""
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(h_plain.shape[0], generator=generator)
    direction = direction / direction.norm()
    return h_plain + direction * (h_c2 - h_plain).norm()


def text_baseline_prompt(plain_prompt: str, recheck_text: str) -> str:
    marker = "\nA is now at:"
    if not plain_prompt.endswith(marker):
        raise ValueError("plain prompt does not end with the answer line")
    return plain_prompt[: -len(marker)] + "\n" + recheck_text + marker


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
        "layer_idx": int(config["layer_idx"]),
        "digits": list(config["digits"]),
        "token_ids": {d: int(i) for d, i in config["scoring_token_ids"].items()},
        "prefix_ids": [int(i) for i in config["answer_prefix_ids"]],
        "donor_cache": {},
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
    return [output.logits[0, -1, state["token_ids"][d]].item() for d in state["digits"]]


def _clean_capture(prompt: str, state) -> tuple[list[float], torch.Tensor]:
    model = state["model"]
    captured: dict[str, torch.Tensor] = {}

    def hook(_m, _a, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["h"] = hidden[:, -1, :].detach().clone()

    inputs = _tokenize(prompt, state)
    handle = model.model.layers[state["layer_idx"]].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model(**inputs)
    finally:
        handle.remove()
    return _digit_logits(out, state), captured["h"][0]


def _donor_activation(prompt: str, state) -> torch.Tensor:
    cache = state["donor_cache"]
    if prompt not in cache:
        _, h = _clean_capture(prompt, state)
        cache[prompt] = h
    return cache[prompt]


def _patched_logits(prompt: str, vec: torch.Tensor, state) -> list[float]:
    model = state["model"]

    def hook(_m, _a, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, -1, :] = vec
            return (hidden,) + output[1:]
        hidden = output.clone()
        hidden[:, -1, :] = vec
        return hidden

    inputs = _tokenize(prompt, state)
    handle = model.model.layers[state["layer_idx"]].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model(**inputs)
    finally:
        handle.remove()
    return _digit_logits(out, state)


def _plain_logits(prompt: str, state) -> list[float]:
    with torch.inference_mode():
        out = state["model"](**_tokenize(prompt, state))
    return _digit_logits(out, state)


def process_item(item: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    prompt = item["plain_prompt"]

    plain_logits_now, h_plain = _clean_capture(prompt, state)
    _, h_c2 = _clean_capture(item["c2_capture_stub"], state)
    h_c3 = _donor_activation(item["c3_donor_prompt"], state)
    h_c4 = _donor_activation(item["c4_donor_prompt"], state)
    h_rand = random_donor(h_plain, h_c2, seed=91000 + int(item["id"]))

    conditions: dict[str, list[float]] = {}
    for name, donor in (("c2", h_c2), ("c3", h_c3), ("c4", h_c4), ("random", h_rand)):
        conditions[f"{name}_a{ALPHA_MAIN}"] = _patched_logits(
            prompt, interpolate(h_plain, donor, ALPHA_MAIN), state)
    for alpha in ALPHAS_C2:
        if alpha != ALPHA_MAIN:
            conditions[f"c2_a{alpha}"] = _patched_logits(
                prompt, interpolate(h_plain, h_c2, alpha), state)

    verification = None
    if item.get("run_verification_checks"):
        verification = {
            "alpha0_logits": _patched_logits(
                prompt, interpolate(h_plain, h_c2, 0.0), state),
            "self_logits": _patched_logits(
                prompt, interpolate(h_plain, h_plain, ALPHA_MAIN), state),
        }

    text_logits = _plain_logits(
        text_baseline_prompt(prompt, item["recheck_text"]), state)

    def argmax(logits: list[float]) -> int:
        return int(state["digits"][max(range(len(logits)), key=logits.__getitem__)])

    norms = {
        "h_plain": h_plain.norm().item(),
        "c2_donor_dist": (h_c2 - h_plain).norm().item(),
        "c3_donor_dist": (h_c3 - h_plain).norm().item(),
        "c4_donor_dist": (h_c4 - h_plain).norm().item(),
        "random_donor_dist": (h_rand - h_plain).norm().item(),
    }
    return {
        "truth": item["truth"],
        "clean_plain_answer": item["clean_plain_answer"],
        "clean_plain_logits_stored": item["clean_plain_logits"],
        "clean_plain_logits_now": plain_logits_now,
        "c3_donor_answer": item["c3_donor_answer"],
        "c4_donor_answer": item["c4_donor_answer"],
        "condition_logits": conditions,
        "condition_argmax": {k: argmax(v) for k, v in conditions.items()},
        "text_baseline_logits": text_logits,
        "text_baseline_argmax": argmax(text_logits),
        "verification": verification,
        "norms": norms,
        "total_item_s": time.perf_counter() - started,
    }
