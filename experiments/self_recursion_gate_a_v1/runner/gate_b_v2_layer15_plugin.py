"""Gate B v2 layer-15 confirmation plugin.

Identical to gate_b_v2_patch_plugin except:
  - patch layer comes from config (15 for the confirmation run), and
  - BOTH random controls are norm-matched to the value displacement:
      noise:      recipient + elementwise Gaussian scaled to ||h_val - h_rec||
      random_dir: recipient + normalized Gaussian direction * ||h_val - h_rec||
    (The main layer-11 run scaled noise to ||h_rec||, which made its
    perturbation ~5.7x larger than the value patch; fixed here.)
"""
from __future__ import annotations

import time
from typing import Any

import torch

from gate_b_v2_patch_plugin import (  # noqa: F401  (shared model loading)
    _clean_forward,
    _patched_forward,
    init_worker,
)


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
    displacement_norm = (h_val - h_rec).norm()
    generator = torch.Generator().manual_seed(47000 + int(item["id"]))
    noise = torch.randn(h_rec.shape[0], generator=generator)
    noise = noise / noise.norm() * displacement_norm
    random_dir = torch.randn(h_rec.shape[0], generator=generator)
    random_dir = random_dir / random_dir.norm() * displacement_norm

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
        "value_displacement_norm": displacement_norm.item(),
        "h_recipient_norm": h_rec.norm().item(),
        "clean_logits": clean,
        "clean_argmax": {role: argmax(l) for role, l in clean.items()},
        "patched_logits": patched,
        "patched_argmax": {cond: argmax(l) for cond, l in patched.items()},
        "total_item_s": time.perf_counter() - started,
    }
