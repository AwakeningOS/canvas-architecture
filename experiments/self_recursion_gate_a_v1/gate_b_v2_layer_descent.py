"""Gate B v2: patch-norm audit + final-layer positive control + layer descent.

One model load, three questions:

  1. NORM AUDIT - at each probed layer, measure ||h_recipient||,
     ||h_donor - h_recipient|| and the implied displacement norms of the main
     run's controls (noise displaces by ||h_recipient||, random_dir by
     ||h_donor - h_recipient||). Quantifies how much larger the noise
     perturbation was than the value perturbation.
  2. POSITIVE CONTROL (layer 23, the final block) - patching the donor's
     last-token activation into the recipient must reproduce the donor's
     digit logits almost exactly, because only the final RMSNorm and lm_head
     follow. If not, the hook implementation is wrong.
  3. LAYER DESCENT (23 -> 19 -> 15 -> 11) - same value-patch at each layer;
     report alpha (projection toward donor logits) and argmax flips, to see
     where the causal effect disappears.

Uses the first N_TRIOS preflight-approved trios whose clean argmax answers
differ (eligibility conditioning on clean behavior only, stated openly; no
conditioning on patched outcomes).
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
LAYERS = [23, 19, 15, 11]
N_TRIOS = 5


def load():
    config = json.loads((ROOT / "runner" / "gate_b_v2_config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(config["local_dir"], trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        config["local_dir"], trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return config, tok, model


def tokenize(tok, prefix_ids, prompt):
    inputs = tok(prompt, return_tensors="pt")
    if prefix_ids:
        extra = torch.tensor([prefix_ids])
        inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(extra)], dim=1)
    return inputs


def clean_forward_all_layers(model, inputs, token_ids, digits):
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer):
        def hook(_m, _a, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = hidden[:, -1, :].detach().clone()
        return hook

    for layer in LAYERS:
        handles.append(model.model.layers[layer].register_forward_hook(make_hook(layer)))
    try:
        with torch.inference_mode():
            out = model(**inputs)
    finally:
        for h in handles:
            h.remove()
    logits = [out.logits[0, -1, token_ids[d]].item() for d in digits]
    return logits, {layer: captured[layer][0] for layer in LAYERS}


def patched_forward(model, inputs, layer, vec, token_ids, digits):
    def hook(_m, _a, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, -1, :] = vec
            return (hidden,) + output[1:]
        hidden = output.clone()
        hidden[:, -1, :] = vec
        return hidden

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model(**inputs)
    finally:
        handle.remove()
    return [out.logits[0, -1, token_ids[d]].item() for d in digits]


def alpha_of(p, r, d):
    dr = [x - y for x, y in zip(d, r)]
    pr = [x - y for x, y in zip(p, r)]
    dr2 = sum(x * x for x in dr)
    return sum(x * y for x, y in zip(pr, dr)) / dr2 if dr2 > 0 else float("nan")


def main() -> None:
    config, tok, model = load()
    digits = config["digits"]
    token_ids = {d: int(i) for d, i in config["scoring_token_ids"].items()}
    prefix_ids = [int(i) for i in config["answer_prefix_ids"]]
    items = json.loads((ROOT / "results" / "gate_b_v2_items.json").read_text(encoding="utf-8"))

    chosen = []
    for item in items:
        r_in = tokenize(tok, prefix_ids, item["recipient_prompt"])
        d_in = tokenize(tok, prefix_ids, item["value_donor_prompt"])
        r_logits, r_acts = clean_forward_all_layers(model, r_in, token_ids, digits)
        d_logits, d_acts = clean_forward_all_layers(model, d_in, token_ids, digits)
        if max(range(len(r_logits)), key=r_logits.__getitem__) != max(
                range(len(d_logits)), key=d_logits.__getitem__):
            chosen.append((item, r_in, r_logits, r_acts, d_logits, d_acts))
        if len(chosen) == N_TRIOS:
            break
    print(f"selected {len(chosen)} trios with differing clean argmaxes", flush=True)

    norm_audit = {layer: {"h_recipient_norm": [], "value_displacement_norm": []} for layer in LAYERS}
    per_layer = {layer: [] for layer in LAYERS}
    positive_control = []

    for item, r_in, r_logits, r_acts, d_logits, d_acts in chosen:
        r_arg = max(range(len(r_logits)), key=r_logits.__getitem__)
        d_arg = max(range(len(d_logits)), key=d_logits.__getitem__)
        for layer in LAYERS:
            norm_audit[layer]["h_recipient_norm"].append(r_acts[layer].norm().item())
            norm_audit[layer]["value_displacement_norm"].append(
                (d_acts[layer] - r_acts[layer]).norm().item())
            p_logits = patched_forward(model, r_in, layer, d_acts[layer], token_ids, digits)
            p_arg = max(range(len(p_logits)), key=p_logits.__getitem__)
            per_layer[layer].append({
                "id": item["id"],
                "alpha": alpha_of(p_logits, r_logits, d_logits),
                "flip_to_donor": int(p_arg == d_arg),
                "patched_argmax": p_arg,
                "recipient_argmax": r_arg,
                "donor_argmax": d_arg,
            })
            if layer == 23:
                positive_control.append({
                    "id": item["id"],
                    "max_abs_diff_vs_donor_logits": max(
                        abs(a - b) for a, b in zip(p_logits, d_logits)),
                    "argmax_matches_donor": int(p_arg == d_arg),
                })
        print(f"trio {item['id']} done", flush=True)

    summary = {
        "n_trios": len(chosen),
        "selection": "first trios with differing clean argmaxes (clean-behavior eligibility only)",
        "norm_audit": {
            str(layer): {
                "mean_h_recipient_norm": statistics.mean(v["h_recipient_norm"]),
                "mean_value_displacement_norm": statistics.mean(v["value_displacement_norm"]),
                "noise_vs_value_displacement_ratio": (
                    statistics.mean(v["h_recipient_norm"])
                    / statistics.mean(v["value_displacement_norm"])),
            }
            for layer, v in norm_audit.items()
        },
        "positive_control_layer23": {
            "max_abs_logit_diff": max(t["max_abs_diff_vs_donor_logits"] for t in positive_control),
            "argmax_matches_donor": sum(t["argmax_matches_donor"] for t in positive_control),
            "per_trio": positive_control,
        },
        "layer_descent": {
            str(layer): {
                "alpha_mean": statistics.mean(t["alpha"] for t in rows),
                "alphas": [round(t["alpha"], 4) for t in rows],
                "flips_to_donor": sum(t["flip_to_donor"] for t in rows),
            }
            for layer, rows in per_layer.items()
        },
        "per_layer_raw": {str(k): v for k, v in per_layer.items()},
    }
    (ROOT / "results" / "gate_b_v2_layer_descent.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Gate B v2: Norm Audit, Positive Control, Layer Descent", "",
        f"{len(chosen)} trios (clean argmaxes differ).", "",
        "## Norm audit (main run's noise displaced by ||h_rec||, value by ||h_don-h_rec||)", "",
        "| Layer | mean ||h_rec|| | mean ||h_don-h_rec|| | noise/value displacement ratio |",
        "|---|---:|---:|---:|",
    ]
    for layer in LAYERS:
        na = summary["norm_audit"][str(layer)]
        lines.append(f"| {layer} | {na['mean_h_recipient_norm']:.1f} | "
                     f"{na['mean_value_displacement_norm']:.1f} | "
                     f"{na['noise_vs_value_displacement_ratio']:.1f}x |")
    pc = summary["positive_control_layer23"]
    lines += [
        "", "## Positive control (layer 23)", "",
        f"Patched digit logits vs donor clean logits: max abs diff "
        f"{pc['max_abs_logit_diff']:.4f}; argmax matches donor in "
        f"{pc['argmax_matches_donor']}/{len(chosen)}.", "",
        "## Layer descent (value patch, alpha toward donor / flips)", "",
        "| Layer | alpha mean | flips to donor |", "|---|---:|---:|",
    ]
    for layer in LAYERS:
        ld = summary["layer_descent"][str(layer)]
        lines.append(f"| {layer} | {ld['alpha_mean']:.3f} | {ld['flips_to_donor']}/{len(chosen)} |")
    (ROOT / "results" / "gate_b_v2_layer_descent.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
