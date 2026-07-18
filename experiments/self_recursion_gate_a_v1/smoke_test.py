"""Gate A plumbing smoke test for Qwen3.5-0.8B, pinned setup.

Fixed for this pass (see docs/SELF_RECURSION_TASK_PREREGISTRATION_2026-07-19.md):
  - pure text class (Qwen3_5ForCausalLM), vision encoder never touched
  - layer 11 (a full_attention layer; layer_types repeats
    linear,linear,linear,full every 4 layers, so indices 3,7,11,15,19,23 are
    full_attention)
  - last input token position
  - backbone fully frozen (no training in this script)
  - read-only first: no reinjection/Canvas yet, just verify the plumbing

Checks, in the order requested:
  1. output_hidden_states retrieves layer 11's activation.
  2. A forward hook on model.model.layers[11] retrieves the same activation.
  3. Attaching a hook that does not modify anything leaves output exactly
     unchanged (bitwise) versus no hook at all.
  4. A hook that adds an exact-zero vector leaves output exactly unchanged.
  5. A hook that adds a small nonzero vector changes the output token
     probabilities.
  6. The vision encoder is never instantiated/executed for this class.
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
PROMPT = "The capital of France is"


def main() -> None:
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(LOCAL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    results = {}

    # Check 6 first: confirm no vision submodule exists on this class at all.
    has_vision_attr = any("visual" in name.lower() or "vision" in name.lower() for name, _ in model.named_modules())
    results["check6_no_vision_module_present"] = not has_vision_attr

    layer_block_type = model.model.layers[LAYER_IDX].block_type
    results["layer_11_block_type"] = layer_block_type

    inputs = tok(PROMPT, return_tensors="pt")

    # Check 1: output_hidden_states.
    with torch.no_grad():
        out_hs = model(**inputs, output_hidden_states=True)
    hidden_states = out_hs.hidden_states
    results["check1_num_hidden_states_entries"] = len(hidden_states) if hidden_states is not None else None
    results["check1_ok"] = hidden_states is not None and len(hidden_states) >= LAYER_IDX + 2
    layer11_via_output_hidden_states = hidden_states[LAYER_IDX + 1][0, -1].clone() if results["check1_ok"] else None

    # Check 2: forward hook captures the same activation.
    captured = {}

    def capture_hook(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        captured["value"] = hs[0, -1].clone()
        return output

    handle = model.model.layers[LAYER_IDX].register_forward_hook(capture_hook)
    with torch.no_grad():
        model(**inputs)
    handle.remove()
    hooked_value = captured.get("value")
    if layer11_via_output_hidden_states is not None and hooked_value is not None:
        match = torch.allclose(layer11_via_output_hidden_states, hooked_value, atol=1e-5)
    else:
        match = None
    results["check2_hook_matches_output_hidden_states"] = bool(match) if match is not None else None
    results["check2_max_abs_diff"] = (
        float((layer11_via_output_hidden_states - hooked_value).abs().max())
        if layer11_via_output_hidden_states is not None and hooked_value is not None
        else None
    )

    # Baseline logits, no hook at all.
    with torch.no_grad():
        baseline_logits = model(**inputs).logits[0, -1].clone()

    # Check 3: no-op hook (reads but does not modify) leaves output identical.
    def noop_hook(module, args, output):
        return output

    handle = model.model.layers[LAYER_IDX].register_forward_hook(noop_hook)
    with torch.no_grad():
        noop_logits = model(**inputs).logits[0, -1].clone()
    handle.remove()
    results["check3_noop_hook_bitwise_identical"] = bool(torch.equal(baseline_logits, noop_logits))

    # Check 4: zero-injection hook leaves output identical.
    def make_injection_hook(vec):
        def hook(module, args, output):
            if isinstance(output, tuple):
                hs = output[0].clone()
                hs[:, -1, :] = hs[:, -1, :] + vec
                return (hs,) + output[1:]
            hs = output.clone()
            hs[:, -1, :] = hs[:, -1, :] + vec
            return hs
        return hook

    hidden_size = model.config.hidden_size
    zero_vec = torch.zeros(hidden_size)
    handle = model.model.layers[LAYER_IDX].register_forward_hook(make_injection_hook(zero_vec))
    with torch.no_grad():
        zero_inject_logits = model(**inputs).logits[0, -1].clone()
    handle.remove()
    results["check4_zero_injection_bitwise_identical"] = bool(torch.equal(baseline_logits, zero_inject_logits))

    # Check 5: small nonzero injection changes output probabilities.
    small_vec = torch.randn(hidden_size) * 0.01
    handle = model.model.layers[LAYER_IDX].register_forward_hook(make_injection_hook(small_vec))
    with torch.no_grad():
        small_inject_logits = model(**inputs).logits[0, -1].clone()
    handle.remove()
    baseline_probs = torch.softmax(baseline_logits, -1)
    small_inject_probs = torch.softmax(small_inject_logits, -1)
    prob_changed = not torch.allclose(baseline_probs, small_inject_probs, atol=1e-6)
    results["check5_small_injection_changes_output_probs"] = bool(prob_changed)
    results["check5_max_prob_abs_diff"] = float((baseline_probs - small_inject_probs).abs().max())

    out_path = ROOT / "results" / "smoke_test_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    all_pass = (
        results["check6_no_vision_module_present"]
        and results["check1_ok"]
        and results["check2_hook_matches_output_hidden_states"]
        and results["check3_noop_hook_bitwise_identical"]
        and results["check4_zero_injection_bitwise_identical"]
        and results["check5_small_injection_changes_output_probs"]
    )
    print("\nALL CHECKS PASS" if all_pass else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
