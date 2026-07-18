"""Gate C v2 K=3 preflight - approved scope ONLY.

Measures, on 20 evenly-spread unique K=3 problems (of 234 enumerated):
  - plain accuracy (candidate-token scoring, audited prefix from v1 config)
  - decomposed accuracy and trace-format compliance
  - activation capturability at layer 15 for both the plain answer position
    and the decomposed final-answer position (finite, non-zero norms)
Single process (1 worker), hard self-imposed 10-minute budget: stops
submitting new items past the deadline and reports what completed.
NO training, no injection, no translator.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_c_v1_data import enumerate_items  # noqa: E402

K = 3
N_ITEMS = 20
BUDGET_S = 10 * 60


def main() -> int:
    config = json.loads((ROOT / "runner" / "gate_c_v1_config.json").read_text(encoding="utf-8"))
    digits = config["digits"]
    token_ids = {d: int(i) for d, i in config["scoring_token_ids"].items()}
    prefix_ids = [int(i) for i in config["answer_prefix_ids"]]
    layer_idx = int(config["layer_idx"])

    tok = AutoTokenizer.from_pretrained(config["local_dir"], trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        config["local_dir"], trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    items_all = enumerate_items(K)
    idx = [round(i * (len(items_all) - 1) / (N_ITEMS - 1)) for i in range(N_ITEMS)]
    items = [items_all[i] for i in idx]

    def capture(prompt: str) -> tuple[list[float], float]:
        captured = {}

        def hook(_m, _a, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["h"] = hidden[:, -1, :].detach().clone()

        inputs = tok(prompt, return_tensors="pt")
        extra = torch.tensor([prefix_ids])
        inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(extra)], dim=1)
        handle = model.model.layers[layer_idx].register_forward_hook(hook)
        try:
            with torch.inference_mode():
                out = model(**inputs)
        finally:
            handle.remove()
        logits = [out.logits[0, -1, token_ids[d]].item() for d in digits]
        return logits, captured["h"][0].norm().item()

    started = time.monotonic()
    rows = []
    for item in items:
        if time.monotonic() - started > BUDGET_S:
            print("BUDGET REACHED: stopping early", flush=True)
            break
        plain_logits, plain_norm = capture(item["plain_prompt"])
        plain_ans = int(digits[max(range(len(plain_logits)), key=plain_logits.__getitem__)])

        dec_inputs = tok(item["decomposed_prompt"], return_tensors="pt")
        with torch.inference_mode():
            gen = model.generate(**dec_inputs, max_new_tokens=8 * K + 10,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0, dec_inputs["input_ids"].shape[1]:].tolist())
        first_line = text.split("\n")[0]
        values = re.findall(r"(\d+)\s*(?:,\s*after move \d+:|$)", first_line.strip())
        compliant = len(values) == K
        dec_ans = int(values[-1]) if values else None

        stub = item["decomposed_prompt"] + re.sub(r"\s*\d+\s*$", "", first_line)
        _, dec_norm = capture(stub)

        rows.append({
            "a": item["a"], "b": item["b"], "moves": item["moves"],
            "truth": item["truth"], "plain_answer": plain_ans,
            "plain_correct": int(plain_ans == item["truth"]),
            "decomposed_answer": dec_ans,
            "decomposed_correct": int(dec_ans == item["truth"]),
            "trace_compliant": int(compliant),
            "h_plain_norm": plain_norm, "h_dec_norm": dec_norm,
            "capture_ok": int(all(math.isfinite(x) and x > 0 for x in (plain_norm, dec_norm))),
        })
        print(f"item {len(rows)}/{N_ITEMS} done ({time.monotonic() - started:.0f}s)", flush=True)

    n = len(rows)
    summary = {
        "k": K, "n_unique_k3": len(items_all), "n_checked": n,
        "elapsed_s": time.monotonic() - started,
        "plain_accuracy": sum(r["plain_correct"] for r in rows) / n,
        "decomposed_accuracy": sum(r["decomposed_correct"] for r in rows) / n,
        "trace_compliance": sum(r["trace_compliant"] for r in rows) / n,
        "capture_ok_rate": sum(r["capture_ok"] for r in rows) / n,
        "mean_h_plain_norm": sum(r["h_plain_norm"] for r in rows) / n,
        "mean_h_dec_norm": sum(r["h_dec_norm"] for r in rows) / n,
        "rows": rows,
        "scope_note": "preflight only; no training, no injection (per approval)",
    }
    (ROOT / "results" / "gate_c_v2_k3_preflight.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Gate C v2 K=3 Preflight", "",
        f"{n}/{N_ITEMS} items in {summary['elapsed_s']:.0f}s "
        f"(234 unique K=3 problems total).", "",
        f"- plain accuracy: {summary['plain_accuracy']:.2f}",
        f"- decomposed accuracy: {summary['decomposed_accuracy']:.2f}",
        f"- trace compliance: {summary['trace_compliance']:.2f}",
        f"- activation capture ok: {summary['capture_ok_rate']:.2f} "
        f"(mean norms plain {summary['mean_h_plain_norm']:.1f} / "
        f"dec {summary['mean_h_dec_norm']:.1f})", "",
        "No training or injection was run.",
    ]
    (ROOT / "results" / "gate_c_v2_k3_preflight.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
