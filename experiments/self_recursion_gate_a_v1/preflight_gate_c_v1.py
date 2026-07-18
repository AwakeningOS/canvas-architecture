"""Gate C v1 preflight entry gate (GATE_C_PREREGISTRATION.md v1.1, P1-P6).

Scans K = 2, 3, 4 and selects the smallest K whose plain accuracy on the
20-item precheck falls in [0.50, 0.80]. Hard cap: 20 precheck items per K
(pre-registered; the definitive >=50 wrong / >=50 correct check happens on
the full clean pass of the main run, before any injection compute).

On full PASS this script emits results/gate_c_v1_items.json and
runner/gate_c_v1_config.json and STOPS. The main experiment additionally
requires the experimenter's explicit approval - nothing here launches it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_c_v1_data import (  # noqa: E402
    N_POSITIONS,
    audit_donor_eligibility,
    enumerate_items,
)

LAYER_IDX = 15
DIGITS = [str(i) for i in range(N_POSITIONS)]
K_CANDIDATES = (2, 3, 4)
PRECHECK_HARD_CAP = 20

THRESHOLDS = {
    "min_unique_items": 100,                    # P1
    "min_greedy_token_in_candidate_set": 0.90,  # P2 (plain)
    "min_trace_format_compliance": 0.90,        # P2 (decomposed)
    "plain_accuracy_band": [0.50, 0.80],        # P3
    "min_decomposed_advantage": 0.10,           # P4
    "min_projected_wrong_and_correct": 50,      # P5 (projection; definitive at clean pass)
    "min_donor_coverage": 0.90,                 # P6
}


def load_model():
    manifest = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(manifest["local_dir"], trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        manifest["local_dir"], trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return manifest["local_dir"], tok, model


def spread_indices(n: int, count: int) -> list[int]:
    """Evenly spread precheck indices over the enumeration (not just the
    head, which clusters small A starts)."""
    if n <= count:
        return list(range(n))
    return [round(i * (n - 1) / (count - 1)) for i in range(count)]


def greedy_ids(tok, model, prompt: str, max_new: int) -> list[int]:
    inputs = tok(prompt, return_tensors="pt")
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return gen[0, inputs["input_ids"].shape[1]:].tolist()


def audit_plain_tokens(tok, model, items, n_prompts: int) -> dict:
    bare = {d: tok.encode(d, add_special_tokens=False) for d in DIGITS}
    observations = []
    for item in items[:n_prompts]:
        new_ids = greedy_ids(tok, model, item["plain_prompt"], 2)
        first = new_ids[0]
        matched, prefix = None, None
        for d, ids in bare.items():
            if len(ids) == 1 and first == ids[0]:
                matched, prefix = d, []
        if matched is None and len(new_ids) >= 2 and tok.decode([first]).strip() == "":
            for d, ids in bare.items():
                if len(ids) == 1 and new_ids[1] == ids[0]:
                    matched, prefix = d, [first]
        observations.append({"ids": new_ids[:2], "matched": matched, "prefix": prefix})
    matched_obs = [o for o in observations if o["matched"] is not None]
    in_set = len(matched_obs) / len(observations)
    prefixes = {tuple(o["prefix"]) for o in matched_obs}
    consistent = len(prefixes) == 1
    single = all(len(bare[d]) == 1 for d in DIGITS)
    return {
        "in_set_rate": in_set,
        "prefix_consistent": consistent,
        "scoring_token_ids": {d: bare[d][0] for d in DIGITS} if single else None,
        "answer_prefix_ids": list(next(iter(prefixes))) if consistent and prefixes else None,
        "pass": (in_set >= THRESHOLDS["min_greedy_token_in_candidate_set"]
                 and consistent and single),
    }


def parse_trace(k: int, generated_text: str) -> tuple[int | None, bool]:
    first_line = generated_text.split("\n")[0]
    values = re.findall(r"(\d+)\s*(?:,\s*after move \d+:|$)", first_line.strip())
    compliant = len(values) == k and all(v.isdigit() for v in values)
    final = int(values[-1]) if values else None
    return final, compliant


def run_decomposed(tok, model, item, digit_ids: set[int], prefix_id: int | None):
    k = item["k"]
    new_ids = greedy_ids(tok, model, item["decomposed_prompt"], 8 * k + 10)
    text = tok.decode(new_ids)
    final, compliant = parse_trace(k, text)
    # Token-level check: the last digit token on the first generated line
    # must be preceded by the same prefix token as the plain format.
    prefix_ok = None
    if prefix_id is not None:
        digit_positions = []
        decoded = ""
        for idx, tid in enumerate(new_ids):
            decoded += tok.decode([tid])
            if tid in digit_ids:
                digit_positions.append(idx)
            if "\n" in decoded:
                break
        if digit_positions:
            last = digit_positions[-1]
            prefix_ok = last > 0 and new_ids[last - 1] == prefix_id
    return final, compliant, prefix_ok


def plain_answer(tok, model, token_ids, prefix_ids, prompt: str) -> int:
    inputs = tok(prompt, return_tensors="pt")
    if prefix_ids:
        extra = torch.tensor([prefix_ids])
        inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(extra)], dim=1)
    with torch.inference_mode():
        out = model(**inputs)
    logits = [out.logits[0, -1, token_ids[d]].item() for d in DIGITS]
    return max(range(len(logits)), key=logits.__getitem__)


def evaluate_k(tok, model, k: int, precheck_n: int) -> dict:
    items = enumerate_items(k)
    report: dict = {"k": k, "n_unique_items": len(items),
                    "p1_pass": len(items) >= THRESHOLDS["min_unique_items"]}
    if not report["p1_pass"]:
        return report

    idx = spread_indices(len(items), precheck_n)
    pre_items = [items[i] for i in idx]

    p2_plain = audit_plain_tokens(tok, model, pre_items, min(5, precheck_n))
    report["p2_plain"] = {key: p2_plain[key] for key in
                         ("in_set_rate", "prefix_consistent", "pass")}
    if not p2_plain["pass"]:
        report["p2_pass"] = False
        return report
    token_ids = p2_plain["scoring_token_ids"]
    prefix_ids = p2_plain["answer_prefix_ids"]
    digit_id_set = {int(v) for v in token_ids.values()}
    prefix_id = prefix_ids[0] if prefix_ids else None

    plain_preds, dec_preds, compliant_flags, prefix_flags = [], [], [], []
    for item in pre_items:
        plain_preds.append(plain_answer(tok, model, token_ids, prefix_ids, item["plain_prompt"]))
        final, compliant, prefix_ok = run_decomposed(tok, model, item, digit_id_set, prefix_id)
        dec_preds.append(final)
        compliant_flags.append(compliant)
        prefix_flags.append(prefix_ok)

    n = len(pre_items)
    plain_acc = sum(p == t["truth"] for p, t in zip(plain_preds, pre_items)) / n
    dec_acc = sum(p == t["truth"] for p, t in zip(dec_preds, pre_items)) / n
    compliance = sum(compliant_flags) / n
    prefix_rate = (sum(1 for f in prefix_flags if f) / len([f for f in prefix_flags if f is not None])
                   if any(f is not None for f in prefix_flags) else 0.0)
    projected_wrong = len(items) * (1 - plain_acc)
    projected_correct = len(items) * plain_acc
    donor_audit = audit_donor_eligibility(pre_items, plain_preds)

    low, high = THRESHOLDS["plain_accuracy_band"]
    report.update({
        "p2_pass": compliance >= THRESHOLDS["min_trace_format_compliance"],
        "trace_format_compliance": compliance,
        "trace_final_token_prefix_rate": prefix_rate,
        "precheck_n": n,
        "plain_accuracy": plain_acc,
        "decomposed_accuracy": dec_acc,
        "p3_pass": low <= plain_acc <= high,
        "p3_direction": ("too_easy" if plain_acc > high
                         else "too_hard" if plain_acc < low else "in_band"),
        "p4_advantage": dec_acc - plain_acc,
        "p4_pass": dec_acc - plain_acc >= THRESHOLDS["min_decomposed_advantage"],
        "p5_projected_wrong": projected_wrong,
        "p5_projected_correct": projected_correct,
        "p5_pass": (projected_wrong >= THRESHOLDS["min_projected_wrong_and_correct"]
                    and projected_correct >= THRESHOLDS["min_projected_wrong_and_correct"]),
        "p6_donor_audit": donor_audit,
        "p6_pass": (donor_audit["c3_coverage"] >= THRESHOLDS["min_donor_coverage"]
                    and donor_audit["c4_coverage"] >= THRESHOLDS["min_donor_coverage"]),
        "scoring_token_ids": token_ids,
        "answer_prefix_ids": prefix_ids,
    })
    report["all_pass"] = all(report[key] for key in
                             ("p1_pass", "p2_pass", "p3_pass", "p4_pass", "p5_pass", "p6_pass"))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precheck-n", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.precheck_n <= PRECHECK_HARD_CAP:
        raise SystemExit(f"--precheck-n must be in [1, {PRECHECK_HARD_CAP}] (hard cap)")

    local_dir, tok, model = load_model()
    report = {"thresholds": THRESHOLDS, "k_scan": []}
    chosen = None
    for k in K_CANDIDATES:
        result = evaluate_k(tok, model, k, args.precheck_n)
        report["k_scan"].append(result)
        print(f"K={k}: " + json.dumps({key: result.get(key) for key in (
            "n_unique_items", "plain_accuracy", "decomposed_accuracy",
            "trace_format_compliance", "p3_direction", "all_pass")}), flush=True)
        if result.get("p3_pass") is True:
            chosen = result
            break
        if result.get("p3_direction") == "too_hard":
            break  # larger K only gets harder

    status = "PASS" if (chosen and chosen["all_pass"]) else "FAIL"
    report["status"] = status
    report["chosen_k"] = chosen["k"] if chosen else None

    if status == "PASS":
        k = chosen["k"]
        items = enumerate_items(k)
        out_items = [{"id": f"{i:04d}", **t} for i, t in enumerate(items)]
        (ROOT / "results" / "gate_c_v1_items.json").write_text(
            json.dumps(out_items, indent=2) + "\n", encoding="utf-8")
        config = {
            "local_dir": local_dir,
            "layer_idx": LAYER_IDX,
            "k": k,
            "digits": DIGITS,
            "scoring_token_ids": chosen["scoring_token_ids"],
            "answer_prefix_ids": chosen["answer_prefix_ids"],
            "primary_alpha": 0.5,
            "alphas": [0.25, 0.5, 1.0],
        }
        (ROOT / "runner" / "gate_c_v1_config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"emitted {len(out_items)} items (K={k}) and config. "
              "MAIN RUN NOT STARTED: requires explicit experimenter approval.")

    (ROOT / "results" / "gate_c_v1_preflight.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [f"# Gate C v1 Preflight", "", f"Status: **{status}**",
             f"Chosen K: {report['chosen_k']}", ""]
    for result in report["k_scan"]:
        lines.append(f"## K={result['k']}")
        for key in ("n_unique_items", "p1_pass", "p2_pass", "trace_format_compliance",
                    "plain_accuracy", "decomposed_accuracy", "p3_pass", "p4_advantage",
                    "p4_pass", "p5_projected_wrong", "p5_projected_correct", "p5_pass",
                    "p6_donor_audit", "p6_pass", "all_pass"):
            if key in result:
                lines.append(f"- {key}: {result[key]}")
        lines.append("")
    lines.append("Main run requires explicit experimenter approval even after PASS.")
    (ROOT / "results" / "gate_c_v1_preflight.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"preflight status: {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
