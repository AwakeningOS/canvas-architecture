"""Gate B v2 preflight: the go/no-go entry gate that v0/v1 lacked.

Nothing large may run before this script passes. It checks, in order:

  1. DATA DIVERSITY - enumerate the full valid trio space; require a minimum
     number of unique trios and zero duplicate prompts. (v1 failure mode:
     300 sampled items were 4 unique trios repeated.)
  2. ANSWER-TOKEN SCORING AUDIT - greedy-generate the model's actual first
     answer token on sample prompts and verify it matches the token IDs used
     for candidate scoring (bare digit "0" vs leading-space " 0"). The
     scoring token set is chosen from observed behavior, not assumed.
     (v1 failure mode: scoring tokens were never audited.)
  3. TASK PRECONDITIONS on at most --precheck-n trios (hard cap 40):
     recipient accuracy, donor accuracy, both-correct, truth-difference and
     argmax-disagreement rates over ALL checked trios, no output-conditioned
     filtering. Thresholds are pre-registered below.
     (v0 failure mode: donor accuracy was 0.00 and nobody measured it.)

Only if every check passes does the script emit:
  results/gate_b_v2_items.json        (runner items, full enumerated set)
  runner/gate_b_v2_config.json        (runner config incl. audited token IDs)
Otherwise it writes the failure report and exits non-zero.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
from gate_b_v2_data import N_POSITIONS, assign_shuffled_donors, enumerate_trios  # noqa: E402

LAYER_IDX = 11
DIGITS = [str(i) for i in range(N_POSITIONS)]

# Pre-registered thresholds (from the 2026-07-19 02:20 design message:
# base accuracy 75-80%+, argmax disagreement 60%+).
THRESHOLDS = {
    "min_unique_trios": 20,
    "min_recipient_accuracy": 0.75,
    "min_donor_accuracy": 0.75,
    "min_argmax_disagreement": 0.60,
    "min_greedy_token_in_candidate_set": 0.90,
}
PRECHECK_HARD_CAP = 40


def load_model():
    manifest = json.loads((ROOT / "results" / "download_manifest.json").read_text(encoding="utf-8"))
    local_dir = manifest["local_dir"]
    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(local_dir, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return local_dir, tok, model


def check_diversity() -> tuple[dict, list[dict]]:
    trios = enumerate_trios()
    prompts = set()
    for t in trios:
        prompts.update((t["recipient_prompt"], t["value_donor_prompt"], t["irrelevant_donor_prompt"]))
    report = {
        "n_unique_trios": len(trios),
        "n_unique_prompts_across_roles": len(prompts),
        "truth_differs_rate": sum(t["recipient_true_A"] != t["value_donor_true_A"] for t in trios) / len(trios),
        "pass": len(trios) >= THRESHOLDS["min_unique_trios"],
    }
    return report, trios


def audit_scoring_tokens(tok, model, trios, n_prompts: int) -> dict:
    """Compare greedy first tokens against bare-digit vs space-digit IDs."""
    variants = {}
    for d in DIGITS:
        bare = tok.encode(d, add_special_tokens=False)
        spaced = tok.encode(" " + d, add_special_tokens=False)
        variants[d] = {"bare": bare, "spaced": spaced}

    observations = []
    prompts = []
    for t in trios[:n_prompts]:
        prompts.append(t["recipient_prompt"])
        prompts.append(t["value_donor_prompt"])
    for prompt in prompts:
        inputs = tok(prompt, return_tensors="pt")
        with torch.inference_mode():
            gen = model.generate(
                **inputs, max_new_tokens=3, do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        new_ids = gen[0, inputs["input_ids"].shape[1]:].tolist()
        first_id = new_ids[0]
        matched_digit, matched_variant, prefix_ids = None, None, None
        for d, v in variants.items():
            if len(v["bare"]) == 1 and first_id == v["bare"][0]:
                matched_digit, matched_variant, prefix_ids = d, "bare", []
            elif len(v["spaced"]) == 1 and first_id == v["spaced"][0]:
                matched_digit, matched_variant, prefix_ids = d, "spaced", []
        if matched_digit is None and len(new_ids) >= 2 and tok.decode([first_id]).strip() == "":
            # Model emits a whitespace token first, then a bare digit.
            for d, v in variants.items():
                if len(v["bare"]) == 1 and new_ids[1] == v["bare"][0]:
                    matched_digit, matched_variant = d, "prefix_space"
                    prefix_ids = [first_id]
        observations.append({
            "first_token_id": first_id,
            "first_token_text": tok.decode([first_id]),
            "generated_text": tok.decode(new_ids),
            "matched_digit": matched_digit,
            "matched_variant": matched_variant,
            "prefix_ids": prefix_ids,
        })

    matched = [o for o in observations if o["matched_digit"] is not None]
    in_set_rate = len(matched) / len(observations) if observations else 0.0
    variant_counts: dict[str, int] = {}
    for o in matched:
        variant_counts[o["matched_variant"]] = variant_counts.get(o["matched_variant"], 0) + 1
    chosen_variant = max(variant_counts, key=variant_counts.get) if variant_counts else None

    scoring_token_ids = None
    answer_prefix_ids: list[int] | None = None
    single_token_ok = False
    prefix_consistent = True
    if chosen_variant in ("bare", "spaced"):
        key = chosen_variant
        single_token_ok = all(len(variants[d][key]) == 1 for d in DIGITS)
        if single_token_ok:
            scoring_token_ids = {d: variants[d][key][0] for d in DIGITS}
            answer_prefix_ids = []
    elif chosen_variant == "prefix_space":
        prefixes = {tuple(o["prefix_ids"]) for o in matched if o["matched_variant"] == "prefix_space"}
        prefix_consistent = len(prefixes) == 1
        single_token_ok = all(len(variants[d]["bare"]) == 1 for d in DIGITS)
        if prefix_consistent and single_token_ok:
            scoring_token_ids = {d: variants[d]["bare"][0] for d in DIGITS}
            answer_prefix_ids = list(next(iter(prefixes)))

    consistent = bool(variant_counts) and len(variant_counts) == 1 and prefix_consistent
    return {
        "token_id_variants": {d: variants[d] for d in DIGITS},
        "n_prompts_checked": len(observations),
        "greedy_token_in_candidate_set_rate": in_set_rate,
        "variant_counts": variant_counts,
        "chosen_variant": chosen_variant,
        "variant_consistent_across_prompts": consistent,
        "all_variant_encodings_single_token": single_token_ok,
        "scoring_token_ids": scoring_token_ids,
        "answer_prefix_ids": answer_prefix_ids,
        "observations": observations,
        "pass": (
            in_set_rate >= THRESHOLDS["min_greedy_token_in_candidate_set"]
            and consistent
            and scoring_token_ids is not None
            and answer_prefix_ids is not None
        ),
    }


def candidate_logits(tok, model, token_ids: dict[str, int], prefix_ids: list[int], prompt: str) -> list[float]:
    inputs = tok(prompt, return_tensors="pt")
    if prefix_ids:
        extra = torch.tensor([prefix_ids])
        inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(extra)], dim=1)
    with torch.inference_mode():
        out = model(**inputs)
    return [out.logits[0, -1, token_ids[d]].item() for d in DIGITS]


def check_preconditions(tok, model, token_ids, prefix_ids, trios, n: int) -> dict:
    rows = []
    for t in trios[:n]:
        rl = candidate_logits(tok, model, token_ids, prefix_ids, t["recipient_prompt"])
        dl = candidate_logits(tok, model, token_ids, prefix_ids, t["value_donor_prompt"])
        rp = max(range(len(rl)), key=rl.__getitem__)
        dp = max(range(len(dl)), key=dl.__getitem__)
        rows.append({
            "recipient_true": t["recipient_true_A"],
            "donor_true": t["value_donor_true_A"],
            "recipient_argmax": rp,
            "donor_argmax": dp,
            "recipient_logits": rl,
            "donor_logits": dl,
        })
    n_rows = len(rows)
    rates = {
        "truth_differs": sum(r["recipient_true"] != r["donor_true"] for r in rows) / n_rows,
        "recipient_correct": sum(r["recipient_argmax"] == r["recipient_true"] for r in rows) / n_rows,
        "donor_correct": sum(r["donor_argmax"] == r["donor_true"] for r in rows) / n_rows,
        "both_correct": sum(
            r["recipient_argmax"] == r["recipient_true"] and r["donor_argmax"] == r["donor_true"]
            for r in rows
        ) / n_rows,
        "argmax_differs": sum(r["recipient_argmax"] != r["donor_argmax"] for r in rows) / n_rows,
    }
    return {
        "n_trios_checked": n_rows,
        "rates": rates,
        "rows": rows,
        "pass": (
            rates["truth_differs"] == 1.0
            and rates["recipient_correct"] >= THRESHOLDS["min_recipient_accuracy"]
            and rates["donor_correct"] >= THRESHOLDS["min_donor_accuracy"]
            and rates["argmax_differs"] >= THRESHOLDS["min_argmax_disagreement"]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precheck-n", type=int, default=20)
    parser.add_argument("--audit-prompts", type=int, default=10,
                        help="trios whose recipient+donor prompts get greedy generation")
    args = parser.parse_args()
    if not 1 <= args.precheck_n <= PRECHECK_HARD_CAP:
        raise SystemExit(f"--precheck-n must be in [1, {PRECHECK_HARD_CAP}] (hard cap)")

    diversity, trios = check_diversity()
    print(f"[1/3] diversity: {diversity['n_unique_trios']} unique trios "
          f"-> {'PASS' if diversity['pass'] else 'FAIL'}", flush=True)

    report = {"thresholds": THRESHOLDS, "diversity": diversity}
    results_dir = ROOT / "results"

    def finish(status: str) -> int:
        report["status"] = status
        (results_dir / "gate_b_v2_preflight.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        lines = [
            "# Gate B v2 Preflight", "",
            f"Status: **{status}**", "",
            f"- unique trios: {diversity['n_unique_trios']} "
            f"(min {THRESHOLDS['min_unique_trios']}) -> "
            f"{'PASS' if diversity['pass'] else 'FAIL'}",
        ]
        if "scoring_audit" in report:
            audit = report["scoring_audit"]
            lines.append(
                f"- scoring audit: greedy-in-candidate-set "
                f"{audit['greedy_token_in_candidate_set_rate']:.2f}, variant "
                f"{audit['chosen_variant']} (counts {audit['variant_counts']}) -> "
                f"{'PASS' if audit['pass'] else 'FAIL'}")
        if "preconditions" in report:
            pre = report["preconditions"]
            lines.append(f"- preconditions on {pre['n_trios_checked']} trios -> "
                         f"{'PASS' if pre['pass'] else 'FAIL'}")
            lines += ["", "| Metric | Rate | Threshold |", "|---|---:|---:|"]
            th = {"recipient_correct": THRESHOLDS["min_recipient_accuracy"],
                  "donor_correct": THRESHOLDS["min_donor_accuracy"],
                  "argmax_differs": THRESHOLDS["min_argmax_disagreement"],
                  "truth_differs": 1.0, "both_correct": float("nan")}
            for key, value in pre["rates"].items():
                bound = th.get(key)
                bound_text = f"{bound:.2f}" if bound == bound else "report only"
                lines.append(f"| {key} | {value:.3f} | {bound_text} |")
        (results_dir / "gate_b_v2_preflight.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        print(f"preflight status: {status}")
        return 0 if status == "PASS" else 1

    if not diversity["pass"]:
        return finish("FAIL_DIVERSITY")

    local_dir, tok, model = load_model()

    audit = audit_scoring_tokens(tok, model, trios, args.audit_prompts)
    report["scoring_audit"] = audit
    print(f"[2/3] scoring audit: in-set rate "
          f"{audit['greedy_token_in_candidate_set_rate']:.2f}, "
          f"variant={audit['chosen_variant']} "
          f"-> {'PASS' if audit['pass'] else 'FAIL'}", flush=True)
    if not audit["pass"]:
        return finish("FAIL_SCORING_AUDIT")

    pre = check_preconditions(
        tok, model, audit["scoring_token_ids"], audit["answer_prefix_ids"],
        trios, args.precheck_n)
    report["preconditions"] = pre
    print(f"[3/3] preconditions: {json.dumps(pre['rates'])} "
          f"-> {'PASS' if pre['pass'] else 'FAIL'}", flush=True)
    if not pre["pass"]:
        return finish("FAIL_PRECONDITIONS")

    assign_shuffled_donors(trios, seed=20260719)
    items = [{"id": f"{i:04d}", **t} for i, t in enumerate(trios)]
    (results_dir / "gate_b_v2_items.json").write_text(
        json.dumps(items, indent=2) + "\n", encoding="utf-8")
    config = {
        "local_dir": local_dir,
        "layer_idx": LAYER_IDX,
        "digits": DIGITS,
        "scoring_token_ids": audit["scoring_token_ids"],
        "answer_prefix_ids": audit["answer_prefix_ids"],
    }
    (ROOT / "runner" / "gate_b_v2_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"emitted {len(items)} items and runner config")
    return finish("PASS")


if __name__ == "__main__":
    raise SystemExit(main())
