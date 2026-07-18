"""Gate C v2.4 clean preflight: scoring audit then 28 frozen items.

No hooks, hidden states, patching, translator, sampling, or non-preflight
split is used. Existing partial results require an explicit --resume flag.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "clean_preflight"
MODEL_DIR = (ROOT.parent / "self_recursion_gate_a_v1" / "model_cache" /
             "models--Qwen--Qwen3.5-0.8B" / "snapshots" /
             "2fc06364715b967f1860aea9cf38778875588b17")
EXPECTED_ITEMS = 28
AUDIT_ITEMS = 7
DEADLINE_SECONDS = 11.5 * 60
DIGITS = tuple(str(value) for value in range(7))


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_fsync(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_preflight() -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / "balanced_dataset.jsonl").read_text().splitlines() if line]
    selected = [row for row in rows if row["split"] == "preflight"]
    if len(selected) != EXPECTED_ITEMS or Counter(row["answer"] for row in selected) != Counter({i: 4 for i in range(7)}):
        raise RuntimeError("frozen preflight must contain exactly four items per answer class")
    return selected


def parse_generated(tokens: list[int], scores: tuple[torch.Tensor, ...], tokenizer,
                    digit_ids: dict[str, int], mode: str) -> dict:
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    answer_pattern = (r"Final answer\s*:\s*([0-6])" if mode == "step"
                      else r"(?:final result is|answer\s*:)\D*([0-6])")
    match = re.search(answer_pattern, text, re.I)
    answer = int(match.group(1)) if match else None

    answer_token_index = None
    if answer is not None:
        candidates = []
        for index, token_id in enumerate(tokens):
            if token_id != digit_ids[str(answer)]:
                continue
            prefix = tokenizer.decode(tokens[:index + 1], skip_special_tokens=True)
            if re.search(answer_pattern + r"\s*$", prefix, re.I):
                candidates.append(index)
        if candidates:
            answer_token_index = candidates[-1] if mode == "step" else candidates[0]

    logits = None
    candidate_answer = None
    score_matches_greedy = False
    if answer_token_index is not None and answer_token_index < len(scores):
        logits = {digit: float(scores[answer_token_index][0, token_id])
                  for digit, token_id in digit_ids.items()}
        candidate_answer = int(max(logits, key=logits.get))
        score_matches_greedy = candidate_answer == answer
    return {
        "generated_text": text, "answer": answer,
        "answer_token_index": answer_token_index,
        "candidate_digit_logits": logits,
        "candidate_argmax_answer": candidate_answer,
        "candidate_argmax_matches_greedy": score_matches_greedy,
    }


def generate(prompt: str, mode: str, tokenizer, model, digit_ids: dict[str, int]) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=96 if mode == "plain" else 192,
            do_sample=False, return_dict_in_generate=True, output_scores=True,
            pad_token_id=tokenizer.eos_token_id)
    generated = output.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    return parse_generated(generated, output.scores, tokenizer, digit_ids, mode)


def step_checks(row: dict, generated: dict) -> dict:
    text = generated["generated_text"]
    expected_lines = row["step_target"].splitlines()
    format_compliant = all(line in text for line in expected_lines)
    step_values = re.findall(r"Step \d+:\s*\d+\s*[+-]\s*\d+\s*=\s*(\d+)", text)
    final_matches_steps = (generated["answer"] is not None and bool(step_values)
                           and int(step_values[-1]) == generated["answer"])
    return {"format_compliant": format_compliant,
            "final_answer_uniquely_extracted": generated["answer"] is not None,
            "intermediate_final_consistent": final_matches_steps}


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line}


def summarize(rows: list[dict], wall_seconds: float, cpu_seconds: float, state: str) -> dict:
    by_class = {str(answer): {} for answer in range(7)}
    for answer in range(7):
        subset = [row for row in rows if row["truth"] == answer]
        by_class[str(answer)] = {
            "n": len(subset),
            "plain_correct": sum(row["plain_correct"] for row in subset),
            "step_correct": sum(row["step_correct"] for row in subset),
            "strict_eligible": sum(row["strict_eligible"] for row in subset),
        }
    n = len(rows)
    plain_extracted = sum(row["plain"]["answer"] is not None for row in rows)
    step_extracted = sum(row["step"]["answer"] is not None for row in rows)
    invalid = sum((row["plain"]["answer"] is not None and row["plain"]["answer"] not in range(7)) or
                  (row["step"]["answer"] is not None and row["step"]["answer"] not in range(7)) for row in rows)
    plain_correct = sum(row["plain_correct"] for row in rows)
    step_correct = sum(row["step_correct"] for row in rows)
    strict = sum(row["strict_eligible"] for row in rows)
    agree = sum(row["answers_agree"] for row in rows)
    gates = {
        "P1_scoring_audit": True,
        "P2_output_parsing": n == 28 and plain_extracted == 28 and step_extracted >= 27 and invalid == 0,
        "P3_plain_understanding": n == 28 and plain_correct >= 14 and
                                  all(values["plain_correct"] >= 1 for values in by_class.values()),
        "P4_step_understanding": n == 28 and step_correct >= 23 and step_correct >= plain_correct and
                                 all(values["step_correct"] >= 2 for values in by_class.values()),
        "P5_strict_pairs": n == 28 and strict >= 14 and
                           all(values["strict_eligible"] >= 1 for values in by_class.values()),
    }
    passed = state == "completed" and all(gates.values())
    return {
        "state": state, "n_results": n, "plain_extracted": plain_extracted,
        "step_extracted": step_extracted, "invalid_out_of_range": invalid,
        "plain_correct": plain_correct, "step_correct": step_correct,
        "strict_eligible": strict, "answers_agree": agree,
        "plain_accuracy": plain_correct / n if n else 0,
        "step_accuracy": step_correct / n if n else 0,
        "answer_agreement_rate": agree / n if n else 0,
        "by_class": by_class, "gates": gates,
        "decision": "PREFLIGHT_PASS_MAY_REQUEST_FULL_COLLECTION" if passed else "STOP_PREFLIGHT_NOT_MET",
        "wall_seconds": wall_seconds, "cpu_seconds": cpu_seconds,
        "process_cpu_utilization_percent": 100 * cpu_seconds / wall_seconds if wall_seconds else 0,
    }


def write_summary(summary: dict) -> None:
    lines = ["# Gate C v2.4 Clean Preflight", "",
             f"- scoring audit: 7/7 PASS",
             f"- plain: {summary['plain_correct']}/28 ({summary['plain_accuracy']:.3f})",
             f"- step: {summary['step_correct']}/28 ({summary['step_accuracy']:.3f})",
             f"- answers agree: {summary['answers_agree']}/28 ({summary['answer_agreement_rate']:.3f})",
             f"- plain/step extracted: {summary['plain_extracted']}/{summary['step_extracted']}",
             f"- invalid out-of-range: {summary['invalid_out_of_range']}",
             f"- strict eligible: {summary['strict_eligible']}/28", "",
             f"Class results: `{summary['by_class']}`", "",
             f"Gates: `{summary['gates']}`", "",
             f"Runtime: {summary['wall_seconds']:.1f}s; process CPU utilization {summary['process_cpu_utilization_percent']:.1f}%", "",
             f"Decision: **{summary['decision']}**", "",
             "No hidden states, hooks, patching, translator, training, or non-preflight items were used."]
    (OUT / "preflight_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="explicitly resume saved per-item results")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "preflight_results.jsonl"
    if results_path.exists() and results_path.stat().st_size and not args.resume:
        raise SystemExit("Existing results found; explicit --resume approval is required")

    items = load_preflight()
    print(f"TARGET split=preflight items={len(items)} classes={dict(Counter(x['answer'] for x in items))}", flush=True)
    started_wall, started_cpu = time.monotonic(), time.process_time()
    deadline = started_wall + DEADLINE_SECONDS
    atomic_json(OUT / "run_status.json", {"state": "loading_model", "target_items": 28,
                                           "pid": os.getpid(), "resume": args.resume})
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    tokenization = {digit: {"bare": tokenizer.encode(digit, add_special_tokens=False),
                            "space_prefixed": tokenizer.encode(" " + digit, add_special_tokens=False)}
                    for digit in DIGITS}
    digit_ids = {digit: ids["bare"][0] for digit, ids in tokenization.items()
                 if len(ids["bare"]) == 1}
    if len(digit_ids) != 7:
        atomic_json(OUT / "scoring_audit.json", {"passed": False, "reason": "digits_not_single_tokens",
                                                  "tokenization": tokenization})
        return 2

    audit_selection = [sorted((row for row in items if row["answer"] == answer), key=lambda row: row["id"])[0]
                       for answer in range(7)]
    audit_rows = []
    for row in audit_selection:
        plain = generate(row["plain_prompt"], "plain", tokenizer, model, digit_ids)
        step = generate(row["step_prompt"], "step", tokenizer, model, digit_ids)
        leakage = bool(re.search(r"(?:Final answer|Answer)\s*:\s*[0-6]", row["plain_prompt"] + "\n" + row["step_prompt"], re.I))
        passed = (plain["answer"] is not None and step["answer"] is not None and
                  plain["candidate_argmax_matches_greedy"] and step["candidate_argmax_matches_greedy"] and
                  not leakage)
        audit_rows.append({"id": row["id"], "truth_class": row["answer"], "plain": plain,
                           "step": step, "input_answer_leakage": leakage, "passed": passed})
    audit = {"n": 7, "n_passed": sum(row["passed"] for row in audit_rows),
             "passed": all(row["passed"] for row in audit_rows),
             "digit_tokenization": tokenization, "digit_ids_used": digit_ids,
             "same_scoring_rule": "candidate bare-digit logits at the actual greedy answer-token position",
             "rows": audit_rows}
    atomic_json(OUT / "scoring_audit.json", audit)
    print(f"SCORING_AUDIT passed={audit['n_passed']}/7", flush=True)
    if not audit["passed"]:
        wall, cpu = time.monotonic() - started_wall, time.process_time() - started_cpu
        atomic_json(OUT / "run_status.json", {"state": "stopped_scoring_audit", "decision": "STOP_SCORING_AUDIT_FAILED"})
        atomic_json(OUT / "runtime_metrics.json", {"wall_seconds": wall, "cpu_seconds": cpu,
                                                    "process_cpu_utilization_percent": 100 * cpu / wall})
        return 2

    done = completed_ids(results_path)
    pending = [row for row in items if row["id"] not in done]
    atomic_json(OUT / "run_status.json", {"state": "running", "target_items": 28,
                                           "completed_before": len(done), "pending": len(pending), "pid": os.getpid()})
    stopped = False
    for index, row in enumerate(pending, 1):
        if time.monotonic() >= deadline:
            stopped = True
            break
        item_started = time.perf_counter()
        plain = generate(row["plain_prompt"], "plain", tokenizer, model, digit_ids)
        step = generate(row["step_prompt"], "step", tokenizer, model, digit_ids)
        checks = step_checks(row, step)
        plain_correct = int(plain["answer"] == row["answer"])
        step_correct = int(step["answer"] == row["answer"])
        agree = int(plain["answer"] is not None and plain["answer"] == step["answer"])
        result = {"id": row["id"], "truth": row["answer"], "plain": plain, "step": step,
                  "step_checks": checks, "plain_correct": plain_correct,
                  "step_correct": step_correct, "answers_agree": agree,
                  "strict_eligible": int(plain_correct and step_correct and agree),
                  "elapsed_s": time.perf_counter() - item_started}
        append_fsync(results_path, result)
        print(f"DONE {len(done)+index}/28 id={row['id']} plain={plain['answer']} step={step['answer']}", flush=True)

    all_rows = [json.loads(line) for line in results_path.read_text().splitlines() if line]
    wall, cpu = time.monotonic() - started_wall, time.process_time() - started_cpu
    state = "stopped_timeout" if stopped else "completed"
    summary = summarize(all_rows, wall, cpu, state)
    write_summary(summary)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    atomic_json(OUT / "runtime_metrics.json", {
        "wall_seconds": wall, "cpu_seconds": cpu,
        "process_cpu_utilization_percent": 100 * cpu / wall if wall else 0,
        "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
        "max_rss_kib": usage.ru_maxrss, "torch_threads": torch.get_num_threads(),
    })
    atomic_json(OUT / "run_status.json", {"state": state, "target_items": 28,
                                           "saved_items": len(all_rows), "decision": summary["decision"],
                                           "pid": os.getpid()})
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 2 if stopped or summary["decision"] != "PREFLIGHT_PASS_MAY_REQUEST_FULL_COLLECTION" else 0


if __name__ == "__main__":
    raise SystemExit(main())
