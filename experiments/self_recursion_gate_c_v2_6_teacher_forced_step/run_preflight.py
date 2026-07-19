"""Direct digit-logit Gate C v2.6 preflight; no hidden-state access."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODEL_DIR = (ROOT.parent / "self_recursion_gate_a_v1" / "model_cache" /
             "models--Qwen--Qwen3.5-0.8B" / "snapshots" /
             "2fc06364715b967f1860aea9cf38778875588b17")
DEADLINE_SECONDS = 7.5 * 60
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


def score(prompt: str, tokenizer, model, digit_ids: dict[str, int]) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model(**inputs)
    logits = {digit: float(output.logits[0, -1, token_id]) for digit, token_id in digit_ids.items()}
    answer = int(max(logits, key=logits.get))
    return {"answer": answer, "digit_logits": logits}


def one_token(prompt: str, tokenizer, model) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    token_id = int(output[0, -1])
    return {"token_id": token_id, "text": tokenizer.decode([token_id])}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / "preflight_results.jsonl"
    if result_path.exists() and result_path.stat().st_size and not args.resume:
        raise SystemExit("existing results require explicit --resume")
    items = json.loads((ROOT / "preflight_items.json").read_text())
    if len(items) != 28 or Counter(row["answer"] for row in items) != Counter({i: 4 for i in range(7)}):
        raise RuntimeError("preflight is not 4/class")
    print("TARGET v2.6 preflight=28 classes=4 each", flush=True)
    started_wall, started_cpu = time.monotonic(), time.process_time()
    deadline = started_wall + DEADLINE_SECONDS
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenization = {digit: {"bare": tokenizer.encode(digit, add_special_tokens=False),
                            "space_prefixed": tokenizer.encode(" " + digit, add_special_tokens=False)}
                    for digit in DIGITS}
    digit_ids = {digit: value["bare"][0] for digit, value in tokenization.items() if len(value["bare"]) == 1}
    if len(digit_ids) != 7:
        raise RuntimeError("digits are not seven single tokens")

    audit_items = [sorted((row for row in items if row["answer"] == answer), key=lambda row: row["id"])[0]
                   for answer in range(7)]
    audit_rows = []
    for row in audit_items:
        modes = {}
        for mode in ("plain", "step"):
            prompt = row[f"{mode}_prompt"]
            scored = score(prompt, tokenizer, model, digit_ids)
            generated = one_token(prompt, tokenizer, model)
            modes[mode] = {**scored, "greedy_one_token": generated,
                           "matches": generated["token_id"] == digit_ids[str(scored["answer"])]}
        audit_rows.append({"id": row["id"], "truth_class": row["answer"], "modes": modes,
                           "passed": modes["plain"]["matches"] and modes["step"]["matches"]})
    audit = {"n": 7, "n_passed": sum(row["passed"] for row in audit_rows),
             "passed": all(row["passed"] for row in audit_rows),
             "digit_tokenization": tokenization, "digit_ids": digit_ids, "rows": audit_rows}
    atomic_json(OUT / "scoring_audit.json", audit)
    print(f"SCORING_AUDIT {audit['n_passed']}/7", flush=True)
    if not audit["passed"]:
        wall, cpu = time.monotonic() - started_wall, time.process_time() - started_cpu
        final = {"decision": "STOP_SCORING_AUDIT_FAILED", "wall_seconds": wall,
                 "cpu_seconds": cpu, "process_cpu_utilization_percent": 100 * cpu / wall}
        atomic_json(OUT / "run_status.json", final)
        atomic_json(OUT / "runtime_metrics.json", final)
        return 2

    saved = rows(result_path)
    done = {row["id"] for row in saved}
    timed_out = False
    for row in items:
        if row["id"] in done:
            continue
        if time.monotonic() >= deadline:
            timed_out = True
            break
        started = time.perf_counter()
        plain = score(row["plain_prompt"], tokenizer, model, digit_ids)
        step = score(row["step_prompt"], tokenizer, model, digit_ids)
        result = {"id": row["id"], "truth": row["answer"], "plain": plain, "step": step,
                  "plain_correct": int(plain["answer"] == row["answer"]),
                  "step_correct": int(step["answer"] == row["answer"]),
                  "both_correct": int(plain["answer"] == step["answer"] == row["answer"]),
                  "answers_agree": int(plain["answer"] == step["answer"]),
                  "elapsed_s": time.perf_counter() - started}
        append_fsync(result_path, result)
        done.add(row["id"])
        print(f"DONE {len(done)}/28 id={row['id']} plain={plain['answer']} step={step['answer']}", flush=True)

    saved = rows(result_path)
    by_class = {str(answer): {"plain": sum(row["plain_correct"] for row in saved if row["truth"] == answer),
                              "step": sum(row["step_correct"] for row in saved if row["truth"] == answer),
                              "both": sum(row["both_correct"] for row in saved if row["truth"] == answer)}
                for answer in range(7)}
    plain_correct = sum(row["plain_correct"] for row in saved)
    step_correct = sum(row["step_correct"] for row in saved)
    both = sum(row["both_correct"] for row in saved)
    gates = {
        "scoring_audit_7": True,
        "plain_ge_14": len(saved) == 28 and plain_correct >= 14,
        "plain_each_class_ge_1": all(value["plain"] >= 1 for value in by_class.values()),
        "step_ge_23": len(saved) == 28 and step_correct >= 23,
        "step_each_class_ge_2": all(value["step"] >= 2 for value in by_class.values()),
        "step_ge_plain": step_correct >= plain_correct,
        "both_ge_14": len(saved) == 28 and both >= 14,
    }
    passed = not timed_out and all(gates.values())
    wall, cpu = time.monotonic() - started_wall, time.process_time() - started_cpu
    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary = {"n": len(saved), "plain_correct": plain_correct, "step_correct": step_correct,
               "both_correct": both, "answers_agree": sum(row["answers_agree"] for row in saved),
               "by_class": by_class, "gates": gates,
               "decision": "PREFLIGHT_PASS_MAY_REQUEST_FULL_COLLECTION" if passed else
                           ("STOP_RUNTIME_LIMIT" if timed_out else "STOP_PREFLIGHT_NOT_MET"),
               "wall_seconds": wall, "cpu_seconds": cpu,
               "process_cpu_utilization_percent": 100 * cpu / wall if wall else 0,
               "max_rss_kib": usage.ru_maxrss, "hidden_states_or_translator_used": False}
    atomic_json(OUT / "preflight_summary.json", summary)
    atomic_json(OUT / "runtime_metrics.json", summary)
    atomic_json(OUT / "run_status.json", summary)
    lines = ["# Gate C v2.6 Teacher-Forced Step Preflight", "",
             f"- scoring audit: {audit['n_passed']}/7",
             f"- Plain correct: {plain_correct}/28", f"- Step correct: {step_correct}/28",
             f"- Both correct: {both}/28", f"- Answers agree: {summary['answers_agree']}/28",
             f"- Class results: `{by_class}`", f"- Gates: `{gates}`",
             f"- Runtime: {wall:.1f}s", f"- CPU utilization: {summary['process_cpu_utilization_percent']:.1f}%", "",
             f"Decision: **{summary['decision']}**", "",
             "No hidden states, hooks, activation collection, Translator, training, or automatic next stage was run."]
    (OUT / "preflight_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

