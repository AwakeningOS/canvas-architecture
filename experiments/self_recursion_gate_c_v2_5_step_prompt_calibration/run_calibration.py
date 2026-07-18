"""Sequential A/B/C step-prompt calibration with per-item fsync saves."""
from __future__ import annotations

import argparse
import json
import os
import re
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
MAX_TOKENS = 192
DEADLINE_SECONDS = 11.5 * 60
CANDIDATES = ("A", "B", "C")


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


def operation_text(operations: list[int]) -> str:
    return ", then ".join(f"{value:+d}" for value in operations)


def full_example(example: dict) -> str:
    start, operations = example["start"], example["operations"]
    values, current = [], start
    for operation in operations:
        current += operation
        values.append(current)
    parts = [f"Trace: start {start}"]
    for index, value in enumerate(values, 1):
        parts.append(f"after operation {index}: {value}")
    parts.append(f"Final answer: {current}")
    return (f"Start at {start}. Apply {operation_text(operations)}.\n" + ", ".join(parts))


def target(row: dict) -> str:
    return (f"Start at {row['start']}. Apply {operation_text(row['operations'])}.\n"
            f"Trace: start {row['start']}, after operation 1:")


def prompt(candidate: str, row: dict, examples: list[dict]) -> str:
    prefix = ""
    if candidate in ("A", "C"):
        prefix = "\n\n".join(full_example(example) for example in examples) + "\n\n"
    if candidate == "C":
        prefix += "Complete the trace below. Do not repeat the problem.\n"
    return prefix + target(row)


def parse_output(row: dict, generated_text: str, n_tokens: int, eos_reached: bool,
                 input_prompt: str) -> dict:
    full = target(row) + generated_text
    operation1 = re.search(r"after operation 1:\s*(-?\d+)", full, re.I)
    operation2 = re.search(r"after operation 2:\s*(-?\d+)", full, re.I)
    finals = re.findall(r"Final answer:\s*(-?\d+)", full, re.I)
    final = int(finals[-1]) if len(finals) == 1 else None
    trace_compliant = bool(operation1 and operation2 and len(finals) == 1)
    consistent = bool(operation2 and final is not None and int(operation2.group(1)) == final)
    significant_input_lines = [line for line in input_prompt.splitlines()
                               if line.startswith(("Start at ", "Trace: start ",
                                                   "Complete the trace"))]
    repeated = any(line in generated_text for line in significant_input_lines)
    return {
        "answer": final, "answer_extractable": final is not None,
        "trace_compliant": trace_compliant,
        "intermediate_final_consistent": consistent,
        "input_repetition": repeated,
        "token_cap_reached": n_tokens >= MAX_TOKENS and not eos_reached,
        "generated_tokens": n_tokens,
    }


def evaluate(rows: list[dict]) -> dict:
    by_class = {str(answer): sum(row["correct"] for row in rows if row["truth"] == answer)
                for answer in range(7)}
    totals = {
        "answer_extracted": sum(row["parsed"]["answer_extractable"] for row in rows),
        "correct": sum(row["correct"] for row in rows),
        "trace_compliant": sum(row["parsed"]["trace_compliant"] for row in rows),
        "input_repetition": sum(row["parsed"]["input_repetition"] for row in rows),
        "token_cap_reached": sum(row["parsed"]["token_cap_reached"] for row in rows),
        "intermediate_final_consistent": sum(row["parsed"]["intermediate_final_consistent"] for row in rows),
    }
    gates = {
        "extraction_14": totals["answer_extracted"] == 14,
        "repetition_0": totals["input_repetition"] == 0,
        "token_cap_0": totals["token_cap_reached"] == 0,
        "correct_ge_11": totals["correct"] >= 11,
        "each_class_ge_1": all(value >= 1 for value in by_class.values()),
        "trace_ge_13": totals["trace_compliant"] >= 13,
        "consistency_ge_13": totals["intermediate_final_consistent"] >= 13,
    }
    return {"n": len(rows), "totals": totals, "correct_by_class": by_class,
            "gates": gates, "passed": len(rows) == 14 and all(gates.values())}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads((ROOT / "calibration_items.json").read_text())
    examples = json.loads((ROOT / "fewshot_examples.json").read_text())
    if len(items) != 14 or Counter(row["answer"] for row in items) != Counter({i: 2 for i in range(7)}):
        raise RuntimeError("calibration set is not frozen 2/class")
    existing = [path for path in (OUT / f"candidate_{name.lower()}_results.jsonl" for name in CANDIDATES)
                if path.exists() and path.stat().st_size]
    if existing and not args.resume:
        raise SystemExit("existing results require explicit --resume")

    started_wall, started_cpu = time.monotonic(), time.process_time()
    deadline = started_wall + DEADLINE_SECONDS
    print("TARGET calibration=14 classes=2 each candidates=A->B->C", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    executed, adopted, decision = [], None, "STOP_NO_PROMPT_PASSED"
    timed_out = False
    for candidate in CANDIDATES:
        result_path = OUT / f"candidate_{candidate.lower()}_results.jsonl"
        saved = read_rows(result_path)
        completed = {row["id"] for row in saved}
        for row in items:
            if row["id"] in completed:
                continue
            if time.monotonic() >= deadline:
                timed_out = True
                break
            text = prompt(candidate, row, examples)
            inputs = tokenizer(text, return_tensors="pt")
            item_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            generated_ids = output[0, inputs["input_ids"].shape[1]:].tolist()
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            eos_reached = tokenizer.eos_token_id in generated_ids
            parsed = parse_output(row, generated_text, len(generated_ids), eos_reached, text)
            result = {"id": row["id"], "candidate": candidate, "truth": row["answer"],
                      "generated_text": generated_text, "parsed": parsed,
                      "correct": int(parsed["answer"] == row["answer"]),
                      "elapsed_s": time.perf_counter() - item_started}
            append_fsync(result_path, result)
            print(f"DONE candidate={candidate} {len(completed)+1}/14 id={row['id']} answer={parsed['answer']}", flush=True)
            completed.add(row["id"])
        saved = read_rows(result_path)
        report = evaluate(saved)
        report["candidate"] = candidate
        atomic_json(OUT / f"candidate_{candidate.lower()}_summary.json", report)
        executed.append(candidate)
        print(f"CANDIDATE {candidate} passed={report['passed']} totals={report['totals']}", flush=True)
        if timed_out:
            decision = "STOP_RUNTIME_LIMIT"
            break
        if report["passed"]:
            adopted = candidate
            decision = f"PROMPT_{candidate}_PASS_FREEZE_FORMAT"
            break

    wall, cpu = time.monotonic() - started_wall, time.process_time() - started_cpu
    usage = resource.getrusage(resource.RUSAGE_SELF)
    final = {"executed_candidates": executed, "adopted_format": adopted,
             "decision": decision, "wall_seconds": wall, "cpu_seconds": cpu,
             "process_cpu_utilization_percent": 100 * cpu / wall if wall else 0,
             "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
             "max_rss_kib": usage.ru_maxrss, "formal_preflight_run": False,
             "hidden_states_or_translator_used": False}
    atomic_json(OUT / "runtime_metrics.json", final)
    atomic_json(OUT / "run_status.json", final)
    lines = ["# Gate C v2.5 Step Prompt Calibration", "",
             f"- executed candidates: {executed}", f"- adopted format: {adopted}",
             f"- runtime: {wall:.1f}s", f"- process CPU utilization: {final['process_cpu_utilization_percent']:.1f}%",
             f"- decision: **{decision}**", "",
             "No formal Preflight, activation collection, Translator, or training was run."]
    (OUT / "calibration_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(final, sort_keys=True), flush=True)
    return 0 if adopted else 2


if __name__ == "__main__":
    raise SystemExit(main())
