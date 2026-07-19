"""Pure v2.7 scoring and Gate 0 aggregation."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def classify_greedy_token(token_text: str) -> dict[str, Any]:
    normalized = token_text.strip()
    if re.fullmatch(r"[0-6]", normalized):
        return {"normalized": normalized, "in_range": True,
                "answer": int(normalized), "error_kind": None}
    if normalized == "":
        kind = "blank_or_whitespace"
    elif re.fullmatch(r"-?\d+", normalized):
        kind = "numeric_out_of_range"
    else:
        kind = "non_numeric"
    return {"normalized": normalized, "in_range": False,
            "answer": None, "error_kind": kind}


def restricted_argmax(logits: dict[str, float]) -> int:
    if set(logits) != {str(value) for value in range(7)}:
        raise ValueError("candidate logits must contain exactly digits 0..6")
    return int(max(logits, key=logits.get))


def score_record(raw: dict[str, Any], truth: int) -> dict[str, Any]:
    primary = classify_greedy_token(raw["greedy_token_text"])
    diagnostic = restricted_argmax(raw["candidate_digit_logits"])
    return {
        "greedy_token_id": raw["greedy_token_id"],
        "greedy_token_text": raw["greedy_token_text"],
        "primary": primary,
        "primary_correct": int(primary["in_range"] and primary["answer"] == truth),
        "restricted_candidate_argmax": diagnostic,
        "restricted_correct": int(diagnostic == truth),
        "primary_matches_restricted": bool(primary["in_range"] and primary["answer"] == diagnostic),
        "candidate_digit_logits": raw["candidate_digit_logits"],
        "latency_seconds": raw["latency_seconds"],
        "input_repetition": bool(raw.get("input_repetition", False)),
        "token_pieces": raw.get("token_pieces", []),
        "diagnostic": raw.get("diagnostic", {}),
    }


def aggregate(rows: list[dict[str, Any]], thresholds: dict[str, int | None]) -> dict[str, Any]:
    modes = {}
    for mode in ("plain", "step"):
        correct = sum(row[mode]["primary_correct"] for row in rows)
        out = sum(not row[mode]["primary"]["in_range"] for row in rows)
        repeat = sum(row[mode]["input_repetition"] for row in rows)
        by_class = {str(answer): {
            "n": sum(row["truth"] == answer for row in rows),
            "correct": sum(row["truth"] == answer and row[mode]["primary_correct"] for row in rows),
            "out_of_range": sum(row["truth"] == answer and not row[mode]["primary"]["in_range"] for row in rows),
        } for answer in range(7)}
        modes[mode] = {"correct": correct, "accuracy": correct / len(rows) if rows else 0,
                       "out_of_range": out, "out_of_range_rate": out / len(rows) if rows else 0,
                       "input_repetition": repeat, "input_repetition_rate": repeat / len(rows) if rows else 0,
                       "by_class": by_class}
    both = sum(row["plain"]["primary_correct"] and row["step"]["primary_correct"] for row in rows)
    total_latency = sum(row[m]["latency_seconds"] for row in rows for m in ("plain", "step"))
    criteria_present = all(thresholds.get(key) is not None for key in
                           ("gate0_plain_min_correct", "gate0_step_min_correct", "gate0_each_class_min_correct"))
    gate_pass = None
    if criteria_present and len(rows) == 28:
        gate_pass = (modes["plain"]["correct"] >= thresholds["gate0_plain_min_correct"] and
                     modes["step"]["correct"] >= thresholds["gate0_step_min_correct"] and
                     all(v["correct"] >= thresholds["gate0_each_class_min_correct"]
                         for mode in modes.values() for v in mode["by_class"].values()))
    return {"n": len(rows), "modes": modes, "both_correct": both,
            "total_adapter_latency_seconds": total_latency,
            "items_per_second": (2 * len(rows) / total_latency) if total_latency else None,
            "thresholds": thresholds, "gate0_pass": gate_pass,
            "decision": ("GATE0_PASS_AWAIT_EXPLICIT_GATE_A_GO" if gate_pass is True else
                         "STOP_GATE0_NOT_MET" if gate_pass is False else
                         "GATE0_REQUIRES_EXPLICIT_CRITERIA")}


def load_result_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    parsed = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise RuntimeError(f"corrupt JSONL at {path}:{line_number}") from error
    return parsed
