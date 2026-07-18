"""Score VLM responses for coordinate-required Canvas v1.

Input JSONL rows:
  {"png": "...png", "answer": "YES", "confidence": 0.8, "used_visual_evidence": "..."}
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ANSWER_KEY = ROOT / "results" / "answer_key.json"
OUT_CSV = ROOT / "results" / "vlm_scores.csv"
OUT_SUMMARY = ROOT / "results" / "vlm_score_summary.json"


def norm_answer(value: str) -> str:
    value = str(value).strip().upper()
    aliases = {
        "赤": "RED",
        "青": "BLUE",
        "緑": "GREEN",
        "黄": "GOLD",
        "黄色": "GOLD",
        "はい": "YES",
        "いいえ": "NO",
    }
    return aliases.get(value, value)


def load_key() -> dict:
    key = json.loads(ANSWER_KEY.read_text(encoding="utf-8"))
    return {v["png"]: v for v in key.values()}


def score(responses_path: Path) -> tuple[list[dict], dict]:
    key_by_png = load_key()
    rows = []
    for line_no, line in enumerate(responses_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        response = json.loads(line)
        png = response["png"]
        if png not in key_by_png:
            raise KeyError(f"unknown png at line {line_no}: {png}")
        key = key_by_png[png]
        answer = norm_answer(response.get("answer", ""))
        transformed = key["transformed_answer"]
        original = key["original_answer"]
        row = {
            "png": png,
            "task_id": key["task_id"],
            "family": key["family"],
            "condition": key["condition"],
            "scoring_mode": key["scoring_mode"],
            "answer": answer,
            "original_answer": original,
            "transformed_answer": transformed,
            "answer_changed": key["answer_changed"],
            "correct_transformed": int(answer == transformed),
            "matches_original": int(answer == original),
            "changed_when_should": int((not key["answer_changed"]) or (answer != original)),
            "confidence": response.get("confidence", ""),
            "used_visual_evidence": response.get("used_visual_evidence", ""),
        }
        rows.append(row)
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["scoring_mode"], row["condition"]), []).append(row)
    summary = {}
    for (mode, condition), vals in sorted(groups.items()):
        changed_subset = [v for v in vals if v["answer_changed"]]
        summary[f"{mode}/{condition}"] = {
            "n": len(vals),
            "transformed_accuracy": sum(v["correct_transformed"] for v in vals) / len(vals),
            "original_match_rate": sum(v["matches_original"] for v in vals) / len(vals),
            "changed_subset_n": len(changed_subset),
            "changed_subset_transformed_accuracy": (
                sum(v["correct_transformed"] for v in changed_subset) / len(changed_subset) if changed_subset else None
            ),
            "changed_subset_left_original_rate": (
                sum(v["changed_when_should"] for v in changed_subset) / len(changed_subset) if changed_subset else None
            ),
        }
    return rows, summary


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 score_vlm_responses.py RESPONSES.jsonl")
    rows, summary = score(Path(sys.argv[1]))
    if rows:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
