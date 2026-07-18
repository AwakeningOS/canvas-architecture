"""Score object persistence VLM responses."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def norm(v: str) -> str:
    v = str(v).strip().upper()
    aliases = {"色": "COLOR", "位置": "POSITION", "大きさ": "SIZE", "はい": "YES", "いいえ": "NO"}
    return aliases.get(v, v)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 score_vlm_responses.py responses.jsonl")
    key = {v["png"]: v for v in json.loads((ROOT / "results" / "answer_key.json").read_text(encoding="utf-8")).values()}
    rows = []
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = key[r["png"]]
        ans = norm(r.get("answer", ""))
        rows.append({
            "png": r["png"],
            "task_id": k["task_id"],
            "family": k["family"],
            "condition": k["condition"],
            "answer": ans,
            "expected": k["answer"],
            "expected_original": k.get("original_answer", k["answer"]),
            "correct_transformed": int(ans == k["answer"]),
            "matched_original_answer": int(ans == k.get("original_answer", k["answer"])),
            "confidence": r.get("confidence", ""),
            "used_visual_evidence": r.get("used_visual_evidence", ""),
        })
    out = ROOT / "results" / "vlm_scores.csv"
    if rows:
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for cond in sorted({r["condition"] for r in rows}):
        vals = [r for r in rows if r["condition"] == cond]
        summary[cond] = {
            "n": len(vals),
            "transformed_answer_accuracy": sum(r["correct_transformed"] for r in vals) / len(vals),
            "original_answer_match": sum(r["matched_original_answer"] for r in vals) / len(vals),
        }
    for fam in sorted({r["family"] for r in rows}):
        vals = [r for r in rows if r["family"] == fam and r["condition"] == "core"]
        if vals:
            summary[f"core_family/{fam}"] = {
                "n": len(vals),
                "transformed_answer_accuracy": sum(r["correct_transformed"] for r in vals) / len(vals),
            }
    (ROOT / "results" / "vlm_score_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
