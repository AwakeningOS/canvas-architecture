"""Mechanical leakage audit for coordinate_required_canvas_v1.

Adapted from causal_site_canvas_probe_v1/audits/run_stage_a_leakage_audit.py.
This script writes only under audits/leakage_audit_outputs/. It does not
mutate any existing result, canvas, or response file, and it does not rerun
VLM/subagent evaluators.
"""

from __future__ import annotations

import json
import re
import hashlib
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "leakage_audit_outputs"

# Files/dirs actually shown to the evaluator (image + question only).
EVALUATOR_FACING = [
    "vlm_inputs_png/vlm_manifest.json",
    "vlm_responses/eval_batch_1.json",
    "vlm_responses/eval_batch_2.json",
    "vlm_responses/eval_batch_3.json",
]
# Audit-only artifacts that legitimately contain condition names/answers.
AUDIT_ONLY_DIRS = ["canvases", "controls", "results", "tasks"]
PNG_DIR = "vlm_inputs_png"

CONDITION_TERMS = [
    "core", "coordinate_shuffle", "mirror_x_meaning_change", "mirror_x_meaning_preserve",
    "rotate_90_meaning_change", "rotate_90_meaning_preserve", "color_shuffle", "qonly",
]
ANSWER_TERMS = ["YES", "NO", "RED", "BLUE", "GREEN", "GOLD"]
TASK_ID_RE = re.compile(r"\bT\d{2}\b")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def snapshot_hashes() -> dict:
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and "audits" not in path.relative_to(ROOT).parts and "__pycache__" not in path.parts:
            files[str(path.relative_to(ROOT))] = sha256(path)
    data = {"n_files": len(files), "files": files}
    (OUT / "hash_manifest.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def png_filename_check() -> dict:
    """VLM-facing PNGs must be hash-named with no condition/answer/task-id leakage."""
    findings = {}
    d = ROOT / PNG_DIR
    for path in sorted(d.glob("*.png")):
        stem = path.stem
        hits = [t for t in CONDITION_TERMS + ANSWER_TERMS if t.lower() in stem.lower()]
        if TASK_ID_RE.search(stem):
            hits.append("task_id_in_filename")
        if not re.fullmatch(r"[0-9a-f]{16}", stem):
            hits.append("non_hash_filename")
        if hits:
            findings[str(path.relative_to(ROOT))] = hits
    (OUT / "png_filename_check.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def evaluator_facing_field_leakage() -> dict:
    """Parse the exact JSON objects shown to the evaluator and check every field."""
    findings = {}
    allowed_keys = {"png", "question", "allowed_answers"}
    for rel in EVALUATOR_FACING:
        path = ROOT / rel
        if not path.exists():
            continue
        data = load_json(path)
        rows = data if isinstance(data, list) else list(data.values())
        row_findings = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            extra_keys = sorted(set(row.keys()) - allowed_keys)
            raw = json.dumps(row, ensure_ascii=False)
            cond_hits = [t for t in CONDITION_TERMS if t.lower() in raw.lower()]
            task_id_hits = TASK_ID_RE.findall(raw)
            png_val = row.get("png", "")
            path_like = bool(png_val) and ("/" in str(png_val) or "\\" in str(png_val))
            if extra_keys or cond_hits or task_id_hits or path_like:
                row_findings.append({
                    "png": row.get("png"),
                    "extra_keys": extra_keys,
                    "condition_term_hits": cond_hits,
                    "task_id_hits": task_id_hits,
                    "path_like_png_field": path_like,
                })
        if row_findings:
            findings[rel] = row_findings
    (OUT / "evaluator_facing_field_leakage.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def path_and_text_leakage() -> dict:
    hits = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if "audits" in path.relative_to(ROOT).parts or "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(ROOT))
        # Only audit-only dirs are expected to carry condition/answer terms; still record for completeness.
        path_hits = [t for t in CONDITION_TERMS + ANSWER_TERMS if t.lower() in rel.lower()]
        text_hits = []
        if path.suffix.lower() in {".svg", ".html", ".md", ".json", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            text_hits = [t for t in CONDITION_TERMS + ANSWER_TERMS if re.search(re.escape(t), text, re.IGNORECASE)]
        is_evaluator_facing = rel in EVALUATOR_FACING or rel.startswith(f"{PNG_DIR}/")
        # Condition-name hits are the real risk; answer-vocabulary hits (e.g. YES/NO/RED)
        # are expected in evaluator-facing files because they list the allowed answer set.
        condition_text_hits = [t for t in text_hits if t in CONDITION_TERMS]
        answer_vocab_hits = [t for t in text_hits if t in ANSWER_TERMS]
        if is_evaluator_facing and (path_hits or condition_text_hits):
            hits[rel] = {
                "path_hits": path_hits,
                "condition_text_hits": condition_text_hits,
                "answer_vocab_hits_expected": answer_vocab_hits,
                "evaluator_facing": True,
            }
    (OUT / "path_and_text_leakage.json").write_text(json.dumps(hits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return hits


def svg_salience_stats() -> dict:
    """Audit-only canvases/ should never be sent to the VLM; confirm content anyway."""
    stats = {}
    for path in sorted((ROOT / "canvases").glob("*.svg")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = str(path.relative_to(ROOT))
        stats[rel] = {
            "text_elements": len(re.findall(r"<text\b", text)),
            "contains_condition_words": bool(re.search("|".join(CONDITION_TERMS), text, re.I)),
        }
    (OUT / "svg_salience_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def candidate_bias() -> dict:
    path = ROOT / "tasks" / "tasks.json"
    tasks = load_json(path)
    answers = Counter(t.get("answer") for t in tasks)
    families = Counter(t.get("family") for t in tasks)
    data = {"answer_counts": dict(answers), "family_counts": dict(families), "n_tasks": len(tasks)}
    (OUT / "candidate_bias.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def preregistration_completeness_check() -> dict:
    """Cross-check pre-registered conditions/success-signals against what was actually reported."""
    proto_path = ROOT / "results" / "pre_registered_protocol.md"
    report_path = ROOT / "results" / "evaluation_report.md"
    proto_text = proto_path.read_text(encoding="utf-8") if proto_path.exists() else ""
    report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    preregistered_conditions = re.findall(r"^- `(\w+)`:", proto_text, re.MULTILINE)
    reported_conditions = set(re.findall(r"\b(" + "|".join(CONDITION_TERMS) + r")\b", report_text))
    missing = [c for c in preregistered_conditions if c not in reported_conditions]
    qonly_success_criterion_present = "QONLY is near chance" in proto_text or "QONLY is near chance for each answer type" in proto_text
    qonly_reported = "qonly" in report_text.lower()
    data = {
        "preregistered_conditions": preregistered_conditions,
        "reported_conditions": sorted(reported_conditions),
        "missing_from_report": missing,
        "qonly_success_criterion_was_preregistered": qonly_success_criterion_present,
        "qonly_actually_reported": qonly_reported,
    }
    (OUT / "preregistration_completeness_check.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def response_prior_audit() -> dict:
    findings = {}
    for rel in ["vlm_responses/eval_batch_1_responses.jsonl", "vlm_responses/eval_batch_2_responses.jsonl", "vlm_responses/eval_batch_3_responses.jsonl"]:
        path = ROOT / rel
        if not path.exists():
            continue
        flagged = []
        cond_mentions = []
        # Deliberately excludes bare "prior" since this experiment's temporal task family
        # legitimately describes "prior position" (a rendered trailing marker), not a guess.
        chance_admission_re = re.compile(
            r"\btie[- ]?break|\bby chance\b|\bguess(ing)?\b|\bdefault answer\b|\bno (visual )?evidence\b|\brandom(ly)? (chose|choosing|choice)\b",
            re.I,
        )
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = line
            if chance_admission_re.search(raw):
                flagged.append(raw[:200])
            hits = [t for t in CONDITION_TERMS if t.lower() in raw.lower()]
            if hits:
                cond_mentions.append({"line": raw[:200], "terms": hits})
        findings[rel] = {"tie_or_chance_mentions": flagged, "condition_term_mentions_in_response": cond_mentions}
    (OUT / "response_prior_audit.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def summarize(all_findings: dict) -> None:
    png = all_findings["png_filename_check"]
    field_leak = all_findings["evaluator_facing_field_leakage"]
    leak = all_findings["path_and_text_leakage"]
    prior = all_findings["response_prior_audit"]
    bias = all_findings["candidate_bias"]
    n_mentions = sum(len(v["condition_term_mentions_in_response"]) + len(v["tie_or_chance_mentions"]) for v in prior.values())
    preg = all_findings["preregistration_completeness_check"]
    n_tasks = bias["n_tasks"]
    max_answer_share = max(bias["answer_counts"].values()) / n_tasks if n_tasks else 0
    summary = [
        "# Coordinate-Required Canvas v1 Leakage Audit",
        "",
        "Status: mechanical audit completed. This does not rerun VLM/subagent evaluators.",
        "",
        "## Main Findings",
        "",
        f"- PNG filename check: {len(png)}/{sum(1 for _ in (ROOT/PNG_DIR).glob('*.png'))} evaluator-facing PNGs have suspicious (non-hash or condition/task-id-bearing) filenames.",
        f"- Evaluator-facing field leakage: {len(field_leak)} evaluator-facing files contain unexpected fields, condition terms, task IDs, or path-like png values.",
        f"- Path/text leakage restricted to evaluator-facing scope: {len(leak)} hits (audit-only dirs like canvases/controls/results are expected to contain condition names and are excluded from this count).",
        f"- Response prior audit: {n_mentions} response lines mention tie/chance/guess/default/prior or a condition term.",
        f"- Answer distribution across {n_tasks} tasks: {bias['answer_counts']} (most common answer covers {max_answer_share:.0%} of tasks).",
        f"- Pre-registration completeness: QONLY-near-chance was a pre-registered success criterion ({preg['qonly_success_criterion_was_preregistered']}), but QONLY is {'' if preg['qonly_actually_reported'] else 'NOT '}reported in evaluation_report.md. Conditions missing from the report: {preg['missing_from_report']}.",
        "",
        "## Verdict",
        "",
    ]
    if preg["missing_from_report"]:
        summary.append(
            "**Pre-registration gap found.** `qonly` was defined as a required success-signal condition "
            "(\"QONLY is near chance for each answer type\") in `results/pre_registered_protocol.md`, and "
            f"per-task QONLY control files exist under `controls/`, but `results/evaluation_report.md` reports "
            f"no QONLY row. With the answer distribution skewed toward `{max(bias['answer_counts'], key=bias['answer_counts'].get)}` "
            f"({max_answer_share:.0%} of tasks), a QONLY evaluator that defaults to the majority answer could score "
            f"near {max_answer_share:.0%} by chance alone. The existing 1.00 transformed-answer accuracy claim should "
            "be treated as incomplete until QONLY is actually scored against this skew."
        )
    if png or field_leak or leak or n_mentions:
        summary.append(
            "At least one leakage risk was found. Treat the existing evaluation_report.md positive "
            "result (transformed-answer accuracy 1.00 across core/shuffle/rotate/mirror) as exploratory "
            "until the flagged items above are resolved or shown not to have reached the evaluator."
        )
    else:
        summary.append(
            "No path/filename/field-level leakage was found in the evaluator-facing artifacts "
            "(vlm_inputs_png/vlm_manifest.json, eval_batch_*.json, PNG filenames). This does not "
            "prove the evaluator process itself was blind (e.g. prompt text shown outside these "
            "files is not covered here); it only clears the static artifacts."
        )
    summary.extend([
        "",
        "## Files",
        "",
        "- `hash_manifest.json`",
        "- `png_filename_check.json`",
        "- `evaluator_facing_field_leakage.json`",
        "- `path_and_text_leakage.json`",
        "- `svg_salience_stats.json`",
        "- `candidate_bias.json`",
        "- `response_prior_audit.json`",
        "- `preregistration_completeness_check.json`",
    ])
    (OUT / "audit_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    findings = {
        "hashes": snapshot_hashes(),
        "png_filename_check": png_filename_check(),
        "evaluator_facing_field_leakage": evaluator_facing_field_leakage(),
        "path_and_text_leakage": path_and_text_leakage(),
        "svg_salience_stats": svg_salience_stats(),
        "candidate_bias": candidate_bias(),
        "response_prior_audit": response_prior_audit(),
        "preregistration_completeness_check": preregistration_completeness_check(),
    }
    summarize(findings)
    print(json.dumps({k: (v.get("n_files") if isinstance(v, dict) and "n_files" in v else len(v)) for k, v in findings.items()}, indent=2))


if __name__ == "__main__":
    main()
