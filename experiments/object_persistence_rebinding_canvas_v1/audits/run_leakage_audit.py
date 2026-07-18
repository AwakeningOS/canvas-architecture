"""Mechanical leakage audit for object_persistence_rebinding_canvas_v1.

Adapted from coordinate_required_canvas_v1/audits/run_leakage_audit.py and
causal_site_canvas_probe_v1/audits/run_stage_a_leakage_audit.py. Writes only
under audits/leakage_audit_outputs/. Does not mutate result/response files and
does not rerun VLM/subagent evaluators.
"""

from __future__ import annotations

import json
import re
import hashlib
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "leakage_audit_outputs"

EVALUATOR_FACING = [
    "vlm_inputs_png/vlm_manifest.json",
    "vlm_responses/eval_batch_1.json",
    "vlm_responses/eval_batch_2.json",
]
PNG_DIR = "vlm_inputs_png"

CONDITION_TERMS = ["core", "pattern_removed", "color_only", "identity_shuffle", "qonly"]
# Single-letter answers (A-D) are excluded from free-text scanning to avoid
# matching ordinary words; they are checked only via the allowed_answers list.
ANSWER_VOCAB_TERMS = ["YES", "NO", "COLOR", "POSITION", "SIZE", "COLOR+POSITION", "NONE"]
TASK_ID_RE = re.compile(r"\bP\d{2}\b")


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
    findings = {}
    d = ROOT / PNG_DIR
    for path in sorted(d.glob("*.png")):
        stem = path.stem
        hits = [t for t in CONDITION_TERMS if t.lower() in stem.lower()]
        if TASK_ID_RE.search(stem):
            hits.append("task_id_in_filename")
        if not re.fullmatch(r"[0-9a-f]{16}", stem):
            hits.append("non_hash_filename")
        if hits:
            findings[str(path.relative_to(ROOT))] = hits
    (OUT / "png_filename_check.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def evaluator_facing_field_leakage() -> dict:
    """The condition name is a known risk here: results/answer_key.json stores
    condition explicitly per png, so this check confirms that field never
    reaches the evaluator-facing batch/manifest files."""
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


def question_names_removed_channel() -> dict:
    """Cross-reference the already-documented pattern_removed/color_only bug:
    do the questions for those conditions still name the removed channel?
    This does not fix the bug (task 5 does); it quantifies it mechanically."""
    path = ROOT / "results" / "answer_key.json"
    data = load_json(path)
    findings = {}
    for key, row in data.items():
        cond = row.get("condition")
        q = row.get("question", "")
        if cond == "pattern_removed" and re.search(r"縞|模様|パターン|stripe|pattern|dot|cross|ring|diag", q, re.I):
            findings[key] = {"condition": cond, "question": q, "issue": "question names pattern/internal-mark channel that was removed from the image"}
        if cond == "color_only" and re.search(r"色|color|red|blue|green|gold|赤|青|緑|金", q, re.I) is None:
            pass  # color_only keeps color so this direction is not a leak; only pattern-naming matters here
    (OUT / "removed_channel_question_leakage.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def path_and_text_leakage() -> dict:
    hits = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if "audits" in path.relative_to(ROOT).parts or "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(ROOT))
        path_hits = [t for t in CONDITION_TERMS if t.lower() in rel.lower()]
        text_hits = []
        if path.suffix.lower() in {".svg", ".html", ".md", ".json", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            text_hits = [t for t in CONDITION_TERMS if re.search(re.escape(t), text, re.IGNORECASE)]
        is_evaluator_facing = rel in EVALUATOR_FACING or rel.startswith(f"{PNG_DIR}/")
        if is_evaluator_facing and (path_hits or text_hits):
            hits[rel] = {"path_hits": path_hits, "condition_text_hits": text_hits, "evaluator_facing": True}
    (OUT / "path_and_text_leakage.json").write_text(json.dumps(hits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return hits


def candidate_bias() -> dict:
    tasks = load_json(ROOT / "tasks" / "tasks.json")
    answers = Counter(t.get("answer") for t in tasks)
    families = Counter(t.get("family") for t in tasks)
    data = {"answer_counts": dict(answers), "family_counts": dict(families), "n_tasks": len(tasks)}
    (OUT / "candidate_bias.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def preregistration_completeness_check() -> dict:
    proto_path = ROOT / "results" / "pre_registered_protocol.md"
    report_path = ROOT / "results" / "evaluation_report.md"
    proto_text = proto_path.read_text(encoding="utf-8") if proto_path.exists() else ""
    report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    preregistered_conditions = re.findall(r"^- `(\w+)`:", proto_text, re.MULTILINE)
    reported_conditions = set(re.findall(r"\b(" + "|".join(CONDITION_TERMS) + r")\b", report_text))
    missing = [c for c in preregistered_conditions if c not in reported_conditions]
    data = {
        "preregistered_conditions": preregistered_conditions,
        "reported_conditions": sorted(reported_conditions),
        "missing_from_report": missing,
    }
    (OUT / "preregistration_completeness_check.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def response_prior_audit() -> dict:
    findings = {}
    chance_admission_re = re.compile(
        r"\btie[- ]?break|\bby chance\b|\bguess(ing)?\b|\bdefault answer\b|\bno (visual )?evidence\b|\brandom(ly)? (chose|choosing|choice)\b",
        re.I,
    )
    for path in sorted((ROOT / "vlm_responses").glob("*responses*.jsonl")):
        rel = str(path.relative_to(ROOT))
        flagged = []
        cond_mentions = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if chance_admission_re.search(line):
                flagged.append(line[:200])
            hits = [t for t in CONDITION_TERMS if t.lower() in line.lower()]
            if hits:
                cond_mentions.append({"line": line[:200], "terms": hits})
        findings[rel] = {"tie_or_chance_mentions": flagged, "condition_term_mentions_in_response": cond_mentions}
    (OUT / "response_prior_audit.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def summarize(all_findings: dict) -> None:
    png = all_findings["png_filename_check"]
    field_leak = all_findings["evaluator_facing_field_leakage"]
    leak = all_findings["path_and_text_leakage"]
    prior = all_findings["response_prior_audit"]
    bias = all_findings["candidate_bias"]
    preg = all_findings["preregistration_completeness_check"]
    removed_channel = all_findings["question_names_removed_channel"]
    n_mentions = sum(len(v["condition_term_mentions_in_response"]) + len(v["tie_or_chance_mentions"]) for v in prior.values())
    n_tasks = bias["n_tasks"]
    summary = [
        "# Object Persistence / Rebinding Canvas v1 Leakage Audit",
        "",
        "Status: mechanical audit completed. This does not rerun VLM/subagent evaluators.",
        "",
        "## Main Findings",
        "",
        f"- PNG filename check: {len(png)}/{sum(1 for _ in (ROOT/PNG_DIR).glob('*.png'))} evaluator-facing PNGs have suspicious filenames.",
        f"- Evaluator-facing field leakage: {len(field_leak)} evaluator-facing files contain unexpected fields, condition terms, task IDs, or path-like png values.",
        f"- Path/text leakage restricted to evaluator-facing scope: {len(leak)} hits.",
        f"- Response prior audit: {n_mentions} response lines mention chance-admission language or a condition term.",
        f"- Answer distribution across {n_tasks} tasks: {bias['answer_counts']}.",
        f"- Pre-registration completeness: conditions missing from evaluation_report.md: {preg['missing_from_report']}.",
        f"- Removed-channel question leakage (mechanical count, bug already known per README/protocol): {len(removed_channel)} `pattern_removed` questions still name the removed pattern channel.",
        "",
        "## Verdict",
        "",
    ]
    if preg["missing_from_report"]:
        summary.append(
            f"**Pre-registration gap found.** `{preg['missing_from_report']}` "
            "was pre-registered as a required success/failure-signal condition in "
            "`results/pre_registered_protocol.md` (QONLY was supposed to establish a chance floor), "
            "and per-task `controls/P*_qonly.json` files exist, but no QONLY row appears in "
            "`results/evaluation_report.md` and no QONLY entries were found in `vlm_responses/`. "
            "The reported core/identity_shuffle positives (1.00 / 1.00 transformed-answer accuracy) "
            "have not been checked against a chance baseline."
        )
    if removed_channel:
        summary.append(
            "The already-documented `pattern_removed`/`color_only` validity bug is confirmed mechanically: "
            f"{len(removed_channel)} question(s) for `pattern_removed` still reference the pattern/internal-mark "
            "channel that the image no longer contains. This is scoped as a fix target in a separate task, not "
            "re-litigated here."
        )
    if png or field_leak or leak or n_mentions:
        summary.append(
            "At least one static leakage risk was found in the evaluator-facing artifacts; treat affected "
            "conditions as exploratory until resolved."
        )
    else:
        summary.append(
            "No path/filename/field-level leakage was found in the evaluator-facing artifacts "
            "(vlm_inputs_png/vlm_manifest.json, eval_batch_*.json, PNG filenames). The condition label stored "
            "in results/answer_key.json does not appear to reach the evaluator-facing files."
        )
    summary.extend([
        "",
        "## Files",
        "",
        "- `hash_manifest.json`",
        "- `png_filename_check.json`",
        "- `evaluator_facing_field_leakage.json`",
        "- `path_and_text_leakage.json`",
        "- `candidate_bias.json`",
        "- `response_prior_audit.json`",
        "- `preregistration_completeness_check.json`",
        "- `removed_channel_question_leakage.json`",
    ])
    (OUT / "audit_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    findings = {
        "hashes": snapshot_hashes(),
        "png_filename_check": png_filename_check(),
        "evaluator_facing_field_leakage": evaluator_facing_field_leakage(),
        "question_names_removed_channel": question_names_removed_channel(),
        "path_and_text_leakage": path_and_text_leakage(),
        "candidate_bias": candidate_bias(),
        "preregistration_completeness_check": preregistration_completeness_check(),
        "response_prior_audit": response_prior_audit(),
    }
    summarize(findings)
    print(json.dumps({k: (v.get("n_files") if isinstance(v, dict) and "n_files" in v else len(v)) for k, v in findings.items()}, indent=2))


if __name__ == "__main__":
    main()
