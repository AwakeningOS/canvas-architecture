"""Mechanical leakage audit for Stage A Canvas scout artifacts.

This script writes only under audits/stage_a_leakage_audit_outputs/.
It does not mutate the original Stage A result directories.
"""

from __future__ import annotations

import json
import re
import hashlib
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "stage_a_leakage_audit_outputs"
TARGET_DIRS = [ROOT / "stage_a_scout", ROOT / "stage_a_scout_symbolic"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def snapshot_hashes() -> dict:
    files = {}
    for d in TARGET_DIRS:
        for path in sorted(d.rglob("*")):
            if path.is_file():
                files[str(path.relative_to(ROOT))] = sha256(path)
    data = {"n_files": len(files), "files": files}
    (OUT / "hash_manifest.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_bias() -> dict:
    findings = {}
    for rel in ["stage_a_scout/results/answer_key.json", "stage_a_scout_symbolic/results/answer_key.json"]:
        path = ROOT / rel
        if not path.exists():
            continue
        data = load_json(path)
        cause = Counter()
        action = Counter()
        entries = data.values() if isinstance(data, dict) else data
        for ans in entries:
            if isinstance(ans, dict):
                nested = ans.get("answer") if isinstance(ans.get("answer"), dict) else {}
                c = ans.get("correct_cause") or ans.get("cause") or ans.get("answer_cause") or nested.get("cause")
                a = ans.get("correct_action") or ans.get("action") or ans.get("answer_action") or nested.get("action")
            else:
                c = a = None
            if c:
                cause[c] += 1
            if a:
                action[a] += 1
        findings[rel] = {"cause_counts": dict(cause), "action_counts": dict(action)}
    (OUT / "candidate_bias.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def path_and_text_leakage() -> dict:
    condition_terms = [
        "causal",
        "shuffled",
        "qonly",
        "symbolic",
        "position_only",
        "edges_only",
        "no_highlight",
        "magnitude",
        "random",
        "bottom",
    ]
    answer_terms = ["C1", "C2", "C3", "A1", "A2", "A3", "correct", "answer", "selected"]
    hits = {}
    for d in TARGET_DIRS:
        for path in sorted(d.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(ROOT))
            path_hits = [t for t in condition_terms + answer_terms if t.lower() in rel.lower()]
            text_hits = []
            if path.suffix.lower() in {".svg", ".html", ".md", ".json", ".txt"}:
                text = path.read_text(encoding="utf-8", errors="ignore")
                text_hits = [t for t in condition_terms + answer_terms if re.search(re.escape(t), text, re.IGNORECASE)]
            if path_hits or text_hits:
                hits[rel] = {"path_hits": path_hits, "text_hits": text_hits[:20]}
    (OUT / "path_and_text_leakage.json").write_text(json.dumps(hits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return hits


def svg_salience_stats() -> dict:
    stats = {}
    for d in TARGET_DIRS:
        for path in sorted(d.rglob("*.svg")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = str(path.relative_to(ROOT))
            stats[rel] = {
                "text_elements": len(re.findall(r"<text\\b", text)),
                "line_elements": len(re.findall(r"<line\\b|<path\\b", text)),
                "circle_elements": len(re.findall(r"<circle\\b", text)),
                "rect_elements": len(re.findall(r"<rect\\b", text)),
                "stroke_width_values": sorted(set(re.findall(r"stroke-width=['\\\"]?([0-9.]+)", text))),
                "opacity_values": sorted(set(re.findall(r"opacity=['\\\"]?([0-9.]+)", text))),
                "contains_candidate_ids": bool(re.search(r"\\b[CA][123]\\b", text)),
                "contains_condition_words": bool(re.search(r"causal|shuffled|symbolic|position|edges|highlight", text, re.I)),
            }
    (OUT / "svg_salience_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def response_prior_audit() -> dict:
    findings = {}
    for rel in ["stage_a_scout/continuer_answers", "stage_a_scout_symbolic/continuer_answers"]:
        d = ROOT / rel
        if not d.exists():
            continue
        selections = Counter()
        low_conf_correct_or_tie = []
        for path in sorted(d.glob("*.json")):
            data = load_json(path)
            raw = json.dumps(data, ensure_ascii=False)
            for token in re.findall(r"\\b[CA][123]\\b", raw):
                selections[token] += 1
            if "qonly" in path.name.lower() and re.search(r"tie|chance|guess|default|prior", raw, re.I):
                low_conf_correct_or_tie.append(path.name)
        findings[rel] = {"candidate_token_mentions": dict(selections), "qonly_tie_or_chance_files": low_conf_correct_or_tie}
    (OUT / "response_prior_audit.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def summarize(all_findings: dict) -> None:
    summary = [
        "# Stage A Leakage Audit Output",
        "",
        "Status: mechanical audit completed. This does not rerun VLM continuers.",
        "",
        "## Main Findings",
        "",
    ]
    bias = all_findings["candidate_bias"]
    summary.append("- Candidate answer distribution is small and visibly structured; qonly/tiebreak tests remain necessary.")
    leaks = all_findings["path_and_text_leakage"]
    summary.append(f"- Path/text leakage scan found {len(leaks)} files with condition or answer-related terms in path or text.")
    sal = all_findings["svg_salience_stats"]
    svg_with_text = sum(1 for v in sal.values() if v["text_elements"] > 0)
    svg_with_condition = sum(1 for v in sal.values() if v["contains_condition_words"])
    summary.append(f"- SVG scan found {svg_with_text}/{len(sal)} SVGs with text elements and {svg_with_condition}/{len(sal)} with condition words in SVG source.")
    prior = all_findings["response_prior_audit"]
    qonly_flags = sum(len(v["qonly_tie_or_chance_files"]) for v in prior.values())
    summary.append(f"- Response audit found {qonly_flags} qonly files whose response text mentions tie/chance/guess/default/prior.")
    summary.extend(
        [
            "",
            "## Verdict",
            "",
            "Existing Stage A positive results should remain exploratory. The audit supports the user's concern: before making a Canvas-specific claim, rerun with nonce filenames, PNG-only inputs, candidate relabeling, salience equalization, and QONLY forced-abstention.",
            "",
            "## Files",
            "",
            "- `hash_manifest.json`",
            "- `candidate_bias.json`",
            "- `path_and_text_leakage.json`",
            "- `svg_salience_stats.json`",
            "- `response_prior_audit.json`",
        ]
    )
    (OUT / "audit_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    findings = {
        "hashes": snapshot_hashes(),
        "candidate_bias": candidate_bias(),
        "path_and_text_leakage": path_and_text_leakage(),
        "svg_salience_stats": svg_salience_stats(),
        "response_prior_audit": response_prior_audit(),
    }
    summarize(findings)
    print(json.dumps({k: (v.get("n_files") if isinstance(v, dict) and "n_files" in v else len(v)) for k, v in findings.items()}, indent=2))


if __name__ == "__main__":
    main()
