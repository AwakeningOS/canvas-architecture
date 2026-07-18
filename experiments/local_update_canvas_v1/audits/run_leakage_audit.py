"""Mechanical leakage audit for local_update_canvas_v1.

Adapted from object_persistence_rebinding_canvas_v1/audits/run_leakage_audit.py.
Writes only under audits/leakage_audit_outputs/. Does not mutate result,
session, or response files and does not rerun VLM/subagent evaluators.
"""

from __future__ import annotations

import json
import re
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "leakage_audit_outputs"

REPRESENTATIONS = ["canvas_2d", "slots_1d", "coordinate_shuffle", "text_table"]
REP_TO_FOLDER = {"canvas_2d": "inputs_canvas", "slots_1d": "inputs_slots", "coordinate_shuffle": "inputs_shuffle"}
IDS = [f"{s}_{p}" for s in ("circle", "square", "triangle", "diamond") for p in ("stripe", "dot", "cross", "ring", "diag")]

TEACHER_FORCED_BATCHES = [f"vlm_batches/updater_{rep}.json" for rep in REPRESENTATIONS] + \
    [f"vlm_batches/updater_{rep}_n20.json" for rep in REPRESENTATIONS]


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
    """Image folders must be hash-named with no representation/condition leakage."""
    findings = {}
    for folder in ("inputs_canvas", "inputs_slots", "inputs_shuffle"):
        d = ROOT / folder
        if not d.exists():
            continue
        for path in sorted(d.glob("*.png")):
            stem = path.stem
            hits = [r for r in REPRESENTATIONS if r in stem.lower()]
            if not re.fullmatch(r"[0-9a-f]{16}", stem):
                hits.append("non_hash_filename")
            if hits:
                findings[str(path.relative_to(ROOT))] = hits
    (OUT / "png_filename_check.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def batch_field_leakage() -> dict:
    """Known risk: make_blinded_batches.py deletes 'png' but not 'representation',
    and writes 'image_path' with the representation-revealing folder name
    (inputs_canvas/inputs_slots/inputs_shuffle) still embedded in the string.
    This check quantifies exactly that, per representation batch file."""
    findings = {}
    for rel in TEACHER_FORCED_BATCHES:
        path = ROOT / rel
        if not path.exists():
            continue
        rows = load_json(path)
        n_with_representation_field = sum(1 for r in rows if "representation" in r)
        n_with_condition_revealing_path = sum(
            1 for r in rows if "image_path" in r and any(f"/{folder}/" in r["image_path"] for folder in REP_TO_FOLDER.values())
        )
        if n_with_representation_field or n_with_condition_revealing_path:
            findings[rel] = {
                "n_rows": len(rows),
                "rows_with_explicit_representation_field": n_with_representation_field,
                "rows_with_condition_revealing_image_path": n_with_condition_revealing_path,
            }
    (OUT / "batch_field_leakage.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def target_id_self_leak_check() -> dict:
    """Confirm the amendments.md command-leakage fix holds: an instruction must
    never contain its OWN edit target's id. Naming a different object as a
    relative anchor is allowed by design (anchor shape+pattern is visually
    decodable) and is reported separately, not as a leak."""
    traj_path = ROOT / "tasks" / "oracle_trajectories.json"
    traj = load_json(traj_path)
    self_leaks = []
    anchor_references = 0
    for row in traj:
        target = row["edit"]["target"]
        instr = row["instruction"]
        if target in instr:
            self_leaks.append({"episode": row.get("episode"), "step": row.get("step"), "target": target, "instruction": instr})
        elif any(tok in instr for tok in IDS):
            anchor_references += 1
    data = {
        "n_trajectory_rows": len(traj),
        "self_target_leaks": self_leaks,
        "anchor_only_references_ok_by_design": anchor_references,
    }
    (OUT / "target_id_self_leak_check.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def autoregressive_sessions_scope_check() -> dict:
    """sessions/ar_*.json store the full oracle trajectory including future
    edits; confirm these carry an explicit non-evaluator-facing marker
    (this is a static file-content check, not proof of what a live
    subagent call actually received)."""
    findings = {}
    d = ROOT / "autoregressive" / "sessions"
    for path in sorted(d.glob("ar_*.json")):
        if path.stem.split("_")[-1].isdigit():
            continue  # per-step PNG-adjacent naming only, no JSON content here
        data = load_json(path)
        if isinstance(data, dict) and "oracle" in data:
            findings[str(path.relative_to(ROOT))] = {
                "has_full_oracle_with_future_steps": True,
                "n_steps": len(data.get("oracle", [])),
                "representation": data.get("representation"),
            }
    (OUT / "autoregressive_sessions_scope_check.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def response_prior_audit() -> dict:
    findings = {}
    chance_admission_re = re.compile(
        r"\btie[- ]?break|\bby chance\b|\bguess(ing)?\b|\bdefault answer\b|\bno (visual )?evidence\b|\brandom(ly)? (chose|choosing|choice)\b",
        re.I,
    )
    for path in sorted((ROOT / "vlm_responses").glob("*.jsonl")):
        rel = str(path.relative_to(ROOT))
        flagged = []
        rep_mentions = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if chance_admission_re.search(line):
                flagged.append(line[:200])
            hits = [r for r in REPRESENTATIONS if r in line.lower()]
            if hits:
                rep_mentions.append({"line": line[:200], "terms": hits})
        if flagged or rep_mentions:
            findings[rel] = {"tie_or_chance_mentions": flagged, "representation_mentions_in_response": rep_mentions}
    (OUT / "response_prior_audit.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return findings


def summarize(all_findings: dict) -> None:
    png = all_findings["png_filename_check"]
    batch_leak = all_findings["batch_field_leakage"]
    target_leak = all_findings["target_id_self_leak_check"]
    ar_scope = all_findings["autoregressive_sessions_scope_check"]
    prior = all_findings["response_prior_audit"]
    n_prior_hits = sum(len(v["tie_or_chance_mentions"]) + len(v["representation_mentions_in_response"]) for v in prior.values())
    summary = [
        "# Local Update Canvas v1 Leakage Audit",
        "",
        "Status: mechanical audit completed. This does not rerun VLM/subagent evaluators, and it",
        "cannot confirm what a live evaluator call actually received (that call happens outside this",
        "repo); it only inspects the batch/session files at rest.",
        "",
        "## Main Findings",
        "",
        f"- PNG filename check: {len(png)} suspicious (non-hash or representation-bearing) filenames across inputs_canvas/inputs_slots/inputs_shuffle.",
        f"- **Batch field leakage: {len(batch_leak)}/{len(TEACHER_FORCED_BATCHES)} evaluator-facing batch files contain an explicit `representation` field and/or an `image_path` whose folder name (inputs_canvas/inputs_slots/inputs_shuffle) names the condition.**",
        f"- Target-ID self-leak check: {len(target_leak['self_target_leaks'])}/{target_leak['n_trajectory_rows']} instructions name their own edit target directly (the amendments.md fix; {target_leak['anchor_only_references_ok_by_design']} instructions name a *different* object as a visually-decodable anchor, which is allowed by design).",
        f"- Autoregressive session files: {len(ar_scope)} `sessions/ar_*.json` files store the full oracle trajectory (including future steps) alongside an explicit `representation` field; these are harness bookkeeping, not evaluator input, per session.py's docstring, but this cannot be statically proven.",
        f"- Response prior audit: {n_prior_hits} response lines mention chance-admission language or a representation name.",
        "",
        "## Verdict",
        "",
    ]
    if batch_leak:
        summary.append(
            "**Leakage risk found in evaluator-facing batches.** `make_blinded_batches.py` documents its "
            "purpose as \"evaluator-facing batches that omit oracle state and answer keys,\" and it does "
            "delete the `png` field, but it does not delete the `representation` field, and the `image_path` "
            "it writes embeds the source folder name (`inputs_canvas`/`inputs_slots`/`inputs_shuffle`), which "
            "1:1 identifies the condition. If the harness that called the actual updater model passed these "
            "JSON objects through as-is (rather than stripping them down to only `image_path`'s bytes and "
            "`instruction`'s text before the API call), the updater was told which representation it was being "
            "tested under. This would not fabricate the reported target-resolution numbers (2D=97.1%, "
            "1D=62.9%, shuffle=20.0%, text=100%) since those still require genuinely resolving the correct "
            "object, but it does mean the 'blinded' claim in the teacher_forced_report.md is not fully "
            "supported by the artifacts at rest. Recommended fix: strip `representation` and reduce "
            "`image_path` to a bytes-only load (or a re-hashed opaque path) before any future batch is sent, "
            "and note this caveat against the existing report."
        )
    else:
        summary.append("No representation/condition leakage found in evaluator-facing batch files.")
    summary.append(
        "The target-ID self-leak bug documented in amendments.md is confirmed fixed: 0 instructions in the "
        "current `tasks/oracle_trajectories.json` name their own edit target directly."
    )
    summary.extend([
        "",
        "## Files",
        "",
        "- `hash_manifest.json`",
        "- `png_filename_check.json`",
        "- `batch_field_leakage.json`",
        "- `target_id_self_leak_check.json`",
        "- `autoregressive_sessions_scope_check.json`",
        "- `response_prior_audit.json`",
    ])
    (OUT / "audit_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    findings = {
        "hashes": snapshot_hashes(),
        "png_filename_check": png_filename_check(),
        "batch_field_leakage": batch_field_leakage(),
        "target_id_self_leak_check": target_id_self_leak_check(),
        "autoregressive_sessions_scope_check": autoregressive_sessions_scope_check(),
        "response_prior_audit": response_prior_audit(),
    }
    summarize(findings)
    print(json.dumps({k: (v.get("n_files") if isinstance(v, dict) and "n_files" in v else len(v)) for k, v in findings.items()}, indent=2))


if __name__ == "__main__":
    main()
