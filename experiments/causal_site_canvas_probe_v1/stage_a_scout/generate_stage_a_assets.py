"""Generate Stage A fixed-grammar causal-site Canvas scout assets.

This is a CPU-only scaffold: pseudo-sites are generated from known diagnostic
evidence roles, not from model activations.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT / "tasks" / "tasks.json").read_text(encoding="utf-8"))


EVIDENCE_ROLES = {
    "D1": {"E1": "support", "E2": "support", "E3": "support", "E4": "support", "E5": "contradict_alt", "E6": "compete"},
    "D2": {"E1": "contradict_alt", "E2": "support", "E3": "support", "E4": "contradict_alt", "E5": "support", "E6": "distractor"},
    "D3": {"E1": "contradict_alt", "E2": "support", "E3": "support", "E4": "distractor", "E5": "support", "E6": "contradict_alt"},
    "D4": {"E1": "support", "E2": "contradict_alt", "E3": "support", "E4": "distractor", "E5": "support", "E6": "contradict_alt"},
    "D5": {"E1": "contradict_alt", "E2": "support", "E3": "support", "E4": "contradict_alt", "E5": "distractor", "E6": "support"},
}


ROLE_STYLE = {
    "support": {"fill": "#1f77b4", "score": 0.9, "label": "supports correct path"},
    "contradict_alt": {"fill": "#d62728", "score": 0.65, "label": "suppresses alternative"},
    "compete": {"fill": "#ffbf00", "score": 0.5, "label": "competing hypothesis"},
    "distractor": {"fill": "#9aa0a6", "score": 0.25, "label": "low contribution"},
}


def site_rows(task):
    roles = EVIDENCE_ROLES[task["id"]]
    rows = []
    for idx, eid in enumerate(task["evidence"], start=1):
        role = roles[eid]
        style = ROLE_STYLE[role]
        for layer_idx, stage in enumerate(["early", "mid", "late"]):
            decay = [0.65, 1.0, 0.8][layer_idx]
            score = round(style["score"] * decay, 3)
            rows.append(
                {
                    "site": f"{eid}_{stage}",
                    "eid": eid,
                    "x_order": idx,
                    "layer": stage,
                    "role": role,
                    "score": score,
                    "effect": "cause_action" if role == "support" and stage in {"mid", "late"} else "cause",
                    "stable": role != "compete",
                }
            )
    return rows


def pick_condition(rows, condition, rng):
    if condition == "causal":
        return sorted(rows, key=lambda r: r["score"], reverse=True)[:8]
    if condition == "bottom":
        return sorted(rows, key=lambda r: r["score"])[:8]
    if condition == "magnitude":
        # In Stage A, magnitude is approximated as high activity for all salient-looking items,
        # including distractors and competitors.
        priority = {"support": 0.8, "compete": 0.95, "distractor": 0.7, "contradict_alt": 0.75}
        return sorted(rows, key=lambda r: (priority[r["role"]], r["score"]), reverse=True)[:8]
    if condition == "random":
        return rng.sample(rows, 8)
    raise ValueError(condition)


def svg_for(task, sites, shuffled=False):
    rng = random.Random(task["id"] + ("_shuffle" if shuffled else ""))
    coords = {}
    for s in sites:
        x = 80 + (s["x_order"] - 1) * 95
        y = {"early": 90, "mid": 170, "late": 250}[s["layer"]]
        if shuffled:
            x = rng.choice([80, 175, 270, 365, 460, 555])
            y = rng.choice([90, 170, 250])
        coords[s["site"]] = (x, y)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="1280" height="720">',
        '<rect width="640" height="360" fill="#f8f9fa"/>',
        '<style>text{font-family:sans-serif;font-size:14px} .small{font-size:11px}</style>',
        f'<text x="24" y="28" font-size="18" font-weight="700">{task["id"]} fixed causal-site canvas</text>',
        '<text x="24" y="58" class="small">x=evidence order / y=pseudo layer / size=pseudo causal score / hue=effect direction</text>',
    ]
    for x, eid in enumerate(task["evidence"], start=1):
        xpos = 80 + (x - 1) * 95
        parts.append(f'<text x="{xpos}" y="330" text-anchor="middle">{eid}</text>')
        parts.append(f'<line x1="{xpos}" y1="70" x2="{xpos}" y2="300" stroke="#e3e3e3"/>')
    for y, label in [(90, "early"), (170, "mid"), (250, "late")]:
        parts.append(f'<text x="18" y="{y+5}" class="small">{label}</text>')
        parts.append(f'<line x1="55" y1="{y}" x2="610" y2="{y}" stroke="#e3e3e3"/>')

    by_e = {}
    for s in sites:
        by_e.setdefault(s["eid"], []).append(s)
    for group in by_e.values():
        group = sorted(group, key=lambda r: {"early": 0, "mid": 1, "late": 2}[r["layer"]])
        for a, b in zip(group, group[1:]):
            x1, y1 = coords[a["site"]]
            x2, y2 = coords[b["site"]]
            dash = "" if a["stable"] and b["stable"] else ' stroke-dasharray="5 4"'
            parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#555" stroke-width="2"{dash}/>')

    for s in sites:
        x, y = coords[s["site"]]
        style = ROLE_STYLE[s["role"]]
        radius = 7 + 15 * s["score"]
        stroke = "#111" if s["effect"] == "cause_action" else "#555"
        sw = 4 if s["effect"] == "cause_action" else 2
        dash = "" if s["stable"] else ' stroke-dasharray="4 3"'
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="{radius:.1f}" fill="{style["fill"]}" fill-opacity="0.78" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        parts.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" fill="white" font-weight="700" class="small">{s["eid"]}</text>')

    parts.append('<rect x="410" y="18" width="210" height="52" rx="6" fill="#fff" stroke="#ddd"/>')
    parts.append(f'<text x="424" y="40" class="small">Causes: {", ".join(task["causes"].keys())}</text>')
    parts.append(f'<text x="424" y="58" class="small">Actions: {", ".join(task["actions"].keys())}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def legend(task):
    lines = [f"# {task['id']} Legend", "", f"System: {task['system']}", "", "## Evidence"]
    lines.extend(f"- {eid}: {txt}" for eid, txt in task["evidence"].items())
    lines.append("")
    lines.append("## Causes")
    lines.extend(f"- {cid}: {txt}" for cid, txt in task["causes"].items())
    lines.append("")
    lines.append("## Actions")
    lines.extend(f"- {aid}: {txt}" for aid, txt in task["actions"].items())
    lines.append("")
    lines.append("Question: choose one cause ID and one action ID.")
    return "\n".join(lines) + "\n"


def text_control(task, sites):
    lines = [f"# {task['id']} Causal Text Control", "", "Same selected site information as Canvas, rendered as text/table.", ""]
    lines.append("| site | evidence | layer | role-color | score-bin | effect |")
    lines.append("|---|---|---|---|---|---|")
    for s in sites:
        score_bin = "high" if s["score"] >= 0.7 else "mid" if s["score"] >= 0.45 else "low"
        lines.append(f"| {s['site']} | {s['eid']} | {s['layer']} | {s['role']} | {score_bin} | {s['effect']} |")
    return "\n".join(lines) + "\n"


def main():
    rng = random.Random(7)
    summary = []
    for task in TASKS:
        rows = site_rows(task)
        (ROOT / "features" / f"{task['id']}_pseudo_sites.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        (ROOT / "tasks" / f"{task['id']}_legend.md").write_text(legend(task), encoding="utf-8")
        for condition in ["causal", "magnitude", "bottom", "random"]:
            selected = pick_condition(rows, condition, rng)
            (ROOT / "features" / f"{task['id']}_{condition}_selected.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
            (ROOT / "canvases" / f"{task['id']}_{condition}.svg").write_text(svg_for(task, selected), encoding="utf-8")
            if condition == "causal":
                (ROOT / "canvases" / f"{task['id']}_shuffled.svg").write_text(svg_for(task, selected, shuffled=True), encoding="utf-8")
                (ROOT / "controls" / f"{task['id']}_causal_text.md").write_text(text_control(task, selected), encoding="utf-8")
        qonly = {
            "id": task["id"],
            "causes": task["causes"],
            "actions": task["actions"],
            "question": "Choose one cause ID and one action ID. No evidence is provided.",
        }
        (ROOT / "controls" / f"{task['id']}_qonly.json").write_text(json.dumps(qonly, indent=2, ensure_ascii=False), encoding="utf-8")
        summary.append({"id": task["id"], "answer": task["answer"]})
    (ROOT / "results" / "answer_key.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
