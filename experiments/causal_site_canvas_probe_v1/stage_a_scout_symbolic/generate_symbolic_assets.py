"""Generate symbol-only Stage A canvases.

No real activations are used. This validates whether a fixed symbolic Canvas
grammar can carry decision state without evidence text leakage.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "stage_a_scout"
TASKS = json.loads((SRC / "tasks" / "tasks.json").read_text(encoding="utf-8"))
ROLES = {
    "D1": {"support": ["E1", "E2", "E3", "E4"], "suppress": ["E5"], "compete": ["E6"]},
    "D2": {"support": ["E2", "E3", "E5"], "suppress": ["E1", "E4"], "compete": []},
    "D3": {"support": ["E2", "E3", "E5"], "suppress": ["E1", "E6"], "compete": []},
    "D4": {"support": ["E1", "E3", "E5"], "suppress": ["E2", "E6"], "compete": []},
    "D5": {"support": ["E2", "E3", "E6"], "suppress": ["E1", "E4"], "compete": []}
}


def task_answer(task):
    return task["answer"]["cause"], task["answer"]["action"]


def alt_ids(correct, prefix):
    return [f"{prefix}{i}" for i in range(1, 4) if f"{prefix}{i}" != correct]


def svg(task, shuffled=False):
    rng = random.Random(task["id"] + ("s" if shuffled else ""))
    cause, action = task_answer(task)
    supports = set(ROLES[task["id"]]["support"])
    suppress = set(ROLES[task["id"]]["suppress"])
    compete = set(ROLES[task["id"]]["compete"])
    coords = {}
    layers = {"early": 95, "mid": 170, "late": 245}
    for idx, eid in enumerate(task["evidence"], start=1):
        x = 55 + (idx - 1) * 70
        if eid in supports:
            y = layers["mid"] if idx % 2 else layers["late"]
        elif eid in suppress:
            y = layers["early"] if idx % 2 else layers["mid"]
        elif eid in compete:
            y = layers["mid"]
        else:
            y = layers["early"]
        if shuffled:
            x = rng.choice([55, 125, 195, 265, 335, 405])
            y = rng.choice(list(layers.values()))
        coords[eid] = (x, y)

    cpos = {"C1": (555, 90), "C2": (555, 145), "C3": (555, 200)}
    apos = {"A1": (555, 270), "A2": (555, 315), "A3": (555, 350)}
    if shuffled:
        vals = list(cpos.values())
        rng.shuffle(vals)
        cpos = dict(zip(["C1", "C2", "C3"], vals))
        vals = list(apos.values())
        rng.shuffle(vals)
        apos = dict(zip(["A1", "A2", "A3"], vals))

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 390" width="1280" height="780">',
        '<rect width="640" height="390" fill="#f8f9fa"/>',
        '<style>text{font-family:sans-serif;font-size:14px}.small{font-size:11px}</style>',
        f'<text x="24" y="28" font-size="18" font-weight="700">{task["id"]} symbolic causal canvas</text>',
        '<text x="24" y="52" class="small">No evidence text. Read graph: E sites -> C/A nodes.</text>',
    ]
    for y, label in layers.items():
        out.append(f'<line x1="35" y1="{label}" x2="455" y2="{label}" stroke="#e0e0e0"/>')
    out.append('<line x1="475" y1="65" x2="475" y2="365" stroke="#ddd" stroke-dasharray="5 5"/>')

    # Candidate nodes
    for cid, (x, y) in cpos.items():
        fill = "#e8f2ff" if cid == cause else "#fff"
        sw = 3 if cid == cause else 1.4
        out.append(f'<rect x="{x-25}" y="{y-17}" width="50" height="34" rx="7" fill="{fill}" stroke="#111" stroke-width="{sw}"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" font-weight="700">{cid}</text>')
    for aid, (x, y) in apos.items():
        fill = "#e8f8eb" if aid == action else "#fff"
        sw = 3 if aid == action else 1.4
        out.append(f'<rect x="{x-25}" y="{y-15}" width="50" height="30" rx="7" fill="{fill}" stroke="#111" stroke-width="{sw}"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" font-weight="700">{aid}</text>')

    def line(eid, target, color, dash=""):
        x1, y1 = coords[eid]
        x2, y2 = target
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2-28}" y2="{y2}" stroke="{color}" stroke-width="2.2" {dash}/>')

    for eid in supports:
        line(eid, cpos[cause], "#111")
        line(eid, apos[action], "#111", 'stroke-dasharray="3 3"' if eid not in supports else "")
    for eid in suppress:
        for alt in alt_ids(cause, "C"):
            line(eid, cpos[alt], "#c62828", 'stroke-dasharray="5 4"')
    for eid in compete:
        line(eid, cpos[alt_ids(cause, "C")[0]], "#bf8f00", 'stroke-dasharray="5 4"')

    # Evidence/site nodes
    for eid, (x, y) in coords.items():
        if eid in supports:
            fill, r = "#1f77b4", 18
        elif eid in suppress:
            fill, r = "#d62728", 15
        elif eid in compete:
            fill, r = "#ffbf00", 14
        else:
            fill, r = "#9aa0a6", 10
        out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" fill-opacity="0.82" stroke="#222" stroke-width="2"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" fill="white" font-weight="700">{eid}</text>')

    out.append(f'<text x="50" y="365" class="small">Select: cause + action</text>')
    out.append("</svg>")
    return "\n".join(out)


def render(svg_path: Path) -> None:
    html = svg_path.with_suffix(".html")
    png = svg_path.with_suffix(".png")
    html.write_text(f"<html><body style='margin:0'>{svg_path.read_text(encoding='utf-8')}</body></html>", encoding="utf-8")
    subprocess.run([
        "google-chrome", "--headless", "--no-sandbox", "--disable-gpu",
        f"--screenshot={png}", "--window-size=1280,780", str(html)
    ], check=True)


def main():
    answers = []
    for task in TASKS:
        for condition, shuffled in [("symbolic_causal", False), ("symbolic_shuffled", True)]:
            path = ROOT / "canvases" / f"{task['id']}_{condition}.svg"
            path.write_text(svg(task, shuffled=shuffled), encoding="utf-8")
            render(path)
        qonly = {"task": task["id"], "causes": ["C1", "C2", "C3"], "actions": ["A1", "A2", "A3"]}
        (ROOT / "controls" / f"{task['id']}_qonly_symbolic.json").write_text(json.dumps(qonly, indent=2), encoding="utf-8")
        cause, action = task_answer(task)
        answers.append({"id": task["id"], "cause": cause, "action": action})
    (ROOT / "results" / "answer_key.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
