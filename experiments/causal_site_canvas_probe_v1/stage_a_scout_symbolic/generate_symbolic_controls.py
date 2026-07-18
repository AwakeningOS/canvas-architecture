"""Generate symbolic ablation controls for D1/D2.

Controls:
  - edges_only: graph edges and styling, deliberately random positions.
  - position_only: no edges/highlight; support evidence sits near selected C/A zones.
  - no_highlight: original graph but C/A node border emphasis removed.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "stage_a_scout"
TASKS = {t["id"]: t for t in json.loads((SRC / "tasks" / "tasks.json").read_text(encoding="utf-8"))}
ROLES = {
    "D1": {"support": ["E1", "E2", "E3", "E4"], "suppress": ["E5"], "compete": ["E6"]},
    "D2": {"support": ["E2", "E3", "E5"], "suppress": ["E1", "E4"], "compete": []},
}


def render(svg_path: Path) -> None:
    html = svg_path.with_suffix(".html")
    png = svg_path.with_suffix(".png")
    html.write_text(f"<html><body style='margin:0'>{svg_path.read_text(encoding='utf-8')}</body></html>", encoding="utf-8")
    subprocess.run([
        "google-chrome", "--headless", "--no-sandbox", "--disable-gpu",
        f"--screenshot={png}", "--window-size=1280,780", str(html)
    ], check=True)


def answer(task):
    return task["answer"]["cause"], task["answer"]["action"]


def draw(task_id, mode):
    task = TASKS[task_id]
    cause, action = answer(task)
    rng = random.Random(task_id + mode)
    supports = set(ROLES[task_id]["support"])
    suppress = set(ROLES[task_id]["suppress"])
    cpos = {"C1": (555, 90), "C2": (555, 145), "C3": (555, 200)}
    apos = {"A1": (555, 270), "A2": (555, 315), "A3": (555, 350)}
    coords = {}
    for idx, eid in enumerate(task["evidence"], start=1):
        if mode == "position_only":
            if eid in supports:
                x = 410 + rng.randint(-30, 30)
                y = 120 if idx % 2 else 285
            elif eid in suppress:
                x = 140 + rng.randint(-30, 30)
                y = 95 if idx % 2 else 200
            else:
                x = 260 + rng.randint(-30, 30)
                y = 180
        elif mode == "edges_only":
            x = rng.choice([55, 125, 195, 265, 335, 405])
            y = rng.choice([90, 170, 250])
        else:
            x = 55 + (idx - 1) * 70
            y = 170 if eid in supports else 95 if eid in suppress else 250
        coords[eid] = (x, y)

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 390" width="1280" height="780">',
        '<rect width="640" height="390" fill="#f8f9fa"/>',
        '<style>text{font-family:sans-serif;font-size:14px}.small{font-size:11px}</style>',
        f'<text x="24" y="28" font-size="18" font-weight="700">{task_id} {mode}</text>',
    ]

    for cid, (x, y) in cpos.items():
        sw = 1.4 if mode in {"no_highlight", "position_only"} else (3 if cid == cause else 1.4)
        fill = "#fff" if mode == "position_only" else ("#e8f2ff" if cid == cause else "#fff")
        out.append(f'<rect x="{x-25}" y="{y-17}" width="50" height="34" rx="7" fill="{fill}" stroke="#111" stroke-width="{sw}"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" font-weight="700">{cid}</text>')
    for aid, (x, y) in apos.items():
        sw = 1.4 if mode in {"no_highlight", "position_only"} else (3 if aid == action else 1.4)
        fill = "#fff" if mode == "position_only" else ("#e8f8eb" if aid == action else "#fff")
        out.append(f'<rect x="{x-25}" y="{y-15}" width="50" height="30" rx="7" fill="{fill}" stroke="#111" stroke-width="{sw}"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" font-weight="700">{aid}</text>')

    if mode != "position_only":
        for eid in supports:
            x1, y1 = coords[eid]
            for target in [cpos[cause], apos[action]]:
                out.append(f'<line x1="{x1}" y1="{y1}" x2="{target[0]-28}" y2="{target[1]}" stroke="#111" stroke-width="2.2"/>')
        for eid in suppress:
            x1, y1 = coords[eid]
            for cid, target in cpos.items():
                if cid != cause:
                    out.append(f'<line x1="{x1}" y1="{y1}" x2="{target[0]-28}" y2="{target[1]}" stroke="#c62828" stroke-width="2.2" stroke-dasharray="5 4"/>')

    for eid, (x, y) in coords.items():
        if eid in supports:
            fill, r = "#1f77b4", 18
        elif eid in suppress:
            fill, r = "#d62728", 15
        else:
            fill, r = "#9aa0a6", 10
        out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" fill-opacity="0.82" stroke="#222" stroke-width="2"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" fill="white" font-weight="700">{eid}</text>')
    if mode == "position_only":
        out.append('<text x="24" y="365" class="small">Position-only: choose C/A by proximity of strong blue support sites.</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    for task_id in ["D1", "D2"]:
        for mode in ["edges_only", "position_only", "no_highlight"]:
            path = ROOT / "canvases" / f"{task_id}_{mode}.svg"
            path.write_text(draw(task_id, mode), encoding="utf-8")
            render(path)


if __name__ == "__main__":
    main()
