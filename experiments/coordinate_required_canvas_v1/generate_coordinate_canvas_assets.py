"""Generate textless coordinate-required Canvas tasks.

The VLM-facing package uses randomized PNG filenames only. SVG/HTML files are
kept as local audit artifacts and must not be shown to VLM evaluators.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "tasks"
CANVASES = ROOT / "canvases"
PNG_INPUTS = ROOT / "vlm_inputs_png"
CONTROLS = ROOT / "controls"
RESULTS = ROOT / "results"

GRID = 6
IMG = 480
MARGIN = 48
CELL = 64

COLORS = {
    "red": "#d62728",
    "blue": "#1f77b4",
    "green": "#2ca02c",
    "gold": "#ffbf00",
}

COLOR_NAMES_JA = {
    "red": "赤",
    "blue": "青",
    "green": "緑",
    "gold": "黄",
}

REL_JA = {
    "left": "左",
    "right": "右",
    "above": "上",
    "below": "下",
}

TRANSFORMS = [
    "core",
    "coordinate_shuffle",
    "rotate_90_meaning_change",
    "mirror_x_meaning_change",
    "rotate_90_meaning_preserve",
    "mirror_x_meaning_preserve",
    "color_shuffle",
]


@dataclass
class Obj:
    color: str
    x: int
    y: int


@dataclass
class Task:
    task_id: str
    family: str
    spec: list
    question: str
    answer: str
    objects: list[Obj]
    trace: dict[str, list[tuple[int, int]]]
    notes: str


def cell_to_px(v: int) -> float:
    return MARGIN + (v + 0.5) * CELL


def transform_point(x: int, y: int, kind: str) -> tuple[int, int]:
    if kind.startswith("rotate_90"):
        return 5 - y, x
    if kind.startswith("mirror_x"):
        return 5 - x, y
    return x, y


def transform_objects(objects: list[Obj], kind: str, seed: int = 0) -> list[Obj]:
    rng = random.Random(seed)
    if kind == "core":
        return [Obj(o.color, o.x, o.y) for o in objects]
    if kind == "coordinate_shuffle":
        coords = [(o.x, o.y) for o in objects]
        rng.shuffle(coords)
        return [Obj(o.color, x, y) for o, (x, y) in zip(objects, coords)]
    if kind.startswith("rotate_90") or kind.startswith("mirror_x"):
        return [Obj(o.color, *transform_point(o.x, o.y, kind)) for o in objects]
    if kind == "color_shuffle":
        colors = [o.color for o in objects]
        rng.shuffle(colors)
        return [Obj(c, o.x, o.y) for o, c in zip(objects, colors)]
    raise ValueError(kind)


def transform_trace(trace: dict[str, list[tuple[int, int]]], kind: str) -> dict[str, list[tuple[int, int]]]:
    if kind.startswith("rotate_90") or kind.startswith("mirror_x"):
        return {c: [transform_point(x, y, kind) for x, y in path] for c, path in trace.items()}
    return {c: list(path) for c, path in trace.items()}


def answer_direction(a: Obj, b: Obj, rel: str) -> str:
    if rel == "left":
        return "YES" if a.x < b.x else "NO"
    if rel == "right":
        return "YES" if a.x > b.x else "NO"
    if rel == "above":
        return "YES" if a.y < b.y else "NO"
    if rel == "below":
        return "YES" if a.y > b.y else "NO"
    raise ValueError(rel)


def rotate_rel_90(rel: str) -> str:
    return {"left": "above", "right": "below", "above": "right", "below": "left"}[rel]


def mirror_rel_x(rel: str) -> str:
    return {"left": "right", "right": "left", "above": "above", "below": "below"}[rel]


def nearest(target: Obj, others: list[Obj]) -> str:
    return min(others, key=lambda o: abs(target.x - o.x) + abs(target.y - o.y)).color


def region_of(o: Obj) -> str:
    if o.x < 3 and o.y < 3:
        return "upper_left"
    if o.x >= 3 and o.y < 3:
        return "upper_right"
    if o.x < 3 and o.y >= 3:
        return "lower_left"
    return "lower_right"


def question_and_answer(family: str, spec: list, objects: list[Obj], trace: dict[str, list[tuple[int, int]]]) -> tuple[str, str]:
    by_color = {o.color: o for o in objects}
    if family == "direction":
        ca, cb, rel = spec
        q = f"{COLOR_NAMES_JA[ca]}は{COLOR_NAMES_JA[cb]}の{REL_JA[rel]}にあるか。"
        return q, answer_direction(by_color[ca], by_color[cb], rel)
    if family == "distance":
        ca, _mode = spec
        target = by_color[ca]
        return f"{COLOR_NAMES_JA[ca]}にマンハッタン距離で最も近い色はどれか。", nearest(
            target, [o for o in objects if o.color != ca]
        ).upper()
    if family == "region":
        ca, cb, _mode = spec
        return f"{COLOR_NAMES_JA[ca]}と{COLOR_NAMES_JA[cb]}は同じ淡色領域にあるか。", (
            "YES" if region_of(by_color[ca]) == region_of(by_color[cb]) else "NO"
        )
    if family == "temporal":
        ca, cb, _mode = spec[:3]
        path = trace[ca]
        b = by_color[cb]
        start = Obj(ca, *path[0])
        end = Obj(ca, *path[-1])
        d0 = abs(start.x - b.x) + abs(start.y - b.y)
        d1 = abs(end.x - b.x) + abs(end.y - b.y)
        return f"{COLOR_NAMES_JA[ca]}は時間経過で{COLOR_NAMES_JA[cb]}へ近づいたか。", ("YES" if d1 < d0 else "NO")
    if family == "composition":
        ca, cb, cc, axis, order = spec
        coord = (lambda c: by_color[c].x) if axis == "x" else (lambda c: by_color[c].y)
        if axis == "x" and order == "asc":
            q = f"{COLOR_NAMES_JA[ca]}, {COLOR_NAMES_JA[cb]}, {COLOR_NAMES_JA[cc]}の横方向順序は左からその順か。"
        elif axis == "x" and order == "desc":
            q = f"{COLOR_NAMES_JA[ca]}, {COLOR_NAMES_JA[cb]}, {COLOR_NAMES_JA[cc]}の横方向順序は右からその順か。"
        elif axis == "y" and order == "asc":
            q = f"{COLOR_NAMES_JA[ca]}, {COLOR_NAMES_JA[cb]}, {COLOR_NAMES_JA[cc]}の縦方向順序は上からその順か。"
        else:
            q = f"{COLOR_NAMES_JA[ca]}, {COLOR_NAMES_JA[cb]}, {COLOR_NAMES_JA[cc]}の縦方向順序は下からその順か。"
        vals = [coord(ca), coord(cb), coord(cc)]
        ok = vals[0] < vals[1] < vals[2] if order == "asc" else vals[0] > vals[1] > vals[2]
        return q, ("YES" if ok else "NO")
    raise ValueError(family)


def transformed_spec(family: str, spec: list, transform: str) -> list:
    if transform.endswith("meaning_preserve") and family == "direction":
        ca, cb, rel = spec
        if transform.startswith("rotate_90"):
            return [ca, cb, rotate_rel_90(rel)]
        if transform.startswith("mirror_x"):
            return [ca, cb, mirror_rel_x(rel)]
    if transform.endswith("meaning_preserve") and family == "composition":
        ca, cb, cc, axis, order = spec
        if transform.startswith("rotate_90") and axis == "x":
            return [ca, cb, cc, "y", order]
        if transform.startswith("mirror_x") and axis == "x":
            return [ca, cb, cc, "x", "desc" if order == "asc" else "asc"]
    return list(spec)


def make_tasks() -> list[Task]:
    raw = [
        ("T01", "direction", [("red", 1, 2), ("blue", 4, 2), ("green", 2, 4), ("gold", 5, 0)], ["red", "blue", "left"]),
        ("T02", "direction", [("red", 4, 4), ("blue", 2, 1), ("green", 5, 3), ("gold", 1, 5)], ["blue", "red", "below"]),
        ("T03", "direction", [("red", 3, 1), ("blue", 0, 1), ("green", 4, 5), ("gold", 2, 3)], ["red", "blue", "right"]),
        ("T04", "direction", [("red", 1, 4), ("blue", 5, 2), ("green", 2, 0), ("gold", 3, 5)], ["green", "gold", "above"]),
        ("T05", "distance", [("red", 2, 2), ("blue", 2, 4), ("green", 5, 2), ("gold", 0, 0)], ["red", "nearest"]),
        ("T06", "distance", [("red", 4, 1), ("blue", 1, 1), ("green", 5, 5), ("gold", 3, 2)], ["red", "nearest"]),
        ("T07", "region", [("red", 0, 0), ("blue", 2, 2), ("green", 4, 1), ("gold", 5, 5)], ["red", "blue", "same_region"]),
        ("T08", "region", [("red", 3, 0), ("blue", 2, 1), ("green", 4, 5), ("gold", 0, 4)], ["red", "blue", "same_region"]),
        ("T09", "temporal", [("red", 1, 1), ("blue", 4, 1), ("green", 2, 4), ("gold", 5, 5)], ["red", "blue", "toward", [(1, 1), (2, 1), (3, 1)]]),
        ("T10", "temporal", [("red", 4, 4), ("blue", 1, 4), ("green", 2, 1), ("gold", 5, 0)], ["red", "blue", "toward", [(4, 4), (5, 4), (5, 5)]]),
        ("T11", "composition", [("red", 1, 1), ("blue", 4, 1), ("green", 5, 1), ("gold", 0, 5)], ["red", "blue", "green", "x", "asc"]),
        ("T12", "composition", [("red", 4, 3), ("blue", 2, 3), ("green", 1, 3), ("gold", 5, 5)], ["red", "blue", "green", "x", "asc"]),
    ]
    tasks: list[Task] = []
    for tid, family, objs, spec in raw:
        objects = [Obj(*o) for o in objs]
        trace = {o.color: [(o.x, o.y)] for o in objects}
        if family == "temporal":
            trace[spec[0]] = list(spec[3])
        question, answer = question_and_answer(family, spec, objects, trace)
        tasks.append(Task(tid, family, spec, question, answer, objects, trace, "coordinate-only visual state"))
    return tasks


def draw_png(objects: list[Obj], trace: dict[str, list[tuple[int, int]]], out: Path) -> None:
    img = Image.new("RGB", (IMG, IMG), "#f7f7f2")
    draw = ImageDraw.Draw(img, "RGBA")
    bands = [
        (48, 48, 240, 240, "#eef6ff"),
        (240, 48, 432, 240, "#fff4e6"),
        (48, 240, 240, 432, "#f1f8ed"),
        (240, 240, 432, 432, "#f5efff"),
    ]
    for band in bands:
        draw.rectangle(band[:4], fill=band[4])
    for i in range(GRID + 1):
        p = MARGIN + i * CELL
        draw.line((p, MARGIN, p, MARGIN + GRID * CELL), fill="#c8c8c8", width=1)
        draw.line((MARGIN, p, MARGIN + GRID * CELL, p), fill="#c8c8c8", width=1)
    for o in objects:
        path = trace.get(o.color, [(o.x, o.y)])
        rgb = tuple(int(COLORS[o.color].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        for idx, (x, y) in enumerate(path[:-1]):
            cx, cy = cell_to_px(x), cell_to_px(y)
            r = 7 + idx * 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb + (56,))
        cx, cy = cell_to_px(path[-1][0]), cell_to_px(path[-1][1])
        r = 18
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb + (255,), outline="#202020", width=2)
    img.save(out)


def svg_for(objects: list[Obj], trace: dict[str, list[tuple[int, int]]]) -> str:
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 480">',
        '<rect x="0" y="0" width="480" height="480" fill="#f7f7f2"/>',
        '<rect x="48" y="48" width="192" height="192" fill="#eef6ff"/>',
        '<rect x="240" y="48" width="192" height="192" fill="#fff4e6"/>',
        '<rect x="48" y="240" width="192" height="192" fill="#f1f8ed"/>',
        '<rect x="240" y="240" width="192" height="192" fill="#f5efff"/>',
    ]
    for i in range(GRID + 1):
        p = MARGIN + i * CELL
        lines.append(f'<line x1="{p}" y1="48" x2="{p}" y2="432" stroke="#c8c8c8" stroke-width="1"/>')
        lines.append(f'<line x1="48" y1="{p}" x2="432" y2="{p}" stroke="#c8c8c8" stroke-width="1"/>')
    for o in objects:
        path = trace.get(o.color, [(o.x, o.y)])
        for idx, (x, y) in enumerate(path[:-1]):
            cx, cy = cell_to_px(x), cell_to_px(y)
            radius = 7 + idx * 2
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{COLORS[o.color]}" fill-opacity="0.22" stroke="none"/>')
        cx, cy = cell_to_px(path[-1][0]), cell_to_px(path[-1][1])
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="18" fill="{COLORS[o.color]}" stroke="#202020" stroke-width="2"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def write_html(svg: str, out: Path) -> None:
    out.write_text("<!doctype html><meta charset='utf-8'><style>body{margin:0;background:#fff;display:grid;place-items:center;min-height:100vh}</style>" + svg, encoding="utf-8")


def anon_name(task_id: str, transform: str) -> str:
    return hashlib.sha256(f"{task_id}:{transform}:coordinate-required-v1".encode()).hexdigest()[:16]


def main() -> None:
    for d in (TASKS, CANVASES, PNG_INPUTS, CONTROLS, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    tasks = make_tasks()
    task_dicts = []
    answer_key = {}
    vlm_manifest = []
    for task in tasks:
        item = asdict(task)
        item["objects"] = [asdict(o) for o in task.objects]
        task_dicts.append(item)
        for tr in TRANSFORMS:
            objs = transform_objects(task.objects, tr, seed=sum(map(ord, task.task_id + tr)))
            trace = transform_trace(task.trace, tr)
            if tr == "coordinate_shuffle":
                trace = {o.color: [(o.x, o.y)] for o in objs}
            spec_for_question = transformed_spec(task.family, task.spec, tr)
            eval_question, transformed_answer = question_and_answer(task.family, spec_for_question, objs, trace)
            if tr.endswith("meaning_change") or tr in {"coordinate_shuffle", "color_shuffle"}:
                prompt_question = task.question
                scoring_mode = "meaning_change"
            elif tr.endswith("meaning_preserve"):
                prompt_question = eval_question
                scoring_mode = "meaning_preserve"
            else:
                prompt_question = task.question
                scoring_mode = "core"
            changed = transformed_answer != task.answer
            stem = f"{task.task_id}_{tr}"
            svg = svg_for(objs, trace)
            (CANVASES / f"{stem}.svg").write_text(svg, encoding="utf-8")
            write_html(svg, CANVASES / f"{stem}.html")
            png_id = anon_name(task.task_id, tr)
            png_path = PNG_INPUTS / f"{png_id}.png"
            draw_png(objs, trace, png_path)
            record = {
                "task_id": task.task_id,
                "family": task.family,
                "condition": tr,
                "scoring_mode": scoring_mode,
                "original_question": task.question,
                "prompt_question": prompt_question,
                "original_answer": task.answer,
                "transformed_answer": transformed_answer,
                "answer_changed": changed,
                "png": f"{png_id}.png",
                "svg_audit_only": f"{stem}.svg",
            }
            answer_key[f"{task.task_id}_{tr}"] = record
            vlm_manifest.append({"png": f"{png_id}.png", "question": prompt_question, "allowed_answers": ["YES", "NO", "RED", "BLUE", "GREEN", "GOLD"]})
        (CONTROLS / f"{task.task_id}_qonly.json").write_text(json.dumps({"task_id": task.task_id, "question": task.question, "image": None}, ensure_ascii=False, indent=2), encoding="utf-8")
    (TASKS / "tasks.json").write_text(json.dumps(task_dicts, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "answer_key.json").write_text(json.dumps(answer_key, ensure_ascii=False, indent=2), encoding="utf-8")
    (PNG_INPUTS / "vlm_manifest.json").write_text(json.dumps(vlm_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (CONTROLS / "transforms.json").write_text(
        json.dumps(
            {
                "meaning_preserve": ["rotate_90_meaning_preserve", "mirror_x_meaning_preserve"],
                "meaning_change": ["coordinate_shuffle", "rotate_90_meaning_change", "mirror_x_meaning_change", "color_shuffle"],
                "note": "Score transformed-answer accuracy separately from answer-changed diagnostics.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {len(tasks)} tasks, {len(tasks) * len(TRANSFORMS)} SVG/HTML pairs, and {len(vlm_manifest)} anonymized PNG inputs")


if __name__ == "__main__":
    main()
