"""Generate object-persistence / rebinding Canvas scout assets.

VLM-facing files are randomized PNGs only. The image itself contains no text.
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
PNG = ROOT / "vlm_inputs_png"
CONTROLS = ROOT / "controls"
RESULTS = ROOT / "results"

W, H = 720, 360
LEFT_X, RIGHT_X = 40, 380
PANEL_W, PANEL_H = 300, 280
Y0 = 40

COLORS = {
    "red": "#d62728",
    "blue": "#1f77b4",
    "green": "#2ca02c",
    "gold": "#ffbf00",
    "purple": "#8a3ffc",
}

SHAPES = ["circle", "square", "triangle", "diamond"]
PATTERNS = ["stripe", "dot", "cross", "ring"]

SHAPE_JA = {"circle": "円", "square": "四角", "triangle": "三角", "diamond": "ひし形"}
PATTERN_JA = {"stripe": "縞", "dot": "点", "cross": "十字", "ring": "輪"}
COLOR_JA = {"red": "赤", "blue": "青", "green": "緑", "gold": "金", "purple": "紫"}

# v1 bug (see amendments/protocol): pattern_removed and color_only reused the
# `core` question, which names shape+pattern even when the image no longer
# shows one of those channels. Because all four base objects also have
# mutually distinct shapes AND distinct colors, simply rewording the question
# to name a still-visible channel is not enough to make removal of a *third*
# channel look like a necessity test -- two channels remain redundant in
# every condition below unless a condition also uniformizes them.
#
# describe_subject() renders a query phrase using only the channels that
# actually distinguish the object under each condition:
#   - core / identity_shuffle: shape + pattern (both visible, both distinct)
#   - pattern_removed: shape + color (pattern invisible; shape+color remain
#     distinct across all 4 objects, so this is a *sufficiency* check for
#     "shape+color+position without pattern", not a pattern-necessity check)
#   - color_only: color alone (shape+pattern are uniformized to circle+ring
#     for all 4 objects by render_png, so color+position are the only
#     remaining distinguishing channels -- this condition *can* validly
#     support a shape+pattern necessity claim)
#   - shape_color_uniform: pattern alone (shape and color are uniformized to
#     square+red for all 4 objects by render_png, leaving pattern+position as
#     the only remaining distinguishing channels -- this is the missing
#     complement needed to test pattern's necessity directly, since
#     pattern_removed alone cannot isolate it)


def describe_subject(obj: "Obj", condition: str) -> str:
    if condition == "pattern_removed":
        return f"{COLOR_JA[obj.color]}色の{SHAPE_JA[obj.shape]}"
    if condition == "color_only":
        return f"{COLOR_JA[obj.color]}色の対象"
    if condition == "shape_color_uniform":
        return f"{PATTERN_JA[obj.pattern]}模様の対象"
    return f"{SHAPE_JA[obj.shape]}+{PATTERN_JA[obj.pattern]}模様"


@dataclass
class Obj:
    ident: str
    shape: str
    pattern: str
    color: str
    x: int
    y: int
    size: int = 22
    hidden: bool = False


@dataclass
class Task:
    task_id: str
    family: str
    question: str
    answer: str
    answer_type: str
    initial: list[Obj]
    final: list[Obj]
    notes: str


def px(x: int, y: int, panel_x: int) -> tuple[int, int]:
    return panel_x + 45 + x * 80, Y0 + 45 + y * 70


def draw_shape(draw: ImageDraw.ImageDraw, obj: Obj, panel_x: int, hide_identity: bool = False) -> None:
    cx, cy = px(obj.x, obj.y, panel_x)
    r = obj.size
    fill = COLORS[obj.color]
    outline = "#202020"
    if obj.hidden:
        draw.rectangle((cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8), fill="#777777", outline="#333333", width=2)
        return
    if obj.shape == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=3)
    elif obj.shape == "square":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=3)
    elif obj.shape == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fill, outline=outline)
        draw.line([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r), (cx, cy - r)], fill=outline, width=3)
    elif obj.shape == "diamond":
        draw.polygon([(cx, cy - r), (cx - r, cy), (cx, cy + r), (cx + r, cy)], fill=fill, outline=outline)
        draw.line([(cx, cy - r), (cx - r, cy), (cx, cy + r), (cx + r, cy), (cx, cy - r)], fill=outline, width=3)
    if hide_identity:
        return
    if obj.pattern == "stripe":
        for off in range(-r + 5, r, 9):
            draw.line((cx - r, cy + off, cx + r, cy + off), fill="#ffffff", width=3)
    elif obj.pattern == "dot":
        for dx, dy in [(-7, -7), (7, -7), (-7, 7), (7, 7)]:
            draw.ellipse((cx + dx - 3, cy + dy - 3, cx + dx + 3, cy + dy + 3), fill="#ffffff")
    elif obj.pattern == "cross":
        draw.line((cx - r + 6, cy, cx + r - 6, cy), fill="#ffffff", width=4)
        draw.line((cx, cy - r + 6, cx, cy + r - 6), fill="#ffffff", width=4)
    elif obj.pattern == "ring":
        draw.ellipse((cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2), outline="#ffffff", width=4)


def render_png(task: Task, out: Path, condition: str) -> None:
    initial = [Obj(**asdict(o)) for o in task.initial]
    final = [Obj(**asdict(o)) for o in task.final]
    hide_pattern = condition == "pattern_removed"
    if condition == "identity_shuffle":
        pats = [(o.shape, o.pattern) for o in final]
        pats = pats[1:] + pats[:1]
        for o, (shape, pattern) in zip(final, pats):
            o.shape, o.pattern = shape, pattern
    if condition == "color_only":
        for o in initial + final:
            o.shape = "circle"
            o.pattern = "ring"
    if condition == "shape_color_uniform":
        for o in initial + final:
            o.shape = "square"
            o.color = "red"
    img = Image.new("RGB", (W, H), "#f8f8f4")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle((LEFT_X, Y0, LEFT_X + PANEL_W, Y0 + PANEL_H), fill="#f0f0ed", outline="#b8b8b8", width=2)
    draw.rectangle((RIGHT_X, Y0, RIGHT_X + PANEL_W, Y0 + PANEL_H), fill="#f0f0ed", outline="#b8b8b8", width=2)
    for i in range(4):
        for base in [LEFT_X, RIGHT_X]:
            x = base + 45 + i * 80
            draw.line((x, Y0, x, Y0 + PANEL_H), fill="#d0d0d0", width=1)
    for j in range(4):
        y = Y0 + 45 + j * 70
        draw.line((LEFT_X, y, LEFT_X + PANEL_W, y), fill="#d0d0d0", width=1)
        draw.line((RIGHT_X, y, RIGHT_X + PANEL_W, y), fill="#d0d0d0", width=1)
    for o in initial:
        draw_shape(draw, o, LEFT_X, hide_identity=hide_pattern)
    for o in final:
        draw_shape(draw, o, RIGHT_X, hide_identity=hide_pattern)
    img.save(out)


def anon_name(task_id: str, condition: str) -> str:
    return hashlib.sha256(f"{task_id}:{condition}:object-persistence-v1".encode()).hexdigest()[:16] + ".png"


def answer_for_condition(task: Task, condition: str) -> str:
    """Return the answer appropriate to the rendered state.

    `identity_shuffle` changes the final shape+pattern binding.  It is a
    meaning-changing transformation, so its answer must not reuse the core
    answer key.  These values were derived from the rendered final layout.
    """
    if condition != "identity_shuffle":
        return task.answer
    return {
        "P01": "D",                # initial circle+stripe is on final D
        "P02": "COLOR+POSITION",   # initial square+dot is on final A
        "P03": "NO",               # the queried identities do not swap
        "P04": "COLOR+POSITION",   # initial triangle+cross moves to final B
        "P05": "YES",              # initial diamond+ring is visible
        "P06": "YES",              # the gray block is a different identity
        "P07": "NO",               # queried identities are separated
        "P08": "YES",              # queried identities are adjacent
        "P09": "NO",               # initial diamond+ring does not preserve state
        "P10": "COLOR+POSITION",  # initial triangle+cross changes both
    }[task.task_id]


# Query subject(s) per task, as indices into `base` (the initial object list).
# All of these subjects keep their own shape+pattern unchanged between initial
# and final state (only identity_shuffle changes shape+pattern bindings, and
# that condition keeps its own question/answer handling untouched below), so
# describing them from `base` is valid for both panels.
QUESTION_SUBJECTS: dict[str, list[int]] = {
    "P01": [0], "P02": [1], "P03": [0, 1], "P04": [2], "P05": [3],
    "P06": [3], "P07": [0, 1], "P08": [0, 1], "P09": [3], "P10": [2],
}

QUESTION_TEMPLATES: dict[str, str] = {
    "P01": "初期左パネルの{s0}と同じ対象は、右パネルでどの位置へ移動したか。選択肢: A=左上, B=右上, C=中央右, D=右下",
    "P02": "{s0}の対象で変化した属性はどれか。",
    "P03": "{s0}と{s1}は位置を交差交換したか。",
    "P04": "{s0}の対象で変化した属性はどれか。",
    "P05": "{s0}の対象は右パネルで再登場しているか。",
    "P06": "{s0}の対象は右パネルで再登場しているか。",
    "P07": "{s0}と{s1}は右パネルで隣接しているか。",
    "P08": "{s0}と{s1}は右パネルで隣接しているか。",
    "P09": "{s0}の対象は色と位置を保っているか。",
    "P10": "{s0}の対象で変化した属性はどれか。",
}


def question_for_condition(task_id: str, condition: str, base: list["Obj"]) -> str:
    """Rebuild the query phrase using only channels visible under `condition`.

    core and identity_shuffle keep naming shape+pattern (both fully visible,
    both distinct across all 4 objects). pattern_removed, color_only, and
    shape_color_uniform each name only the channel(s) left distinguishing
    after render_png's per-condition uniformization, so the question never
    refers to information the image no longer carries."""
    template = QUESTION_TEMPLATES[task_id]
    subjects = {f"s{i}": describe_subject(base[idx], condition) for i, idx in enumerate(QUESTION_SUBJECTS[task_id])}
    text = template.format(**subjects)
    # color_only/shape_color_uniform descriptors already end in "対象" (e.g.
    # "赤色の対象"), and several templates separately append "の対象" after
    # {s0}; collapse the resulting "対象の対象" duplication rather than
    # maintaining per-template exceptions for which descriptors self-terminate.
    return text.replace("対象の対象", "対象")


def make_tasks() -> list[Task]:
    base = [
        Obj("A", "circle", "stripe", "red", 0, 0),
        Obj("B", "square", "dot", "blue", 2, 0),
        Obj("C", "triangle", "cross", "green", 0, 2),
        Obj("D", "diamond", "ring", "gold", 2, 2),
    ]
    raw = []
    f = [Obj(**asdict(o)) for o in base]; f[0].x, f[0].y = 3, 1
    raw.append(("P01", "move_only", "初期左パネルの円+縞模様と同じ対象は、右パネルでどの位置へ移動したか。選択肢: A=左上, B=右上, C=中央右, D=右下", "C", "identity_position", f))
    f = [Obj(**asdict(o)) for o in base]; f[1].color = "purple"
    raw.append(("P02", "color_change", "四角+点模様の対象で変化した属性はどれか。", "COLOR", "change_type", f))
    f = [Obj(**asdict(o)) for o in base]; f[0].x, f[0].y, f[1].x, f[1].y = f[1].x, f[1].y, f[0].x, f[0].y
    raw.append(("P03", "crossing", "円+縞模様と四角+点模様は位置を交差交換したか。", "YES", "yesno", f))
    f = [Obj(**asdict(o)) for o in base]; f[2].size = 30
    raw.append(("P04", "attribute_update", "三角+十字模様の対象で変化した属性はどれか。", "SIZE", "change_type", f))
    f = [Obj(**asdict(o)) for o in base]; f[3].x, f[3].y = 1, 1
    raw.append(("P05", "hide_reappear", "ひし形+輪模様の対象は右パネルで再登場しているか。", "YES", "yesno", f))
    f_hidden = [Obj(**asdict(o)) for o in base]; f_hidden[3].hidden = True
    raw.append(("P06", "hide_reappear", "ひし形+輪模様の対象は右パネルで再登場しているか。", "NO", "yesno", f_hidden))
    f = [Obj(**asdict(o)) for o in base]; f[0].x, f[0].y = 1, 0
    raw.append(("P07", "adjacent_separate", "円+縞模様と四角+点模様は右パネルで隣接しているか。", "YES", "yesno", f))
    f = [Obj(**asdict(o)) for o in base]; f[0].x, f[0].y = 3, 3
    raw.append(("P08", "adjacent_separate", "円+縞模様と四角+点模様は右パネルで隣接しているか。", "NO", "yesno", f))
    f = [Obj(**asdict(o)) for o in base]; f[1].color = "purple"; f[2].size = 30; f[0].x = 1
    raw.append(("P09", "non_target_preserve", "ひし形+輪模様の対象は色と位置を保っているか。", "YES", "yesno", f))
    f = [Obj(**asdict(o)) for o in base]; f[2].color = "red"; f[2].x, f[2].y = 2, 1
    raw.append(("P10", "color_change_move", "三角+十字模様の対象で変化した属性はどれか。", "COLOR+POSITION", "change_type", f))
    tasks = []
    for tid, family, question, answer, answer_type, final in raw:
        tasks.append(Task(tid, family, question, answer, answer_type, [Obj(**asdict(o)) for o in base], final, "shape+pattern persistent identity"))
    return tasks


# Families whose answer signal a given condition's uniformization would
# erase, making that (family, condition) cell an invalid necessity/
# sufficiency test even though a PNG can still be rendered for it.
# shape_color_uniform forces every object to the same color in both panels,
# which destroys the COLOR-change signal that color_change/color_change_move
# questions depend on -- the same class of bug as the original
# pattern_removed/color_only issue, caught here before generation instead of
# after evaluation.
INVALID_FOR_CONDITION: dict[str, set[str]] = {
    "shape_color_uniform": {"color_change", "color_change_move"},
}

CONDITION_NOTES = {
    "core": "all four identity channels (shape, pattern, color, position) intact.",
    "pattern_removed": "pattern hidden; shape+color+position remain distinct across all 4 objects, so this tests sufficiency of the surviving channels, not pattern necessity (shape+color alone already disambiguate).",
    "identity_shuffle": "final-state shape+pattern bindings are swapped between objects; scored against the transformed identity key.",
    "color_only": "shape and pattern uniformized (circle+ring) for all 4 objects; color+position are the only remaining distinguishing channels, so this validly tests necessity of shape+pattern jointly.",
    "shape_color_uniform": "shape and color uniformized (square+red) for all 4 objects; pattern+position are the only remaining distinguishing channels, so this validly tests necessity of pattern specifically -- the complement pattern_removed could not provide alone.",
}


def main() -> None:
    for d in (TASKS, PNG, CONTROLS, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    tasks = make_tasks()
    conditions = ["core", "pattern_removed", "identity_shuffle", "color_only", "shape_color_uniform"]
    key = {}
    manifest = []
    for task in tasks:
        for condition in conditions:
            if task.family in INVALID_FOR_CONDITION.get(condition, set()):
                continue
            name = anon_name(task.task_id, condition)
            render_png(task, PNG / name, condition)
            question = task.question if condition in ("core", "identity_shuffle") else question_for_condition(task.task_id, condition, task.initial)
            key[f"{task.task_id}_{condition}"] = {
                "task_id": task.task_id,
                "family": task.family,
                "condition": condition,
                "question": question,
                "answer": answer_for_condition(task, condition),
                "original_answer": task.answer,
                "answer_semantics": "transformed_identity" if condition == "identity_shuffle" else "original",
                "answer_type": task.answer_type,
                "png": name,
                "condition_note": CONDITION_NOTES[condition],
            }
            manifest.append({"png": name, "question": question, "allowed_answers": ["A", "B", "C", "D", "YES", "NO", "COLOR", "POSITION", "SIZE", "COLOR+POSITION", "NONE"]})
        (CONTROLS / f"{task.task_id}_qonly.json").write_text(json.dumps({"task_id": task.task_id, "question": task.question, "image": None}, ensure_ascii=False, indent=2), encoding="utf-8")
    (TASKS / "tasks.json").write_text(json.dumps([asdict(t) for t in tasks], ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    (PNG / "vlm_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(tasks)} tasks and {len(manifest)} anonymized PNG inputs across {len(conditions)} conditions")


if __name__ == "__main__":
    main()
