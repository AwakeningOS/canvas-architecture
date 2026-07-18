"""Generate fixed local-update trajectories and representation-specific inputs."""

from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
GRID = 6
COLORS = {"red": "#d62728", "blue": "#1f77b4", "green": "#2ca02c", "gold": "#e69f00", "purple": "#8a3ffc"}
# Keep the original 12 IDs first so the already-blinded 6/12 object batches
# remain stable; append two new patterns to reach 20 identities.
SHAPES = ("circle", "square", "triangle", "diamond")
IDS = [f"{shape}_{pattern}" for shape in SHAPES for pattern in ("stripe", "dot", "cross")]
IDS += [f"{shape}_{pattern}" for shape in SHAPES for pattern in ("ring", "diag")]
OPERATIONS = ("move", "color", "size", "count")
DIRS = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}


def uid(episode: str, step: int, rep: str) -> str:
    return hashlib.sha256(f"local-update-v1:{episode}:{step}:{rep}".encode()).hexdigest()[:16]


def clone(state):
    return deepcopy(state)


def apply_edit(state, edit):
    """Local, deterministic state edit. Invalid commands leave state unchanged."""
    out = clone(state)
    obj = next((o for o in out if o["id"] == edit["target"]), None)
    if not obj:
        return out
    op, value = edit["operation"], edit["value"]
    if op == "move" and value in DIRS:
        dx, dy = DIRS[value]
        nx, ny = obj["x"] + dx, obj["y"] + dy
        occupied = {(o["x"], o["y"]) for o in out if o["id"] != obj["id"]}
        if 0 <= nx < GRID and 0 <= ny < GRID and (nx, ny) not in occupied:
            obj["x"], obj["y"] = nx, ny
    elif op == "color" and value in COLORS:
        obj["color"] = value
    elif op == "size" and value in ("small", "large"):
        obj["size"] = value
    elif op == "count" and str(value).isdigit() and 1 <= int(value) <= 4:
        obj["count"] = int(value)
    return out


def select_target_phrase(state, rng):
    """Return a target identity plus an instruction phrase that does not name it."""
    ordered = sorted(state, key=lambda o: (o["y"], o["x"]))
    candidates = [
        (ordered[0]["id"], "左上に最も近い対象"),
        (ordered[-1]["id"], "右下に最も近い対象"),
        (max(state, key=lambda o: (o["x"], -o["y"]))["id"], "盤面で最も右にある対象"),
    ]
    # Relation form requires reading the anchor's actual position.
    by_pos = {(o["x"], o["y"]): o for o in state}
    for anchor in state:
        neighbor = by_pos.get((anchor["x"] + 1, anchor["y"]))
        if neighbor:
            candidates.append((neighbor["id"], f"{anchor['id']} のすぐ右にいる対象"))
    return rng.choice(candidates)


def instruction(edit, target_phrase):
    op, value = edit["operation"], edit["value"]
    jp = {"right": "右", "left": "左", "up": "上", "down": "下", "small": "小", "large": "大"}
    if op == "move":
        return f"{target_phrase} を {jp[value]}へ1マス移動"
    if op == "color":
        return f"{target_phrase} の色を {value} に変更"
    if op == "size":
        return f"{target_phrase} を {jp[value]}さに変更"
    return f"{target_phrase} の数量を {value} に変更"


def make_episode(nobj, nsteps, seed):
    rng = random.Random(seed)
    cells = [(x, y) for y in range(GRID) for x in range(GRID)]
    rng.shuffle(cells)
    state = []
    for i, ident in enumerate(IDS[:nobj]):
        x, y = cells[i]
        state.append({"id": ident, "x": x, "y": y, "color": list(COLORS)[i % len(COLORS)], "size": "small" if i % 2 else "large", "count": 1 + i % 4})
    rows = []
    for step in range(nsteps):
        before = clone(state)
        target, target_phrase = select_target_phrase(state, rng)
        op = rng.choice(OPERATIONS)
        if op == "move":
            mover = next(o for o in state if o["id"] == target)
            valid = [d for d, (dx, dy) in DIRS.items() if 0 <= mover["x"] + dx < GRID and 0 <= mover["y"] + dy < GRID and (mover["x"] + dx, mover["y"] + dy) not in {(o["x"], o["y"]) for o in state if o["id"] != target}]
            if not valid:
                op = "count"
                value = str(1 + rng.randrange(4))
            else:
                value = rng.choice(valid)
        elif op == "color":
            old = next(o for o in state if o["id"] == target)["color"]
            value = rng.choice([c for c in COLORS if c != old])
        elif op == "size":
            old = next(o for o in state if o["id"] == target)["size"]
            value = "large" if old == "small" else "small"
        else:
            old = next(o for o in state if o["id"] == target)["count"]
            value = str(1 + (old % 4))
        edit = {"target": target, "operation": op, "value": value}
        state = apply_edit(state, edit)
        rows.append({"step": step, "before": before, "edit": edit, "instruction": instruction(edit, target_phrase), "after": clone(state)})
    return rows


def shape_pattern(draw, obj, cx, cy, r):
    fill, outline = COLORS[obj["color"]], "#1c1c1c"
    shape, pattern = obj["id"].split("_")
    if shape == "circle": draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=fill, outline=outline, width=2)
    elif shape == "square": draw.rectangle((cx-r, cy-r, cx+r, cy+r), fill=fill, outline=outline, width=2)
    elif shape == "triangle": draw.polygon([(cx,cy-r),(cx-r,cy+r),(cx+r,cy+r)], fill=fill, outline=outline)
    else: draw.polygon([(cx,cy-r),(cx-r,cy),(cx,cy+r),(cx+r,cy)], fill=fill, outline=outline)
    if pattern == "stripe":
        for dy in range(-r + 4, r, 7): draw.line((cx-r+2, cy+dy, cx+r-2, cy+dy), fill="white", width=2)
    elif pattern == "dot":
        for dx, dy in ((-6,-6),(6,-6),(-6,6),(6,6)): draw.ellipse((cx+dx-2,cy+dy-2,cx+dx+2,cy+dy+2), fill="white")
    elif pattern == "cross":
        draw.line((cx-r+4,cy,cx+r-4,cy), fill="white", width=3); draw.line((cx,cy-r+4,cx,cy+r-4), fill="white", width=3)
    elif pattern == "ring":
        draw.ellipse((cx-r//2,cy-r//2,cx+r//2,cy+r//2), outline="white", width=3)
    else:
        draw.line((cx-r+4,cy+r-4,cx+r-4,cy-r+4), fill="white", width=3)


def render_canvas(state, out, shuffle=False, seed=0):
    cell = 72
    img = Image.new("RGB", (GRID*cell+2, GRID*cell+2), "#f7f7f3")
    d = ImageDraw.Draw(img)
    for i in range(GRID+1):
        d.line((i*cell, 0, i*cell, GRID*cell), fill="#c5c5c0")
        d.line((0, i*cell, GRID*cell, i*cell), fill="#c5c5c0")
    cells = [(x,y) for y in range(GRID) for x in range(GRID)]
    shown = cells[:]
    if shuffle:
        random.Random(seed).shuffle(shown)
    mapped = dict(zip(cells, shown))
    for o in state:
        sx, sy = mapped[(o["x"], o["y"])]
        shape_pattern(d, o, sx*cell+cell//2, sy*cell+cell//2, 19 if o["size"] == "small" else 26)
        for k in range(o["count"]): d.ellipse((sx*cell+5+k*6, sy*cell+5, sx*cell+9+k*6, sy*cell+9), fill="#202020")
    img.save(out)


def render_slots(state, out):
    cols, cw, ch = 4, 150, 98
    rows = (len(state) + cols - 1) // cols
    img = Image.new("RGB", (cols*cw, rows*ch), "#f7f7f3")
    d = ImageDraw.Draw(img)
    for i, o in enumerate(state):
        x, y = (i % cols)*cw, (i // cols)*ch
        d.rectangle((x+2,y+2,x+cw-3,y+ch-3), outline="#b8b8b0", width=2)
        shape_pattern(d, o, x+38, y+43, 16 if o["size"] == "small" else 22)
        # A separate coordinate marker preserves capacity without a common map.
        for gy in range(GRID):
            for gx in range(GRID):
                c = "#343434" if (gx,gy)==(o["x"],o["y"]) else "#deded8"
                d.rectangle((x+82+gx*8,y+17+gy*8,x+87+gx*8,y+22+gy*8), fill=c)
        for k in range(o["count"]): d.ellipse((x+12+k*7,y+78,x+16+k*7,y+82),fill="#202020")
    img.save(out)


def main():
    for name in ("tasks", "inputs_canvas", "inputs_slots", "inputs_shuffle", "controls", "vlm_batches", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    all_rows, manifest = [], []
    for nobj, nsteps in ((6,5),(12,10),(20,20)):
        episode = f"n{nobj}_t{nsteps}"
        for row in make_episode(nobj, nsteps, 7100+nobj):
            all_rows.append({"episode": episode, **row})
            for rep, folder in (("canvas_2d","inputs_canvas"),("slots_1d","inputs_slots"),("coordinate_shuffle","inputs_shuffle")):
                name = uid(episode, row["step"], rep) + ".png"
                path = ROOT / folder / name
                if rep == "slots_1d": render_slots(row["before"], path)
                else: render_canvas(row["before"], path, shuffle=rep=="coordinate_shuffle", seed=9000+row["step"])
                manifest.append({"png": name, "representation": rep, "episode": episode, "step": row["step"], "instruction": row["instruction"]})
            (ROOT / "controls" / f"{uid(episode,row['step'],'text_table')}.json").write_text(json.dumps({"episode":episode,"step":row["step"],"state":row["before"],"instruction":row["instruction"]},ensure_ascii=False,indent=2),encoding="utf-8")
    (ROOT / "tasks" / "oracle_trajectories.json").write_text(json.dumps(all_rows,ensure_ascii=False,indent=2),encoding="utf-8")
    (ROOT / "vlm_batches" / "visual_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"episodes=3 steps={len(all_rows)} visual_inputs={len(manifest)}")


if __name__ == "__main__":
    main()
