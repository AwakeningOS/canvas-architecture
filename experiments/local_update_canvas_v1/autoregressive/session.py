"""Blind autoregressive local-update session gateway.

The evaluator receives only its own rendered current state and one instruction.
The oracle trajectory is retained by the gateway for later scoring.
"""

from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
GRID = 6
COLORS = {"red":"#d62728","blue":"#1f77b4","green":"#2ca02c","gold":"#e69f00","purple":"#8a3ffc"}
SHAPES = ("circle","square","triangle","diamond")
IDS = [f"{s}_{p}" for s in SHAPES for p in ("stripe","dot","cross")]
IDS += [f"{s}_{p}" for s in SHAPES for p in ("ring","diag")]
DIRS = {"right":(1,0),"left":(-1,0),"up":(0,-1),"down":(0,1)}


def clone(x): return deepcopy(x)


def apply(state, edit):
    out = clone(state)
    obj = next((o for o in out if o["id"] == edit.get("target")), None)
    if not obj: return out
    op, value = edit.get("operation"), str(edit.get("value"))
    if op == "move" and value in DIRS:
        dx,dy=DIRS[value]; nx,ny=obj["x"]+dx,obj["y"]+dy
        occupied={(o["x"],o["y"]) for o in out if o["id"] != obj["id"]}
        if 0 <= nx < GRID and 0 <= ny < GRID and (nx,ny) not in occupied: obj["x"],obj["y"] = nx,ny
    elif op == "color" and value in COLORS: obj["color"] = value
    elif op == "size" and value in ("small","large"): obj["size"] = value
    elif op == "count" and value.isdigit() and 1 <= int(value) <= 4: obj["count"] = int(value)
    return out


def phrase(state, rng):
    ordered=sorted(state,key=lambda o:(o["y"],o["x"]))
    choices=[(ordered[0]["id"],"左上に最も近い対象"),(ordered[-1]["id"],"右下に最も近い対象"),(max(state,key=lambda o:(o["x"],-o["y"]))["id"],"盤面で最も右にある対象")]
    bypos={(o["x"],o["y"]):o for o in state}
    for a in state:
        b=bypos.get((a["x"]+1,a["y"]))
        if b: choices.append((b["id"],f"{a['id']} のすぐ右にいる対象"))
    return rng.choice(choices)


def text(target, op, value, label):
    jp={"right":"右","left":"左","up":"上","down":"下","small":"小","large":"大"}
    if op=="move": return f"{label} を {jp[value]}へ1マス移動"
    if op=="color": return f"{label} の色を {value} に変更"
    if op=="size": return f"{label} を {jp[value]}さに変更"
    return f"{label} の数量を {value} に変更"


def oracle(n, steps, seed):
    rng=random.Random(seed); cells=[(x,y) for y in range(GRID) for x in range(GRID)]; rng.shuffle(cells)
    state=[]
    for i,ident in enumerate(IDS[:n]):
        x,y=cells[i]; state.append({"id":ident,"x":x,"y":y,"color":list(COLORS)[i%5],"size":"large" if i%2==0 else "small","count":1+i%4})
    rows=[]
    for step in range(steps):
        before=clone(state); target,label=phrase(state,rng); op=rng.choice(("move","color","size","count"))
        obj=next(o for o in state if o["id"]==target)
        if op=="move":
            valid=[d for d,(dx,dy) in DIRS.items() if 0<=obj["x"]+dx<GRID and 0<=obj["y"]+dy<GRID and (obj["x"]+dx,obj["y"]+dy) not in {(o["x"],o["y"]) for o in state if o["id"]!=target}]
            if valid: value=rng.choice(valid)
            else: op="count"; value=str(1+obj["count"]%4)
        elif op=="color": value=rng.choice([c for c in COLORS if c!=obj["color"]])
        elif op=="size": value="small" if obj["size"]=="large" else "large"
        else: value=str(1+obj["count"]%4)
        edit={"target":target,"operation":op,"value":value}; state=apply(state,edit)
        rows.append({"before":before,"after":clone(state),"edit":edit,"instruction":text(target,op,value,label)})
    return rows


def draw_obj(d,o,cx,cy,r):
    fill=COLORS[o["color"]]; shape,pat=o["id"].split("_")
    if shape=="circle": d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=fill,outline="#111",width=2)
    elif shape=="square": d.rectangle((cx-r,cy-r,cx+r,cy+r),fill=fill,outline="#111",width=2)
    elif shape=="triangle": d.polygon([(cx,cy-r),(cx-r,cy+r),(cx+r,cy+r)],fill=fill,outline="#111")
    else: d.polygon([(cx,cy-r),(cx-r,cy),(cx,cy+r),(cx+r,cy)],fill=fill,outline="#111")
    if pat=="stripe":
        for y in range(-r+4,r,7): d.line((cx-r+2,cy+y,cx+r-2,cy+y),fill="white",width=2)
    elif pat=="dot":
        for dx,dy in ((-6,-6),(6,-6),(-6,6),(6,6)): d.ellipse((cx+dx-2,cy+dy-2,cx+dx+2,cy+dy+2),fill="white")
    elif pat=="cross": d.line((cx-r+3,cy,cx+r-3,cy),fill="white",width=3); d.line((cx,cy-r+3,cx,cy+r-3),fill="white",width=3)
    elif pat=="ring": d.ellipse((cx-r//2,cy-r//2,cx+r//2,cy+r//2),outline="white",width=3)
    else: d.line((cx-r+3,cy+r-3,cx+r-3,cy-r+3),fill="white",width=3)


def render(state, path, rep, step):
    if rep=="text_table":
        path.with_suffix(".json").write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf-8"); return path.with_suffix(".json")
    if rep=="slots_1d":
        cols,cw,ch=4,150,96; rows=(len(state)+cols-1)//cols; img=Image.new("RGB",(cols*cw,rows*ch),"#f7f7f3"); d=ImageDraw.Draw(img)
        for i,o in enumerate(state):
            x,y=(i%cols)*cw,(i//cols)*ch; d.rectangle((x+2,y+2,x+cw-3,y+ch-3),outline="#bbb",width=2); draw_obj(d,o,x+37,y+42,16 if o["size"]=="small" else 22)
            for gy in range(GRID):
                for gx in range(GRID): d.rectangle((x+82+gx*8,y+16+gy*8,x+87+gx*8,y+21+gy*8),fill="#222" if (gx,gy)==(o["x"],o["y"]) else "#ddd")
        img.save(path); return path
    cell=72; img=Image.new("RGB",(GRID*cell+2,GRID*cell+2),"#f7f7f3"); d=ImageDraw.Draw(img)
    for i in range(GRID+1): d.line((i*cell,0,i*cell,GRID*cell),fill="#c5c5c0"); d.line((0,i*cell,GRID*cell,i*cell),fill="#c5c5c0")
    cells=[(x,y) for y in range(GRID) for x in range(GRID)]; shown=cells[:]
    if rep=="coordinate_shuffle": random.Random(4000+step).shuffle(shown)
    mapping=dict(zip(cells,shown))
    for o in state:
        x,y=mapping[(o["x"],o["y"])]; draw_obj(d,o,x*cell+cell//2,y*cell+cell//2,18 if o["size"]=="small" else 25)
        for k in range(o["count"]): d.ellipse((x*cell+5+k*6,y*cell+5,x*cell+9+k*6,y*cell+9),fill="#222")
    img.save(path); return path


def load(name): return json.loads((ROOT/"sessions"/f"{name}.json").read_text(encoding="utf-8"))
def save(name,x): (ROOT/"sessions"/f"{name}.json").write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")


def init(a):
    rows=oracle(a.objects,a.steps,a.seed); session={"name":a.name,"representation":a.representation,"oracle":rows,"pred":rows[0]["before"],"cursor":0,"log":[]}
    save(a.name,session); print(json.dumps({"session":a.name,"steps":a.steps,"objects":a.objects}))


def next_step(a):
    s=load(a.name); i=s["cursor"]
    if i>=len(s["oracle"]): print(json.dumps({"done":True})); return
    out=ROOT/"sessions"/f"{a.name}_{i:03d}.png"; path=render(s["pred"],out,s["representation"],i)
    print(json.dumps({"done":False,"step":i,"input_path":str(path.resolve()),"instruction":s["oracle"][i]["instruction"]},ensure_ascii=False))


def submit(a):
    s=load(a.name); i=s["cursor"]
    if i>=len(s["oracle"]): raise SystemExit("session complete")
    edit=json.loads(a.edit); edit={"target":str(edit.get("target","")),"operation":str(edit.get("operation","")),"value":str(edit.get("value",""))}
    before=clone(s["pred"]); s["pred"]=apply(s["pred"],edit); truth=s["oracle"][i]
    s["log"].append({"step":i,"pred_edit":edit,"truth_edit":truth["edit"],"pred_after":clone(s["pred"]),"oracle_after":truth["after"]})
    s["cursor"]+=1; save(a.name,s); print(json.dumps({"accepted":True,"next_step":s["cursor"]}))


def report(a):
    s=load(a.name); rows=s["log"]; exact=[r["pred_edit"]==r["truth_edit"] for r in rows]
    hamming=[]; prefix=len(rows)
    for i,r in enumerate(rows):
        got={o["id"]:o for o in r["pred_after"]}; want={o["id"]:o for o in r["oracle_after"]}
        hamming.append(sum(got[k]!=want[k] for k in want))
        if prefix==len(rows) and hamming[-1]: prefix=i
    print(json.dumps({"steps":len(rows),"exact_edit_accuracy":sum(exact)/len(rows) if rows else 0,"final_wrong_objects":hamming[-1] if hamming else 0,"max_wrong_objects":max(hamming,default=0),"correct_prefix_steps":prefix,"log":rows},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("init"); q.add_argument("name"); q.add_argument("representation",choices=("canvas_2d","slots_1d","coordinate_shuffle","text_table")); q.add_argument("--objects",type=int,default=20); q.add_argument("--steps",type=int,default=20); q.add_argument("--seed",type=int,default=811)
    for cmd in ("next","report"):
        q=sub.add_parser(cmd); q.add_argument("name")
    q=sub.add_parser("submit"); q.add_argument("name"); q.add_argument("--edit",required=True)
    a=p.parse_args(); {"init":init,"next":next_step,"submit":submit,"report":report}[a.cmd](a)


if __name__=="__main__": main()
