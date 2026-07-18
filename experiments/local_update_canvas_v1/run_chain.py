"""Apply an updater's predicted commands autoregressively and retain a trace."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from generate_assets import apply_edit, render_canvas, render_slots
from score_updates import parse_edit


ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: python3 run_chain.py EPISODE REPRESENTATION updater_responses.jsonl")
    episode, rep, response_file = sys.argv[1:]
    oracle = [r for r in json.loads((ROOT / "tasks" / "oracle_trajectories.json").read_text(encoding="utf-8")) if r["episode"] == episode]
    if not oracle: raise SystemExit(f"unknown episode: {episode}")
    answers = {}
    for line in Path(response_file).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("episode") == episode: answers[int(r["step"])] = parse_edit(r)
    state = oracle[0]["before"]
    trace_dir = ROOT / "results" / f"chain_{episode}_{rep}"
    trace_dir.mkdir(parents=True,exist_ok=True)
    trace = []
    for row in oracle:
        pred = answers.get(row["step"], {"target":"__missing__","operation":"__missing__","value":"__missing__"})
        state = apply_edit(state,pred)
        image = trace_dir / f"step_{row['step']:02d}.png"
        if rep == "slots_1d": render_slots(state,image)
        else: render_canvas(state,image,shuffle=rep=="coordinate_shuffle",seed=9000+row["step"])
        trace.append({"step":row["step"],"predicted_edit":pred,"expected_edit":row["edit"],"state":state})
    (trace_dir / "trace.json").write_text(json.dumps(trace,ensure_ascii=False,indent=2),encoding="utf-8")
    print(trace_dir)


if __name__ == "__main__":
    main()
