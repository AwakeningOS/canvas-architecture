"""Wire fake h_t through each memory condition and record comparable stats."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from harness import make_all
from state_task import frozen_suite, generate


def encode(event):
    # Deterministic placeholder only. Replace with the frozen backbone adapter.
    h=torch.zeros(256); h[event.target % 64] = 1; h[64 + event.value] = 1; h[128 + (hash(event.kind) % 64)] = 1
    return h


def main():
    out=Path("results"); out.mkdir(exist_ok=True); records=[]
    for spec in frozen_suite():
        _, events, _ = generate(spec["objects"], spec["updates"], spec["seed"])
        memories=make_all()
        for event in events:
            h=encode(event)
            for mem in memories.values(): mem.write(h); mem.step(); mem.read(h)
        for name,mem in memories.items(): records.append(spec | {"memory":name} | mem.stats())
    (out/"suite_smoke.json").write_text(json.dumps(records,indent=2))
    assert len(records)==len(frozen_suite())*4
    print(f"wrote {len(records)} records")

if __name__=="__main__": main()
