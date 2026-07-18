"""Fake-tensor contract test, including locality and checkpoint/resume."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from harness import make_all


def main():
    p=argparse.ArgumentParser(); p.add_argument("--outdir", type=Path, default=Path("results")); p.add_argument("--steps", type=int, default=50); args=p.parse_args()
    torch.manual_seed(71); args.outdir.mkdir(parents=True, exist_ok=True)
    memories=make_all(); before={name: mem.stats()["scalar_capacity"] for name, mem in memories.items()}
    assert before == {"vector":16384,"slots":16384,"canvas":16384,"sliding_kv":16384}
    for t in range(args.steps):
        h=torch.randn(256); q=torch.randn(256)
        for name, mem in memories.items():
            before_state = mem.state.clone() if name == "canvas" else None
            mem.write(h); mem.step(); out=mem.read(q); assert out.shape == (256,)
            if name == "canvas":
                changed = (mem.state != before_state).any(dim=1).sum().item()
                assert changed <= 4, f"Canvas changed {changed} cells; expected top-k locality"
    # Resume check on each representation.
    resumed={}
    for name, mem in memories.items():
        ck=args.outdir/f"{name}.pt"; mem.save(ck); clone=make_all()[name]; clone.load(ck); resumed[name]=clone.stats()==mem.stats()
    results={name: mem.stats() | {"checkpoint_resume_exact": resumed[name]} for name,mem in memories.items()}
    for name,r in results.items():
        if name in ("slots","canvas"):
            assert r["write_cells"] <= args.steps*4 and r["read_cells"] <= args.steps*4
        if name=="canvas": assert r["scalar_capacity"] == 8*8*256
    (args.outdir/"fake_contract_results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))

if __name__=="__main__": main()
