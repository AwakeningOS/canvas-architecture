"""TACM Stage 1.6 CPU scout experiment.

Minimal REL-only test:
  - CPU only
  - G=4, P=3 via the existing MiniGrid-State generator
  - compare M1 vs M4, one seed, max 2000 steps
  - evaluate at 500/1000/2000 on ID and TRANSLATE
  - question-only baseline
  - M4 adjacency shuffle check

This intentionally reuses mgs.py and mgs_models.py rather than replacing the
Stage 1.5 scaffold.
"""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mgs import NOBJ_VOCAB, P, cmd_vectors, coordfeat, gen_batch
from mgs_models import make, nparams
from mgs_train import read_all


REL_NAMES = ["left", "right", "above", "below", "adjacent"]
CHECKPOINTS = [500, 1000, 2000]


def rel_label(pos, a, b, rel):
    ax, ay = pos[:, a, 0], pos[:, a, 1]
    bx, by = pos[:, b, 0], pos[:, b, 1]
    if rel == 0:
        return ax < bx
    if rel == 1:
        return ax > bx
    if rel == 2:
        return ay < by
    if rel == 3:
        return ay > by
    if rel == 4:
        return (ax - bx).abs() + (ay - by).abs() == 1
    raise ValueError(rel)


def sample_queries(hist, gen, balance=True):
    n = hist.shape[0]
    final = hist[:, -1]
    qa = torch.empty(n, dtype=torch.long)
    qb = torch.empty(n, dtype=torch.long)
    qr = torch.empty(n, dtype=torch.long)
    y = torch.empty(n, dtype=torch.float32)
    for i in range(n):
        if balance:
            rel_fixed = i % len(REL_NAMES)
            want = bool((i // len(REL_NAMES)) % 2)
        else:
            rel_fixed = None
            want = None
        for _ in range(200):
            a = int(torch.randint(0, P, (1,), generator=gen))
            b = int(torch.randint(0, P - 1, (1,), generator=gen))
            if b >= a:
                b += 1
            rel = rel_fixed if rel_fixed is not None else int(torch.randint(0, len(REL_NAMES), (1,), generator=gen))
            lab = bool(rel_label(final[i : i + 1], a, b, rel)[0])
            if want is None or lab == want:
                qa[i], qb[i], qr[i], y[i] = a, b, rel, float(lab)
                break
        else:
            qa[i], qb[i], qr[i] = 0, 1, 0
            y[i] = float(rel_label(final[i : i + 1], 0, 1, 0)[0])
    perm = torch.randperm(n, generator=gen)
    return qa[perm], qb[perm], qr[perm], y[perm]


def shiftable_batch(n, G, L, gen):
    ids, steps, hist = gen_batch(n, G, L, gen)
    shifted = hist.clone()
    ok_count = 0
    for i in range(n):
        xs = hist[i, ..., 0]
        ys = hist[i, ..., 1]
        dx_min, dx_max = int(-xs.min()), int(G - 1 - xs.max())
        dy_min, dy_max = int(-ys.min()), int(G - 1 - ys.max())
        choices = [(dx, dy) for dx in range(dx_min, dx_max + 1) for dy in range(dy_min, dy_max + 1) if dx or dy]
        if choices:
            dx, dy = choices[int(torch.randint(0, len(choices), (1,), generator=gen))]
            shifted[i, ..., 0] += dx
            shifted[i, ..., 1] += dy
            ok_count += 1
    return ids, steps, shifted, ok_count


class RelWrapper(nn.Module):
    def __init__(self, cond, shuffle_adj=False):
        super().__init__()
        self.cond = cond
        self.core = make(cond, shuffle_adj=shuffle_adj)
        self.head = nn.Sequential(nn.Linear(2 * 2 + len(REL_NAMES), 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, ids, steps, hist, G):
        cmds = cmd_vectors(ids, steps, hist, G, self.core.obj)
        S = self.core.init_state(ids.shape[0], G)
        for cmd in cmds:
            S = self.core.step(S, cmd, G)
        return S

    def forward(self, ids, steps, hist, G, qa, qb, qr):
        S = self.encode(ids, steps, hist, G)
        cf = coordfeat(G)
        la = read_all(self.core, S, ids, cf, G)
        pr = F.softmax(la, -1)
        coords = cf[:, :2]
        exp_xy = torch.einsum("npc,cd->npd", pr, coords)
        ax = exp_xy[torch.arange(ids.shape[0]), qa]
        bx = exp_xy[torch.arange(ids.shape[0]), qb]
        ro = F.one_hot(qr, len(REL_NAMES)).float()
        return self.head(torch.cat([ax, bx, ro], -1)).squeeze(-1)


class QuestionOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.obj = nn.Embedding(NOBJ_VOCAB, 8)
        self.head = nn.Sequential(nn.Linear(8 + 8 + len(REL_NAMES), 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, ids, steps, hist, G, qa, qb, qr):
        a = self.obj(ids[torch.arange(ids.shape[0]), qa])
        b = self.obj(ids[torch.arange(ids.shape[0]), qb])
        ro = F.one_hot(qr, len(REL_NAMES)).float()
        return self.head(torch.cat([a, b, ro], -1)).squeeze(-1)


def batch(n, G, L, gen, translate=False):
    if translate:
        ids, steps, hist, _ = shiftable_batch(n, G, L, gen)
    else:
        ids, steps, hist = gen_batch(n, G, L, gen)
    qa, qb, qr, y = sample_queries(hist, gen, balance=True)
    return ids, steps, hist, qa, qb, qr, y


@torch.no_grad()
def eval_model(model, n, G, L, seed, translate=False):
    gen = torch.Generator().manual_seed(seed)
    ids, steps, hist, qa, qb, qr, y = batch(n, G, L, gen, translate=translate)
    logits = model(ids, steps, hist, G, qa, qb, qr)
    pred = (torch.sigmoid(logits) >= 0.5).float()
    return (pred == y).float().mean().item()


def train_one(cond, outdir, seed=0, max_steps=2000, time_limit_sec=2400):
    torch.manual_seed(seed)
    random.seed(seed)
    model = QuestionOnly() if cond == "QONLY" else RelWrapper(cond)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(seed * 1000 + 16)
    t0 = time.time()
    rows = []
    step_times = []
    last_eval = 0
    for step in range(1, max_steps + 1):
        s0 = time.time()
        ids, steps, hist, qa, qb, qr, y = batch(48, 4, int(torch.randint(4, 9, (1,), generator=gen)), gen)
        logits = model(ids, steps, hist, 4, qa, qb, qr)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step_times.append(time.time() - s0)
        if step in CHECKPOINTS:
            last_eval = step
            row = {
                "cond": cond,
                "seed": seed,
                "step": step,
                "loss": float(loss),
                "id_acc": eval_model(model, 800, 4, 8, 9000 + step, translate=False),
                "translate_acc": eval_model(model, 800, 4, 8, 10000 + step, translate=True),
                "params": nparams(model.core) + sum(p.numel() for p in model.head.parameters())
                if hasattr(model, "core")
                else sum(p.numel() for p in model.parameters()),
                "elapsed_sec": time.time() - t0,
                "mean_step_sec": sum(step_times) / len(step_times),
            }
            if cond == "M4":
                shuf = RelWrapper("M4", shuffle_adj=True)
                shuf.load_state_dict(model.state_dict())
                row["shuffle_id_acc"] = eval_model(shuf, 800, 4, 8, 11000 + step, translate=False)
            rows.append(row)
            torch.save({"model": model.state_dict(), "step": step, "cond": cond, "seed": seed}, outdir / f"ck_{cond}_s{seed}_{step}.pt")
            write_rows(outdir / "results.csv", rows, append=True)
            rows = []
        if time.time() - t0 > time_limit_sec:
            break
    return last_eval


def write_rows(path, rows, append=False):
    if not rows:
        return
    fields = [
        "cond",
        "seed",
        "step",
        "loss",
        "id_acc",
        "translate_acc",
        "shuffle_id_acc",
        "params",
        "elapsed_sec",
        "mean_step_sec",
    ]
    exists = path.exists()
    with path.open("a" if append else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not append or not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(outdir):
    rows = list(csv.DictReader((outdir / "results.csv").open()))
    final = [r for r in rows if r["step"] == "2000"]
    by = {r["cond"]: r for r in final}
    verdict = "判定不能"
    reason = "2000ステップの最終評価が不足している。"
    if "M1" in by and "M4" in by:
        m1_id, m4_id = float(by["M1"]["id_acc"]), float(by["M4"]["id_acc"])
        m1_tr, m4_tr = float(by["M1"]["translate_acc"]), float(by["M4"]["translate_acc"])
        if m1_id < 0.8 and m4_id < 0.8:
            verdict = "判定不能"
            reason = "2000ステップで両モデルともID精度80%未満。"
        elif m4_id <= m1_id - 0.10 and m4_tr <= m1_tr - 0.10:
            verdict = "生存反応なし"
            reason = "M4がID・TRANSLATEともM1に10ポイント以上負けた。"
        elif m4_tr >= m1_tr or abs(m4_tr - m1_tr) <= 0.05:
            verdict = "生存反応あり"
            reason = "M4がTRANSLATEでM1と同等以上、または5ポイント以内まで接近した。"
        else:
            verdict = "判定不能"
            reason = "事前判定条件のどれにも明確には入らない。"
    with (outdir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# TACM Stage 1.6 CPU Scout Summary\n\n")
        f.write(f"- Verdict: **{verdict}**\n")
        f.write(f"- Reason: {reason}\n")
        f.write("- Scope: REL-only, CPU, 4x4, P=3, M1 vs M4, QONLY baseline, one seed.\n")
        f.write("- Checkpoints: 500, 1000, 2000 steps.\n")
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--time-limit-sec", type=int, default=2400)
    args = ap.parse_args()
    torch.set_num_threads(2)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_id": "TACM-Stage1.6-CPU-Scout",
                "seed": args.seed,
                "conditions": ["QONLY", "M1", "M4"],
                "task": "REL-only binary questions",
                "grid": 4,
                "objects": P,
                "max_steps": args.max_steps,
                "time_limit_sec": args.time_limit_sec,
                "checkpoints": CHECKPOINTS,
                "cpu_only": True,
            },
            f,
            indent=2,
        )
    (outdir / "amendments.md").write_text(
        "# Amendments\n\n"
        "- P=3 was kept from the existing Stage 1.5 code to avoid a larger rewrite.\n"
        "- REL readout uses expected coordinates from the existing pointer reader plus a binary relation head.\n"
        "- v1 fix: YES/NO balancing is enforced within each REL type so the question-only baseline cannot exploit relation-type base rates.\n",
        encoding="utf-8",
    )
    for cond in ("QONLY", "M1", "M4"):
        train_one(cond, outdir, seed=args.seed, max_steps=args.max_steps, time_limit_sec=args.time_limit_sec)
    verdict = summarize(outdir)
    print("VERDICT", verdict)


if __name__ == "__main__":
    main()
