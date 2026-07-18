"""Training with checkpointing.

Usage:
  python mgs_train.py COND SEED STEPS
"""

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

from mgs import P, cmd_vectors, coordfeat, gen_batch
from mgs_models import make, nparams


SEP_CONDS = {"M1", "M1_ID", "M2", "M4"}


def rollout(model, cond, n, G, L, gen, train=True):
    ids, steps, hist = gen_batch(n, G, L, gen)
    cmds = cmd_vectors(ids, steps, hist, G, model.obj)
    cf = coordfeat(G)
    S = model.init_state(n, G)
    Ls, Lsep, nsup = 0.0, 0.0, 0
    mid = P + int(torch.randint(1, max(L, 2), (1,), generator=gen))
    sup_at = {P - 1, min(mid, P + L - 1), P + L - 1}
    for t, cmd in enumerate(cmds):
        S = model.step(S, cmd, G)
        if train and t in sup_at:
            ti = 0 if t < P else t - P + 1
            supervise = read_all(model, S, ids, cf, G)
            tgt = hist[:, ti, :, 1] * G + hist[:, ti, :, 0]
            Ls = Ls + F.cross_entropy(supervise.reshape(-1, G * G), tgt.reshape(-1))
            nsup += 1
            if cond in SEP_CONDS:
                pr = F.softmax(supervise, -1)
                ov = torch.einsum("npc,nqc->npq", pr, pr)
                eye = torch.eye(P).unsqueeze(0)
                Lsep = Lsep + (ov * (1 - eye)).sum(dim=(1, 2)).mean() / (P * (P - 1))
    return S, ids, hist, cf, Ls / max(nsup, 1), Lsep / max(nsup, 1)


def read_all(model, S, ids, cf, G):
    """Vectorized read for all P objects -> (n,P,cells) logits."""
    n = ids.shape[0]
    C = cf.shape[0]
    q = model.obj(ids.reshape(-1))
    if hasattr(model, "readerS"):
        Sr = S.repeat_interleave(P, 0)
        return model.read(Sr, cf, q).reshape(n, P, C)
    rep = model.cellrep(S, G).repeat_interleave(P, 0)
    return model.read(rep, cf, q).reshape(n, P, C)


def final_read(model, S, ids, cf, G):
    la = read_all(model, S, ids, cf, G)
    return [la[:, k] for k in range(P)]


def train(cond, seed, steps, batch=48, lr=3e-3):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    model = make(cond)
    ck = f"ck2_{cond}_s{seed}.pt"
    pg = f"pg2_{cond}_s{seed}.json"
    done = 0
    if os.path.exists(ck):
        st = torch.load(ck)
        model.load_state_dict(st["m"])
        done = st["done"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if os.path.exists(ck) and "o" in st:
        opt.load_state_dict(st["o"])
    gen = torch.Generator().manual_seed(seed * 1000 + done)
    t0 = time.time()
    for _ in range(steps):
        L = int(torch.randint(4, 13, (1,), generator=gen))
        S, ids, hist, cf, Ls, Lsep = rollout(model, cond, batch, 5, L, gen)
        logits = final_read(model, S, ids, cf, 5)
        Lt = sum(
            F.cross_entropy(lg, hist[:, -1, k, 1] * 5 + hist[:, -1, k, 0])
            for k, lg in enumerate(logits)
        ) / P
        loss = Lt + 1.0 * Ls + (1.0 * Lsep if cond in SEP_CONDS else 0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        done += 1
        if time.time() - t0 > 34:
            break
    torch.save({"m": model.state_dict(), "o": opt.state_dict(), "done": done}, ck)
    with open(pg, "w", encoding="utf-8") as f:
        json.dump({"done": done, "last_loss": float(loss), "params": nparams(model)}, f)
    print(cond, "seed", seed, "done", done, "loss %.3f" % float(loss), "params", nparams(model))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
