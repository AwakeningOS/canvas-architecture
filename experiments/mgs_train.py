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


SEP_CONDS = {"M1", "M1_ID", "M1_ID_LINT", "M2", "M4"}
INT_CONDS = {"M1_ID_LINT"}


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


def read_query(model, S, cf, q, G):
    """Read a single (n,EMB) query vector against state S -> (n,cells) logits."""
    if hasattr(model, "readerS"):
        return model.read(S, cf, q)
    return model.read(model.cellrep(S, G), cf, q)


def interchange_loss(model, S, ids, hist, cf, G):
    """Design-doc section 6.5 interchange intervention loss.

    Swap object k=0's region between each episode and its roll-by-1 partner,
    using the region the model's OWN read attention assigns to object k (not
    ground truth) -- the same operational definition tacm_stage1_5_minigrid_eval.py
    already uses for the post-hoc Interchange metric, so training and eval
    agree on what "the region for object k" means. Requires: reading the
    swapped-in identity (from the donor episode) recovers the donor's own
    answer; reading any other, non-swapped object recovers the recipient's
    original answer unchanged.
    """
    n = S.shape[0]
    k = 0
    la_all = read_all(model, S, ids, cf, G)
    topk = F.softmax(la_all[:, k], -1).topk(3, -1).indices

    Sb = torch.roll(S, 1, 0)
    idsb = torch.roll(ids, 1, 0)
    histb = torch.roll(hist, 1, 0)
    la_all_b = read_all(model, Sb, idsb, cf, G)
    topkb = F.softmax(la_all_b[:, k], -1).topk(3, -1).indices

    S_swap = S.clone()
    S_swap.scatter_(1, topk.unsqueeze(-1).expand(-1, -1, S.shape[-1]), 0.0)
    src = Sb.gather(1, topkb.unsqueeze(-1).expand(-1, -1, S.shape[-1]))
    S_swap.scatter_(1, topkb.unsqueeze(-1).expand(-1, -1, S.shape[-1]), src)

    tgt = hist[:, -1, :, 1] * G + hist[:, -1, :, 0]
    tgtb = histb[:, -1, :, 1] * G + histb[:, -1, :, 0]

    lg_target = read_query(model, S_swap, cf, model.obj(idsb[:, k]), G)
    L_target = F.cross_entropy(lg_target, tgtb[:, k])

    la_swap_others = read_all(model, S_swap, ids, cf, G)
    L_other = sum(F.cross_entropy(la_swap_others[:, j], tgt[:, j]) for j in range(1, ids.shape[1])) / (ids.shape[1] - 1)
    return L_target + L_other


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
        Lint = interchange_loss(model, S, ids, hist, cf, 5) if cond in INT_CONDS else 0.0
        loss = Lt + 1.0 * Ls + (1.0 * Lsep if cond in SEP_CONDS else 0.0) + (1.0 * Lint if cond in INT_CONDS else 0.0)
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
