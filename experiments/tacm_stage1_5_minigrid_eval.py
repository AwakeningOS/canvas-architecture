"""Evaluation: T-ID / T-LONG / T-SIZE / zero-mem / adjacency shuffle /
interventions (Delete, Interchange, Translate) / structure metrics.

Pre-defined BEFORE seeing results:
  interchange_selectivity = acc(target answers B) + acc(others keep A) - 1
  delete_selectivity      = acc(others after delete) - acc(target after delete)

Note: supplied by the user as likely the evaluator used for TACM Stage 1.5.
"""

import json
import sys

import torch
import torch.nn.functional as F

from mgs import P, cmd_vectors, coordfeat, gen_batch
from mgs_models import make
from mgs_train import read_all


EVAL_SEED = 9999


def run_eps(model, n, G, L, gen, zero_mem=False):
    ids, steps, hist = gen_batch(n, G, L, gen)
    cmds = cmd_vectors(ids, steps, hist, G, model.obj)
    cf = coordfeat(G)
    S = model.init_state(n, G)
    for cmd in cmds:
        S = model.step(S, cmd, G)
    if zero_mem:
        S = torch.zeros_like(S)
    la = read_all(model, S, ids, cf, G)
    tgt = hist[:, -1, :, 1] * G + hist[:, -1, :, 0]
    return S, ids, hist, cf, la, tgt


def acc_of(la, tgt):
    return (la.argmax(-1) == tgt).float().mean().item()


@torch.no_grad()
def evaluate(cond, seed):
    model = make(cond)
    ck = torch.load(f"ck2_{cond}_s{seed}.pt")
    model.load_state_dict(ck["m"])
    model.eval()
    gen = torch.Generator().manual_seed(EVAL_SEED)
    R = {}

    S, ids, hist, cf5, la, tgt = run_eps(model, 300, 5, 8, gen)
    R["T-ID"] = acc_of(la, tgt)

    _, _, _, _, la0, tgt0 = run_eps(model, 200, 5, 8, gen, zero_mem=True)
    R["zero_mem"] = acc_of(la0, tgt0)

    for L in (24, 48):
        _, _, _, _, laL, tgtL = run_eps(model, 150, 5, L, gen)
        R[f"T-LONG{L}"] = acc_of(laL, tgtL)

    _, _, _, _, la7, tgt7 = run_eps(model, 150, 7, 12, gen)
    R["T-SIZE7"] = acc_of(la7, tgt7)

    pr = F.softmax(la, -1)
    top1 = pr.argmax(-1)
    uniq = torch.tensor([len(set(r.tolist())) for r in top1]).float().mean().item()
    ov = torch.einsum("npc,nqc->npq", pr, pr)
    off = (ov * (1 - torch.eye(P))).sum(dim=(1, 2)) / (P * (P - 1))
    R["unique_top1_of_3"] = uniq
    R["mean_overlap"] = off.mean().item()

    spatial = cond in ("M2", "M3", "M4")
    slots = cond in ("M1", "M1_ID", "M1_ID_LINT")
    if spatial or slots:
        k = 0
        topk = pr[:, k].topk(3, -1).indices

        S2 = S.clone()
        S2.scatter_(1, topk.unsqueeze(-1).expand(-1, -1, S.shape[-1]), 0.0)
        la_d = read_all(model, S2, ids, cf5, 5)
        R["delete_target_acc"] = acc_of(la_d[:, k : k + 1], tgt[:, k : k + 1])
        R["delete_other_acc"] = acc_of(la_d[:, 1:], tgt[:, 1:])
        R["delete_selectivity"] = R["delete_other_acc"] - R["delete_target_acc"]

        Sb = torch.roll(S, 1, 0)
        tgtb = torch.roll(tgt, 1, 0)
        idsb = torch.roll(ids, 1, 0)
        prb = torch.roll(pr, 1, 0)
        topkb = prb[:, k].topk(3, -1).indices
        S3 = S.clone()
        S3.scatter_(1, topk.unsqueeze(-1).expand(-1, -1, S.shape[-1]), 0.0)
        src = Sb.gather(1, topkb.unsqueeze(-1).expand(-1, -1, S.shape[-1]))
        S3.scatter_(1, topkb.unsqueeze(-1).expand(-1, -1, S.shape[-1]), src)

        qb = model.obj(idsb[:, 0])
        if slots:
            lg_t = model.read(S3, cf5, qb)
        else:
            lg_t = model.read(model.cellrep(S3, 5), cf5, qb)
        R["interchange_target_accB"] = (lg_t.argmax(-1) == tgtb[:, 0]).float().mean().item()
        la_i = read_all(model, S3, ids, cf5, 5)
        R["interchange_other_accA"] = acc_of(la_i[:, 1:], tgt[:, 1:])
        R["interchange_selectivity"] = (
            R["interchange_target_accB"] + R["interchange_other_accA"] - 1
        )

        if spatial:
            x0 = tgt[:, k] % 5
            occ = torch.zeros(S.shape[0], dtype=torch.bool)
            for j in range(1, P):
                occ |= tgt[:, j] == tgt[:, k] + 1
            ok = (x0 < 4) & ~occ
            S4 = S.clone()
            S4.scatter_(1, topk.unsqueeze(-1).expand(-1, -1, S.shape[-1]), 0.0)
            east = (topk + 1).clamp(max=24)
            S4.scatter_(
                1,
                east.unsqueeze(-1).expand(-1, -1, S.shape[-1]),
                S.gather(1, topk.unsqueeze(-1).expand(-1, -1, S.shape[-1])),
            )
            la_t = read_all(model, S4, ids, cf5, 5)
            R["translate_target_acc"] = (
                (la_t[:, k].argmax(-1) == tgt[:, k] + 1)[ok].float().mean().item()
            )
            R["translate_other_acc"] = acc_of(la_t[ok][:, 1:], tgt[ok][:, 1:])
            R["n_translate_valid"] = int(ok.sum())

    if cond in ("M3", "M4"):
        m2 = make(cond, shuffle_adj=True)
        m2.load_state_dict(ck["m"])
        m2.eval()
        gen2 = torch.Generator().manual_seed(EVAL_SEED)
        _, _, _, _, laS, tgtS = run_eps(m2, 300, 5, 8, gen2)
        R["shuffle_T-ID"] = acc_of(laS, tgtS)
        _, _, _, _, laS7, tgtS7 = run_eps(m2, 150, 7, 12, gen2)
        R["shuffle_T-SIZE7"] = acc_of(laS7, tgtS7)
        _, _, _, _, laSL, tgtSL = run_eps(m2, 150, 5, 24, gen2)
        R["shuffle_T-LONG24"] = acc_of(laSL, tgtSL)

    return R


if __name__ == "__main__":
    torch.set_num_threads(2)
    cond, seed = sys.argv[1], int(sys.argv[2])
    result = evaluate(cond, seed)
    with open(f"ev_{cond}_s{seed}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(cond, seed, json.dumps(result, indent=1))
