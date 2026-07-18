"""TACM Stage-1 micro experiment.

Question: do anti-cipher noise measures (cell dropout + gaussian noise)
conflict with locality and intervention selectivity of canvas writes?

Task: 6 (key,value) pairs written to a 10x10x16 canvas by a learned Writer.
Language history is then discarded; a Reader answers a query key from the
canvas alone.

Conditions:
  B  canvas, no noise
  A  canvas, cell dropout p=0.2 + gaussian sigma=0.1 during training
  C  dense vector (same capacity, no spatial structure) baseline
  D  A + separation loss on write distributions

Metrics: accuracy (clean & noisy eval), locality (top-5 mass of write
distribution), intervention selectivity (mask written cells of one pair:
accuracy drop on that pair vs. others).
"""

import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as Fn


torch.manual_seed(0)
K, V, P = 12, 12, 6
CELLS, CH = 100, 16
EMB = 16
TAU = 0.5


def episodes(n):
    keys = torch.stack([torch.randperm(K)[:P] for _ in range(n)])
    vals = torch.randint(0, V, (n, P))
    qidx = torch.randint(0, P, (n,))
    return keys, vals, qidx


class Canvas(nn.Module):
    def __init__(self):
        super().__init__()
        self.ke = nn.Embedding(K, EMB)
        self.ve = nn.Embedding(V, EMB)
        self.writer = nn.Sequential(
            nn.Linear(2 * EMB, 128),
            nn.ReLU(),
            nn.Linear(128, CELLS + CH),
        )
        self.qnet = nn.Sequential(nn.Linear(EMB, 64), nn.ReLU(), nn.Linear(64, CH))
        self.out = nn.Sequential(nn.Linear(2 * CH, 64), nn.ReLU(), nn.Linear(64, V))

    def write(self, keys, vals):
        h = torch.cat([self.ke(keys), self.ve(vals)], -1)
        w = self.writer(h)
        loc = Fn.softmax(w[..., :CELLS] / TAU, -1)
        content = w[..., CELLS:]
        canvas = torch.einsum("npc,npd->ncd", loc, content)
        return canvas, loc

    def read(self, canvas, qkey):
        q = self.qnet(self.ke(qkey))
        att = Fn.softmax((canvas @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(CH), -1)
        r = torch.einsum("nc,ncd->nd", att, canvas)
        return self.out(torch.cat([r, q], -1))


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.ke = nn.Embedding(K, EMB)
        self.ve = nn.Embedding(V, EMB)
        self.enc = nn.Sequential(
            nn.Linear(2 * EMB, 128),
            nn.ReLU(),
            nn.Linear(128, CELLS * CH),
        )
        self.out = nn.Sequential(
            nn.Linear(CELLS * CH + EMB, 256),
            nn.ReLU(),
            nn.Linear(256, V),
        )

    def forward(self, keys, vals, qkey):
        h = torch.cat([self.ke(keys), self.ve(vals)], -1)
        mem = self.enc(h).sum(1)
        return self.out(torch.cat([mem, self.ke(qkey)], -1))


def add_noise(canvas, p=0.2, sigma=0.1):
    mask = (torch.rand(canvas.shape[:2]) > p).float().unsqueeze(-1)
    return (canvas * mask) + sigma * torch.randn_like(canvas)


def train(model, noisy, steps, batch=256, lr=3e-3, dense=False, sep=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        keys, vals, qidx = episodes(batch)
        qkey = keys.gather(1, qidx.unsqueeze(1)).squeeze(1)
        tgt = vals.gather(1, qidx.unsqueeze(1)).squeeze(1)
        if dense:
            logits = model(keys, vals, qkey)
            loss = Fn.cross_entropy(logits, tgt)
        else:
            canvas, loc = model.write(keys, vals)
            if noisy:
                canvas = add_noise(canvas)
            logits = model.read(canvas, qkey)
            loss = Fn.cross_entropy(logits, tgt)
            if sep > 0:
                ov = torch.einsum("npc,nqc->npq", loc, loc)
                eye = torch.eye(P).unsqueeze(0)
                loss = loss + sep * (ov * (1 - eye)).sum(dim=(1, 2)).mean() / (P * (P - 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def evaluate(model, dense=False, n=4000):
    keys, vals, qidx = episodes(n)
    qkey = keys.gather(1, qidx.unsqueeze(1)).squeeze(1)
    tgt = vals.gather(1, qidx.unsqueeze(1)).squeeze(1)
    if dense:
        acc = (model(keys, vals, qkey).argmax(-1) == tgt).float().mean().item()
        return {"acc_clean": acc}

    canvas, loc = model.write(keys, vals)
    res = {
        "acc_clean": (model.read(canvas, qkey).argmax(-1) == tgt).float().mean().item(),
        "acc_noisy": (model.read(add_noise(canvas), qkey).argmax(-1) == tgt).float().mean().item(),
    }
    top5 = loc.topk(5, -1).values.sum(-1)
    res["locality_top5_mass"] = top5.mean().item()

    top1 = loc.argmax(-1)
    uniq = torch.tensor([len(set(row.tolist())) for row in top1]).float()
    res["unique_top1_cells_of_6"] = uniq.mean().item()

    ov = 0.0
    for i in range(P):
        for j in range(i + 1, P):
            ov += torch.minimum(loc[:, i], loc[:, j]).sum(-1).mean().item()
    res["mean_pairwise_overlap"] = ov / (P * (P - 1) / 2)

    tloc = loc.gather(1, qidx.view(-1, 1, 1).expand(-1, 1, CELLS)).squeeze(1)
    t8 = tloc.topk(8, -1).indices
    c2 = canvas.clone()
    c2.scatter_(1, t8.unsqueeze(-1).expand(-1, -1, CH), 0)
    res["acc_target_masked"] = (model.read(c2, qkey).argmax(-1) == tgt).float().mean().item()

    oidx = (qidx + 1) % P
    oloc = loc.gather(1, oidx.view(-1, 1, 1).expand(-1, 1, CELLS)).squeeze(1)
    o8 = oloc.topk(8, -1).indices
    c3 = canvas.clone()
    c3.scatter_(1, o8.unsqueeze(-1).expand(-1, -1, CH), 0)
    res["acc_other_masked"] = (model.read(c3, qkey).argmax(-1) == tgt).float().mean().item()
    res["intervention_selectivity"] = res["acc_other_masked"] - res["acc_target_masked"]
    return res


if __name__ == "__main__":
    cond, steps = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(2)
    dense = cond == "C"
    model = Dense() if dense else Canvas()
    ckpt = f"ckpt_{cond}.pt"
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt))
    model = train(
        model,
        noisy=(cond in "AD"),
        steps=steps,
        dense=dense,
        sep=(1.0 if cond == "D" else 0.0),
    )
    torch.save(model.state_dict(), ckpt)
    result = evaluate(model, dense=dense)
    print(json.dumps({cond: result}, indent=1))
    with open(f"result_{cond}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
