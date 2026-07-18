"""MiniGrid-State: data generator + symbolic oracle + encodings."""

import torch


NOBJ_VOCAB = 12
NDIR = 4
DX = [1, -1, 0, 0]
DY = [0, 0, -1, 1]
P = 3


def coordfeat(G):
    """(G*G, 6): [xn, yn, x==0, y==0, x==G-1, y==G-1]."""
    xs = torch.arange(G).repeat(G)
    ys = torch.arange(G).repeat_interleave(G)
    return torch.stack(
        [
            (xs + 0.5) / G,
            (ys + 0.5) / G,
            (xs == 0).float(),
            (ys == 0).float(),
            (xs == G - 1).float(),
            (ys == G - 1).float(),
        ],
        -1,
    )


def gen_batch(n, G, L, gen):
    """Generate n episodes on a GxG grid with L moves.

    Returns:
      obj_ids: (n,P) long
      steps: list[(who, direction)] per step
      pos_hist: (n,L+1,P,2)
    """
    ids = torch.stack([torch.randperm(NOBJ_VOCAB, generator=gen)[:P] for _ in range(n)])
    cells = torch.stack([torch.randperm(G * G, generator=gen)[:P] for _ in range(n)])
    px, py = cells % G, cells // G
    hist = [torch.stack([px, py], -1).clone()]
    steps = []
    for _ in range(L):
        who = torch.randint(0, P, (n,), generator=gen)
        d = torch.randint(0, NDIR, (n,), generator=gen)
        nx = px.gather(1, who.unsqueeze(1)).squeeze(1) + torch.tensor(DX)[d]
        ny = py.gather(1, who.unsqueeze(1)).squeeze(1) + torch.tensor(DY)[d]
        inb = (nx >= 0) & (nx < G) & (ny >= 0) & (ny < G)
        occ = torch.zeros(n, dtype=torch.bool)
        for k in range(P):
            occ |= ((px[:, k] == nx) & (py[:, k] == ny) & (torch.arange(P)[k] != who)).logical_or(
                (px[:, k] == nx) & (py[:, k] == ny) & (who == k) & False
            )
        ok = inb & ~occ
        cx = torch.where(ok, nx, px.gather(1, who.unsqueeze(1)).squeeze(1))
        cy = torch.where(ok, ny, py.gather(1, who.unsqueeze(1)).squeeze(1))
        px = px.scatter(1, who.unsqueeze(1), cx.unsqueeze(1))
        py = py.scatter(1, who.unsqueeze(1), cy.unsqueeze(1))
        steps.append((who, d))
        hist.append(torch.stack([px, py], -1).clone())
    return ids, steps, torch.stack(hist, 1)


def cmd_vectors(ids, steps, hist, G, obj_emb):
    """Per-step command vectors.

    INIT commands are steps -P..-1 folded in front.
    cmd = [is_init, is_move, obj_emb(8), dir_onehot(4), coordfeat(6)]
    """
    n = ids.shape[0]
    cmds = []
    for k in range(P):
        e = obj_emb(ids[:, k])
        x, y = hist[:, 0, k, 0], hist[:, 0, k, 1]
        cf = torch.stack(
            [
                (x + 0.5) / G,
                (y + 0.5) / G,
                (x == 0).float(),
                (y == 0).float(),
                (x == G - 1).float(),
                (y == G - 1).float(),
            ],
            -1,
        )
        v = torch.cat([torch.ones(n, 1), torch.zeros(n, 1), e, torch.zeros(n, NDIR), cf], -1)
        cmds.append(v)
    for who, d in steps:
        e = obj_emb(ids.gather(1, who.unsqueeze(1)).squeeze(1))
        do = torch.nn.functional.one_hot(d, NDIR).float()
        v = torch.cat([torch.zeros(n, 1), torch.ones(n, 1), e, do, torch.zeros(n, 6)], -1)
        cmds.append(v)
    return cmds


def oracle_check():
    gen = torch.Generator().manual_seed(0)
    _, _, hist = gen_batch(1000, 5, 8, gen)
    for t in range(hist.shape[1]):
        pos = hist[:, t]
        cell = pos[..., 1] * 5 + pos[..., 0]
        assert (pos >= 0).all() and (pos < 5).all()
        for i in range(P):
            for j in range(i + 1, P):
                assert (cell[:, i] != cell[:, j]).all(), f"collision at t={t}"
    d = (hist[:, 1:] - hist[:, :-1]).abs().sum(-1)
    assert (d.sum(-1) <= 1).all()
    print("oracle OK: no collisions, moves atomic, bounds held")


if __name__ == "__main__":
    oracle_check()
