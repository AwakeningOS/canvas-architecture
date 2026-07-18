"""Models M0-M4.

Unified pointer reader: score per cell from
[state_repr(cell), coordfeat(cell), obj_emb] -> softmax over cells.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mgs import NDIR, NOBJ_VOCAB, coordfeat


CH = 12
EMB = 8
CMD = 2 + EMB + NDIR + 6


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.obj = nn.Embedding(NOBJ_VOCAB, EMB)
        self.reader = nn.Sequential(nn.Linear(CH + 6 + EMB, 48), nn.ReLU(), nn.Linear(48, 1))

    def read(self, cellrep, cf, q):
        """cellrep (n,C,CH), cf (C,6), q (n,EMB) -> logits over C cells."""
        n, C, _ = cellrep.shape
        x = torch.cat(
            [cellrep, cf.unsqueeze(0).expand(n, -1, -1), q.unsqueeze(1).expand(-1, C, -1)],
            -1,
        )
        return self.reader(x).squeeze(-1)


class M0(Base):
    def __init__(self):
        super().__init__()
        self.up = nn.Sequential(nn.Linear(300 + CMD, 96), nn.ReLU(), nn.Linear(96, 300))
        self.proj = nn.Linear(300, CH)

    def init_state(self, n, G):
        return torch.zeros(n, 300)

    def step(self, S, cmd, G):
        return S + self.up(torch.cat([S, cmd], -1))

    def cellrep(self, S, G):
        return self.proj(S).unsqueeze(1).expand(-1, G * G, -1)


class M1(Base):
    NS = 25

    def __init__(self):
        super().__init__()
        self.slot_id = nn.Parameter(torch.randn(self.NS, 8) * 0.3)
        self.wloc = nn.Sequential(nn.Linear(CH + 8 + CMD, 48), nn.ReLU(), nn.Linear(48, 1))
        self.wval = nn.Sequential(nn.Linear(CH + CMD, 48), nn.ReLU(), nn.Linear(48, CH))
        self.qnet = nn.Sequential(nn.Linear(EMB, 32), nn.ReLU(), nn.Linear(32, CH))
        self.readerS = nn.Sequential(nn.Linear(CH + 6 + EMB, 48), nn.ReLU(), nn.Linear(48, 1))

    def init_state(self, n, G):
        return torch.zeros(n, self.NS, CH)

    def step(self, S, cmd, G):
        n = S.shape[0]
        x = torch.cat(
            [S, self.slot_id.unsqueeze(0).expand(n, -1, -1), cmd.unsqueeze(1).expand(-1, self.NS, -1)],
            -1,
        )
        a = F.softmax(self.wloc(x).squeeze(-1) / 0.5, -1)
        v = self.wval(torch.cat([S, cmd.unsqueeze(1).expand(-1, self.NS, -1)], -1))
        self._last_wdist = a
        return S + a.unsqueeze(-1) * v

    def cellrep(self, S, G):
        return S

    def read(self, S, cf, q):
        n = S.shape[0]
        C = cf.shape[0]
        qa = F.softmax((S @ self.qnet(q).unsqueeze(-1)).squeeze(-1) / 2.0, -1)
        r = torch.einsum("ns,nsc->nc", qa, S)
        self._last_rdist = qa
        x = torch.cat(
            [r.unsqueeze(1).expand(-1, C, -1), cf.unsqueeze(0).expand(n, -1, -1), q.unsqueeze(1).expand(-1, C, -1)],
            -1,
        )
        return self.readerS(x).squeeze(-1)


class M1ID(Base):
    """M1 with an architecturally-enforced persistent-ID / mutable-state split.

    Stage 1.5 found M1 (plain slots + separation loss) beat M4 (2D conv
    Canvas) on T-ID/T-LONG/T-SIZE, but both had negative Interchange
    selectivity: transplanting an object's region into another episode did
    not carry that object's state with it. The working hypothesis (see
    docs/CANVAS_VS_VECTOR_DECISION_MEMO.md and the user's post-Stage-1.6
    direction) is that portability needs an explicit persistent-identity
    channel separated from mutable attributes, and that this separation --
    not 2D geometry -- is what Canvas's intervention advantage was actually
    standing in for.

    Implementation: each slot's CH-wide vector is split into a leading
    ID_CH-wide sub-vector and a trailing STATE_CH-wide sub-vector. The
    identity sub-vector is only ever written on INIT commands (gated by
    `cmd`'s is_init flag); MOVE commands can only write the state
    sub-vector. This is enforced by construction, not by a loss term, so a
    slot's identity channels are provably frozen once written, unlike in
    plain M1 where the same value-writer network can overwrite anything
    every step.
    """

    NS = 25
    ID_CH = 4
    STATE_CH = CH - ID_CH

    def __init__(self):
        super().__init__()
        self.slot_id = nn.Parameter(torch.randn(self.NS, 8) * 0.3)
        self.wloc = nn.Sequential(nn.Linear(CH + 8 + CMD, 48), nn.ReLU(), nn.Linear(48, 1))
        self.wid = nn.Sequential(nn.Linear(CMD, 32), nn.ReLU(), nn.Linear(32, self.ID_CH))
        self.wval = nn.Sequential(nn.Linear(CH + CMD, 48), nn.ReLU(), nn.Linear(48, self.STATE_CH))
        self.qnet = nn.Sequential(nn.Linear(EMB, 32), nn.ReLU(), nn.Linear(32, CH))
        self.readerS = nn.Sequential(nn.Linear(CH + 6 + EMB, 48), nn.ReLU(), nn.Linear(48, 1))

    def init_state(self, n, G):
        return torch.zeros(n, self.NS, CH)

    def step(self, S, cmd, G):
        n = S.shape[0]
        is_init = cmd[:, 0:1]  # (n,1); cmd_vectors() sets this to 1.0 on INIT, 0.0 on MOVE
        x = torch.cat(
            [S, self.slot_id.unsqueeze(0).expand(n, -1, -1), cmd.unsqueeze(1).expand(-1, self.NS, -1)],
            -1,
        )
        a = F.softmax(self.wloc(x).squeeze(-1) / 0.5, -1)
        self._last_wdist = a
        id_val = self.wid(cmd) * is_init  # (n, ID_CH); exactly zero on MOVE commands
        state_val = self.wval(torch.cat([S, cmd.unsqueeze(1).expand(-1, self.NS, -1)], -1))  # (n, NS, STATE_CH)
        id_delta = a.unsqueeze(-1) * id_val.unsqueeze(1)
        state_delta = a.unsqueeze(-1) * state_val
        return S + torch.cat([id_delta, state_delta], -1)

    def cellrep(self, S, G):
        return S

    def read(self, S, cf, q):
        n = S.shape[0]
        C = cf.shape[0]
        qa = F.softmax((S @ self.qnet(q).unsqueeze(-1)).squeeze(-1) / 2.0, -1)
        r = torch.einsum("ns,nsc->nc", qa, S)
        self._last_rdist = qa
        x = torch.cat(
            [r.unsqueeze(1).expand(-1, C, -1), cf.unsqueeze(0).expand(n, -1, -1), q.unsqueeze(1).expand(-1, C, -1)],
            -1,
        )
        return self.readerS(x).squeeze(-1)


class M2(Base):
    def __init__(self):
        super().__init__()
        self.up = nn.Sequential(nn.Linear(CH + 6 + CH + CMD, 64), nn.ReLU(), nn.Linear(64, CH))

    def init_state(self, n, G):
        return torch.zeros(n, G * G, CH)

    def step(self, S, cmd, G):
        n, C, _ = S.shape
        cf = coordfeat(G)
        g = S.mean(1, keepdim=True).expand(-1, C, -1)
        x = torch.cat([S, cf.unsqueeze(0).expand(n, -1, -1), g, cmd.unsqueeze(1).expand(-1, C, -1)], -1)
        return S + torch.tanh(self.up(x))

    def cellrep(self, S, G):
        return S


class M4(Base):
    def __init__(self, shuffle_adj=False):
        super().__init__()
        self.c1 = nn.Conv2d(CH + 6 + CMD, 28, 3, padding=1)
        self.c2 = nn.Conv2d(28, CH, 1)
        self.shuffle_adj = shuffle_adj
        self._perm = None

    def init_state(self, n, G):
        self._perm = None
        return torch.zeros(n, G * G, CH)

    def step(self, S, cmd, G):
        n, C, _ = S.shape
        cf = coordfeat(G)
        for _ in range(2):
            x = torch.cat([S, cf.unsqueeze(0).expand(n, -1, -1), cmd.unsqueeze(1).expand(-1, C, -1)], -1)
            if self.shuffle_adj:
                if self._perm is None:
                    self._perm = torch.randperm(C)
                    self._inv = torch.argsort(self._perm)
                x = x[:, self._perm]
            img = x.transpose(1, 2).reshape(n, -1, G, G)
            d = self.c2(F.relu(self.c1(img))).reshape(n, CH, C).transpose(1, 2)
            if self.shuffle_adj:
                d = d[:, self._inv]
            S = S + torch.tanh(d)
        return S

    def cellrep(self, S, G):
        return S


def make(cond, shuffle_adj=False):
    if cond == "M0":
        return M0()
    if cond == "M1":
        return M1()
    if cond in ("M1_ID", "M1_ID_LINT"):
        return M1ID()
    if cond == "M2":
        return M2()
    if cond in ("M3", "M4"):
        return M4(shuffle_adj)
    raise ValueError(cond)


def nparams(model):
    return sum(p.numel() for p in model.parameters())
