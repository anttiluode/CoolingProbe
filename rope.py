"""Part 2: a small RoPE transformer trained with slowed rotation, tested at normal rotation.
Design and predictions: PREDICTIONS_ROPE.md (written before training).
python rope.py --pilot   one run      python rope.py   all runs -> results_rope.json
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LEN, D, HEADS, LAYERS = 56, 64, 4, 2
TS, K, SIG = [6, 10, 14, 18], 6, 0.6
FILL, CLK, CON, MIX = range(0, 8), range(8, 12), range(12, 16), range(16, 20)
VOCAB = 20
S_TRAIN, SEEDS = [1.0, 1.5, 2.0], 2


def batch(n, rng):
    x = rng.integers(0, 8, size=(n, LEN))
    y = np.zeros((n, 3, LEN), np.float32)
    meta = []
    t = np.arange(LEN)
    for i in range(n):
        while True:
            k = rng.integers(4)
            p = rng.integers(0, LEN - TS[k] - 1)
            r1, r2 = sorted(rng.choice(LEN, 2, replace=False))
            u1, u2 = sorted(rng.choice(LEN - K - 1, 2, replace=False))
            if len({p, r1, r2, u1, u2}) == 5 and r2 - r1 >= 2 and u2 - u1 >= 2:
                break
        x[i, p], x[i, r1], x[i, r2], x[i, u1], x[i, u2] = 8 + k, 12 + k % 4, 12 + k % 4, 16 + (k + 1) % 4, 16 + (k + 1) % 4
        y[i, 0] = np.exp(-(t - p - TS[k])**2/(2*SIG**2))
        y[i, 1] = np.exp(-(t - r2)**2/(2*SIG**2))
        y[i, 2] = np.exp(-(t - u2 - K)**2/(2*SIG**2))
        meta.append((k, p, r2, u2))
    return torch.tensor(x), torch.tensor(y), meta


def rope(q, theta):                                # q: (B, H, L, dh)
    pos = torch.arange(q.shape[2]).float()
    ang = pos[:, None]*theta[None, :]               # (L, dh/2)
    c, s = torch.cos(ang), torch.sin(ang)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    return torch.stack([q1*c - q2*s, q1*s + q2*c], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.o = nn.Linear(D, 3*D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D))

    def forward(self, h, theta):
        B, L, _ = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, L, 3, HEADS, D//HEADS).permute(2, 0, 3, 1, 4)
        q, k = rope(q, theta), rope(k, theta)
        a = (q @ k.transpose(-1, -2))/math.sqrt(D//HEADS)
        a = a.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool), 1), -1e9).softmax(-1)
        h = h + self.o((a @ v).transpose(1, 2).reshape(B, L, D))
        return h + self.mlp(self.ln2(h))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.out = nn.Linear(D, 3)
        dh = D//HEADS
        self.register_buffer("theta0", 10000**(-torch.arange(0, dh, 2).float()/dh))

    def forward(self, x, s=1.0):
        h, th = self.emb(x), self.theta0/s
        for b in self.blocks:
            h = b(h, th)
        return self.out(h).transpose(1, 2)          # (B, 3, L)


def peak(v):
    k = int(np.argmax(v))
    if 0 < k < len(v) - 1:
        a, b, c = v[k-1], v[k], v[k+1]
        d = a - 2*b + c
        if d < 0:
            return k + 0.5*(a - c)/d
    return float(k)


def evaluate(net, s_eval, seed=12345, n=512):
    x, _, meta = batch(n, np.random.default_rng(seed))
    with torch.no_grad():
        z = net(x, s_eval).numpy()
    rows = []
    for i, (k, p, r2, u2) in enumerate(meta):
        clock = peak(z[i, 0, p + 1:]) + 1          # offset from the anchor
        content = peak(z[i, 1]) - r2
        mixed = peak(z[i, 2]) - u2
        rows.append(dict(T=TS[k], clock=float(clock), content=float(content), mixed=float(mixed)))
    return rows


def run(a):
    s, seed, steps = a
    torch.manual_seed(seed); torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for i in range(steps):
        x, y, _ = batch(64, rng)
        loss = nn.functional.binary_cross_entropy_with_logits(net(x, s), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return dict(s=s, seed=seed, loss=float(loss.detach()), taught=evaluate(net, s), recalled=evaluate(net, 1.0))


def summary(r):
    out = {}
    for name, key in (("taught", "taught"), ("recalled", "recalled")):
        R = r[key]
        out[name] = dict(clock={T: float(np.median([x["clock"] for x in R if x["T"] == T])) for T in TS},
                         content=float(np.median([x["content"] for x in R])),
                         mixed=float(np.median([x["mixed"] for x in R])))
    return out


def main():
    if "--pilot" in sys.argv:
        r = run((2.0, 0, int(sys.argv[2]) if len(sys.argv) > 2 else 1500))
        print("loss", r["loss"]); print(json.dumps(summary(r), indent=0))
        return
    with Pool(6) as p:
        rows = p.map(run, [(s, seed, 4000) for s in S_TRAIN for seed in range(SEEDS)])
    Path("results_rope.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
