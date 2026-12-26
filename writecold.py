"""Part 4: write a context on a slowed clock, read it on a normal one, inside one forward pass. No training.
Predictions: PREDICTIONS_WRITECOLD.md (written before running).  python writecold.py [--pilot] -> results_writecold.json
"""
import gc
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODELS = ["Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B", "EleutherAI/pythia-1b-deduped"]
S_VALUES = [0.67, 0.8, 1.0, 1.25, 1.5]
NSEQ, LA, LB, LC = 16, 32, 32, 8
N = LA + LB
torch.set_grad_enabled(False)


def inputs(rng):
    A = rng.integers(1000, 20000, size=(NSEQ, LA))
    B = rng.integers(1000, 20000, size=(NSEQ, LB))
    return torch.tensor(np.concatenate([A, B, A[:, :LC]], 1))


def positions(s):
    pre = torch.arange(N, dtype=torch.float32)/s
    cont = (N - 1)/s + 1 + torch.arange(LC, dtype=torch.float32)
    return torch.cat([pre, cont])[None].expand(NSEQ, -1)


def measure(m, x, s):
    out = m(x, position_ids=positions(s), output_attentions=True)
    A = torch.stack(out.attentions, 1)                        # (B, layers, heads, L, L)
    j = torch.arange(LC)
    P = A[:, :, :, N + j, 1:N]                                 # continuation queries, prefix keys 1..N-1
    mass = P.sum(-1)
    Pn = P/mass[..., None].clamp_min(1e-9)
    n = torch.arange(1, N)
    d = (N + j)[:, None] - n[None, :]                          # token offset back, (LC, N-1)
    M = (Pn*d).sum(-1).mean(0)                                 # (layers, heads, LC)
    ind = Pn[..., torch.arange(LC), j].mean((0, -1))          # target = A's token j+1 = key index j+1 -> column j
    local = Pn[..., -8:].sum(-1).mean((0, -1))
    logits = out.logits[:, N + j[:-1]]
    acc = float((logits.argmax(-1) == x[:, N + j[:-1] + 1]).float().mean())
    return dict(M=M.numpy(), mass=mass.mean((0, -1)).numpy(), ind=ind.numpy(), local=local.numpy(), acc=acc)


def analyse(rows):
    s = np.array(S_VALUES)
    Mbar = np.stack([r["M"].mean(-1) for r in rows], -1)       # (layers, heads, S)
    L = (np.arange(LC) + 1).mean()
    b = np.polyfit(s, Mbar.reshape(-1, len(s)).T, 1)[0].reshape(Mbar.shape[:2])
    base = rows[S_VALUES.index(1.0)]
    denom = base["M"].mean(-1) - L
    f = np.where(np.abs(denom) > 1, b/np.where(np.abs(denom) > 1, denom, 1), np.nan)
    return f, b, base


def main():
    pilot = "--pilot" in sys.argv
    models = MODELS[2:] if pilot else MODELS
    x = inputs(np.random.default_rng(0))
    res = {}
    for name in models:
        t0 = time.time()
        m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
        rows = [measure(m, x, s) for s in S_VALUES]
        f, b, base = analyse(rows)
        ind = base["ind"] > 0.3
        local = (~ind) & (base["local"] > 0.5)
        active = base["mass"] >= 0.2
        def frac_near(mask):
            v = f[mask & ~np.isnan(f)]
            return float(np.mean((np.abs(v) < 0.25) | (np.abs(v - 1) < 0.25))) if len(v) else float("nan"), int(len(v))
        summ = dict(
            n_heads=int(f.size), n_induction=int(ind.sum()), n_local=int(local.sum()), n_active=int(active.sum()),
            f_induction=[float(v) for v in f[ind]], f_local=[float(v) for v in f[local]],
            local_defined=int((local & ~np.isnan(f)).sum()),
            active_near_0_or_1=frac_near(active),
            acc={str(s): r["acc"] for s, r in zip(S_VALUES, rows)},
            f_all=np.nan_to_num(f, nan=-99).round(3).tolist(), mass=base["mass"].round(3).tolist(),
            M_by_s={str(s): r["M"].mean(-1).round(3).tolist() for s, r in zip(S_VALUES, rows)},
            M_j0_by_s={str(s): r["M"][..., 0].round(3).tolist() for s, r in zip(S_VALUES, rows)},
            induction_mask=ind.tolist(), local_mask=local.tolist())
        res[name] = summ
        fi, fl = np.array(summ["f_induction"]), np.array(summ["f_local"])
        print(f"{name}: {time.time()-t0:.0f}s  induction {ind.sum()} f median {np.nanmedian(fi) if len(fi) else float('nan'):.2f}"
              f" | local {local.sum()} (defined {summ['local_defined']}) f median {np.nanmedian(fl) if len(fl) else float('nan'):.2f}"
              f" | active {active.sum()} near 0/1 {summ['active_near_0_or_1']} | acc {summ['acc']}", flush=True)
        del m, rows; gc.collect()
    if not pilot:
        open("results_writecold.json", "w").write(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
