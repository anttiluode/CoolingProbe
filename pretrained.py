"""Part 3: probe a pretrained model by scaling its rotary frequencies at inference only.
Predictions: PREDICTIONS_PRETRAINED.md (written before running).  python pretrained.py [--pilot] -> results_pretrained.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
S_VALUES = [0.67, 0.8, 1.0, 1.25, 1.5]
NSEQ, LRAND, LREP = 6, 128, 50
MAXOFF = 24
torch.set_grad_enabled(False)


def load():
    m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    m.eval()
    return m


def set_scale(m, s, low_only=False):
    rot = m.model.rotary_emb
    if not hasattr(rot, "_base_inv"):
        rot._base_inv = rot.inv_freq.clone()
    inv = rot._base_inv.clone()
    if low_only:
        wavelength = 2*np.pi/inv
        inv = torch.where(wavelength > 64, inv*s, inv)
    else:
        inv = inv*s
    rot.inv_freq.copy_(inv)


def sequences(rng):
    rand = torch.tensor(rng.integers(1000, 30000, size=(NSEQ, LRAND)))
    base = rng.integers(1000, 30000, size=(NSEQ, LREP))
    rep = torch.tensor(np.concatenate([base, base], 1))
    return rand, rep


def attn(m, x):
    out = m(x, output_attentions=True)
    return torch.stack(out.attentions, 1), out.logits      # (B, layers, heads, L, L)


def offset_profile(A):
    """Mean attention by offset 0..MAXOFF, queries in the second half. -> (layers, heads, MAXOFF+1)"""
    L = A.shape[-1]
    q = torch.arange(L//2, L)
    prof = torch.stack([A[..., q, q - d].mean((0, -1)) for d in range(MAXOFF + 1)], -1)
    return prof


def induction(A, logits, x):
    t = torch.arange(LREP, 2*LREP - 1)                     # second copy, queries whose target t-LREP+1 exists
    target = t - LREP + 1
    score = A[..., t, target].mean((0, -1))                # (layers, heads)
    window = torch.arange(-5, 6)
    w = torch.stack([A[..., t, (target + d).clamp(0, 2*LREP - 1)] for d in window], -1).mean(0)   # (layers, heads, nq, 11)
    centroid = ((w*window).sum(-1)/w.sum(-1).clamp_min(1e-9)).mean(-1)
    acc = (logits[:, t].argmax(-1) == x[:, t + 1]).float().mean()
    return score, centroid, float(acc)


def peak(p):
    k = int(np.argmax(p))
    if 0 < k < len(p) - 1:
        a, b, c = p[k-1], p[k], p[k+1]; d = a - 2*b + c
        if d < 0:
            return k + 0.5*(a - c)/d
    return float(k)


def run(m, s, low_only, rand, rep):
    set_scale(m, s, low_only)
    A, _ = attn(m, rand)
    prof = offset_profile(A).numpy()
    del A
    B, logits = attn(m, rep)
    score, centroid, acc = induction(B, logits, rep)
    return prof, score.numpy(), centroid.numpy(), acc


def main():
    t0 = time.time()
    m = load()
    rand, rep = sequences(np.random.default_rng(0))
    prof1, score1, cen1, acc1 = run(m, 1.0, False, rand, rep)
    pos = [(l, h, int(np.argmax(prof1[l, h]))) for l in range(prof1.shape[0]) for h in range(prof1.shape[1])
           if 1 <= np.argmax(prof1[l, h]) <= 8 and prof1[l, h].max() > 0.5]
    ind = [(l, h) for l in range(score1.shape[0]) for h in range(score1.shape[1]) if score1[l, h] > 0.3]
    print(f"loaded+s=1 in {time.time()-t0:.0f}s; positional heads {len(pos)} {pos[:12]}; induction heads {len(ind)}; acc {acc1:.2f}", flush=True)
    if "--pilot" in sys.argv:
        return
    res = dict(positional=[list(p) for p in pos], induction=[list(i) for i in ind], arms={})
    for arm in ("all", "low"):
        for s in S_VALUES:
            prof, score, cen, acc = (prof1, score1, cen1, acc1) if s == 1.0 else run(m, s, arm == "low", rand, rep)
            row = dict(s=s, acc=acc,
                       pos_peaks=[peak(prof[l, h]) for l, h, k in pos],
                       pos_mass=[float(prof[l, h].max()) for l, h, k in pos],
                       ind_shift=[float(cen[l, h]) for l, h in ind],
                       ind_score=[float(score[l, h]) for l, h in ind])
            res["arms"].setdefault(arm, []).append(row)
            print(arm, s, f"acc {acc:.2f}", "pos peaks", np.round(row["pos_peaks"][:8], 2),
                  "ind shift mean %.2f score mean %.2f" % (np.mean(row["ind_shift"]), np.mean(row["ind_score"])),
                  f"{time.time()-t0:.0f}s", flush=True)
    Path("results_pretrained.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
