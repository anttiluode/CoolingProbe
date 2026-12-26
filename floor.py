"""Part 6: the floor test. "python floor.py posthoc" (added after the main run) splits the slow pairs at 16x the context.
 Freeze rotary pairs by wavelength and see what each head's attention loses.
Predictions: PREDICTIONS_FLOOR.md. python floor.py -> results_floor.json"""
import gc
import glob
import json
import math
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
MODELS = ["Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B"]
TEXTS = sorted(glob.glob("../SurpriseClock/data/*.txt"))[:6]
LENGTHS = [64, 1024]
NQ = 16
POSTHOC = "posthoc" in sys.argv   # after the main run: split the slow pairs at 16x the context


def rot(x, cos, sin):
    h = x.shape[-1]//2
    return x*cos + torch.cat([-x[..., h:], x[..., :h]], -1)*sin


def cos_sin(inv, pos, frozen):
    ang = pos[:, None].double()*inv[None].double()           # (T, D/2)
    ang[:, frozen] = 0.0
    ang = torch.cat([ang, ang], -1).float()
    return ang.cos(), ang.sin()


def head_probs(q, k, cos, sin, scaling, rep):
    """q (H,T,D), k (Hk,T,D) -> probs of the last NQ queries over keys 1..t (sink dropped, renormalised)."""
    qr, kr = rot(q, cos, sin), rot(k, cos, sin)
    kr = kr.repeat_interleave(rep, 0)
    T = q.shape[1]
    sc = (qr[:, -NQ:] @ kr.transpose(-1, -2))*scaling       # (H, NQ, T)
    qi = torch.arange(T - NQ, T)[:, None]
    sc = sc.masked_fill(torch.arange(T)[None] > qi, float("-inf"))
    p = sc.softmax(-1)
    return p, qi


def measures(p, pf, qi, L):
    def strip(P):
        P = P[..., 1:].clone()
        return P/P.sum(-1, keepdim=True).clamp_min(1e-12)
    P, F = strip(p), strip(pf)
    tv = 0.5*(P - F).abs().sum(-1).mean(-1)
    off = qi - torch.arange(1, p.shape[-1])[None]           # (NQ, T-1) offset of each key
    rec = lambda X: (X*((off >= 1) & (off <= 4))).sum(-1).mean(-1)
    out = dict(tv=tv, rec_full=rec(P), rec_frozen=rec(F))
    return out


def flatness(p, qi):
    P = p[..., 1:]/p[..., 1:].sum(-1, keepdim=True)
    off = qi - torch.arange(1, p.shape[-1])[None]
    far = ((off >= 512) & (off <= 1023)).float(); mid = ((off >= 128) & (off <= 511)).float()
    return ((P*far).sum(-1)/far.sum(-1)).mean(-1)/((P*mid).sum(-1)/mid.sum(-1)).mean(-1)


def main():
    prev = json.load(open("results_writecold.json"))
    res = {}
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
        inv = m.model.rotary_emb.inv_freq.float()
        lam = 2*math.pi/inv
        sel = np.array(prev[name]["local_mask"]) & (np.array(prev[name]["mass"]) >= 0.2)
        nL, nH = len(m.model.layers), m.config.num_attention_heads
        acc = {L: {} for L in LENGTHS}
        selfcheck = 0.0
        for path in TEXTS:
            ids = tok(open(path, encoding="utf8").read(), return_tensors="pt").input_ids[:, :max(LENGTHS)]
            assert ids.shape[1] == max(LENGTHS)
            for L in LENGTHS:
                x = ids[:, :L]
                caps = {}
                hk = [l.self_attn.register_forward_pre_hook(lambda mod, a, k: caps.__setitem__(mod.layer_idx, k["hidden_states"]), with_kwargs=True) for l in m.model.layers]
                out = m(x, output_attentions=True)
                [h.remove() for h in hk]
                pos = torch.arange(L)
                conds = {"full": torch.zeros_like(lam, dtype=torch.bool), "slow_frozen": lam > L, "fast_frozen": lam <= L}
                if POSTHOC:
                    conds = {"full": conds["full"], "vslow_frozen": lam > 16*L, "mid_frozen": (lam > L) & (lam <= 16*L)}
                elif L == 1024:
                    conds["band_frozen"] = (lam > 64) & (lam <= 1024)
                cs = {c: cos_sin(inv, pos, f) for c, f in conds.items()}
                for li, layer in enumerate(m.model.layers):
                    a = layer.self_attn
                    hid = caps[li][0]
                    shape = (*hid.shape[:-1], -1, a.head_dim)
                    q, k = a.q_proj(hid).view(shape), a.k_proj(hid).view(shape)
                    if hasattr(a, "q_norm"):
                        q, k = a.q_norm(q), a.k_norm(k)
                    q, k = q.transpose(0, 1), k.transpose(0, 1)
                    rep = q.shape[0]//k.shape[0]
                    probs = {c: head_probs(q, k, *cs[c], a.scaling, rep) for c in conds}
                    pfull, qi = probs["full"]
                    selfcheck = max(selfcheck, float((pfull - out.attentions[li][0, :, -NQ:]).abs().max()))
                    for c in conds:
                        if c == "full":
                            continue
                        for key, v in measures(pfull, probs[c][0], qi, L).items():
                            acc[L].setdefault(f"{c}:{key}", np.zeros((len(TEXTS), nL, nH)))[TEXTS.index(path), li] = v.numpy()
                    if L == 1024:
                        acc[L].setdefault("flatness", np.zeros((len(TEXTS), nL, nH)))[TEXTS.index(path), li] = flatness(pfull, qi).numpy()
                del out, caps
                gc.collect()
            print(name, path, "selfcheck", round(selfcheck, 6), flush=True)
        r = {"selfcheck_max_abs": selfcheck, "n_local": int(sel.sum()),
             "pairs": {str(L): {"fast": int((lam <= L).sum()), "slow": int((lam > L).sum()), "very_slow_16x": int((lam > 16*L).sum())} for L in LENGTHS}, "by_length": {}}
        for L in LENGTHS:
            mean = {k: v.mean(0) for k, v in acc[L].items()}
            d = {}
            for grp, mask in [("local", sel), ("all", np.ones_like(sel))]:
                g = {}
                for k, v in mean.items():
                    g[k] = float(np.median(v[mask]))
                for c in (["vslow_frozen", "mid_frozen"] if POSTHOC else ["slow_frozen", "fast_frozen"] + (["band_frozen"] if L == 1024 else [])):
                    ret = mean[f"{c}:rec_frozen"][mask]/np.maximum(mean[f"{c}:rec_full"][mask], 1e-9)
                    g[f"{c}:retained_recency"] = float(np.median(ret))
                d[grp] = g
            d["per_head"] = {k: v.round(4).tolist() for k, v in mean.items()}
            r["by_length"][str(L)] = d
            print(name, L, json.dumps({g: {k: round(v, 3) for k, v in d[g].items()} for g in ["local", "all"]}), flush=True)
        res[name] = r
        del m
        gc.collect()
    json.dump(res, open("results_floor_posthoc.json" if POSTHOC else "results_floor.json", "w"))


if __name__ == "__main__":
    main()
