"""Part 7: band-resolved composition. Which rotary planes of an induction head's key does a previous-token head write into?
Predictions: PREDICTIONS_COMPOSITION.md. Weights only. python composition.py -> results_composition.json"""
import json
import math

import numpy as np
import torch
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)
MODEL = "Qwen/Qwen3-1.7B"
CTX = 178


def main():
    m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32).eval()
    cfg = m.config
    H, G, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    rep, half = H//G, D//2
    lam = (2*math.pi/m.model.rotary_emb.inv_freq.double()).numpy()
    clock = lam <= CTX
    content = lam > 16*CTX
    prev = json.load(open("results_pretrained.json"))
    pos = [tuple(p[:2]) for p in prev["positional"]]
    groups = sorted({(l, h//rep) for l, h in prev["induction"]})

    def ov(l, h):                       # sender head write, as factors: W_O_h (2048 x D) and W_V_g (D x 2048)
        a = m.model.layers[l].self_attn
        return a.o_proj.weight[:, h*D:(h+1)*D], a.v_proj.weight[(h//rep)*D:(h//rep+1)*D]

    def read_map(l, g, which):          # receiver's linearised key (or query) map, D x 2048
        layer = m.model.layers[l]; a = layer.self_attn
        ln = layer.input_layernorm.weight
        if which == "k":
            return a.k_norm.weight[:, None]*a.k_proj.weight[g*D:(g+1)*D]*ln[None]
        # query: average the plane compositions over the group's query heads later; return stacked (rep, D, 2048)
        return torch.stack([a.q_norm.weight[:, None]*a.q_proj.weight[(g*rep + r)*D:(g*rep + r + 1)*D]*ln[None] for r in range(rep)])

    def planes(R, O, V):                # per-plane composition c_p and whole-head composition
        gram = V @ V.T                                        # D x D
        normM = torch.sqrt(torch.trace(O.T @ O @ gram))
        A = R @ O                                             # D x D
        E = ((A @ gram)*A).sum(1)                             # energy per output dim
        Rn = (R*R).sum(1)
        cp = torch.sqrt((E[:half] + E[half:])/(Rn[:half] + Rn[half:]))/normM
        whole = torch.sqrt(E.sum()/Rn.sum())/normM
        return cp.numpy(), float(whole)

    def scores(l_r, g, which, l_s, h_s):
        O, V = ov(l_s, h_s)
        R = read_map(l_r, g, which)
        if which == "k":
            cp, w = planes(R, O, V)
        else:
            outs = [planes(R[r], O, V) for r in range(rep)]
            cp, w = np.mean([o[0] for o in outs], 0), float(np.mean([o[1] for o in outs]))
        return dict(A=float(cp[content].mean()/cp[clock].mean()), whole=w, cp=cp.round(5).tolist())

    pairs = []
    for (l_s, h_s) in pos:
        for (l_r, g) in groups:
            if l_r <= l_s:
                continue
            row = dict(sender=[l_s, h_s], receiver=[l_r, g])
            for which in "kq":
                me = scores(l_r, g, which, l_s, h_s)
                others = [scores(l_r, g, which, l_s, h) for h in range(H) if (l_s, h) not in pos]
                oA = np.array([o["A"] for o in others]); oW = np.array([o["whole"] for o in others])
                row[which] = dict(A=me["A"], whole=me["whole"], cp=me["cp"],
                                  A_pct=float((oA < me["A"]).mean()*100), whole_pct=float((oW < me["whole"]).mean()*100),
                                  A_null_median=float(np.median(oA)))
            pairs.append(row)
            print(row["sender"], row["receiver"], {w: (round(row[w]["A"], 2), round(row[w]["A_pct"]), round(row[w]["whole_pct"])) for w in "kq"}, flush=True)
    med = lambda w, k: float(np.median([p[w][k] for p in pairs]))
    summary = dict(n_pairs=len(pairs), n_clock=int(clock.sum()), n_content=int(content.sum()),
                   P0_whole_K_pct=med("k", "whole_pct"), P1_A_K=med("k", "A"), P2_A_K_pct=med("k", "A_pct"),
                   P3_A_Q_pct=med("q", "A_pct"), A_K_null_median=med("k", "A_null_median"), A_Q=med("q", "A"))
    print(json.dumps(summary, indent=1))
    json.dump(dict(summary=summary, pairs=pairs, wavelength=lam.tolist()), open("results_composition.json", "w"))


if __name__ == "__main__":
    main()
