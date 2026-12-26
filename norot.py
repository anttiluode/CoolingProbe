"""Part 5: recompute each head's attention without the rotation. Predictions: PREDICTIONS_NOROT.md.
python norot.py -> results_norot.json
"""
import gc
import json

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

import writecold as w

MODELS = ["Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B"]
S = w.S_VALUES
N, LC = w.N, w.LC
UNIFORM = 8/63
torch.set_grad_enabled(False)


def attn_maps(m, x):
    caps = {}
    def hook(mod, args, kwargs):
        caps[mod.layer_idx] = (kwargs.get("hidden_states", args[0] if args else None), kwargs["position_embeddings"])
    hs = [layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True) for layer in m.model.layers]
    out = m(x, output_attentions=True)
    for h in hs:
        h.remove()
    L = x.shape[1]
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
    rot, norot = [], []
    for i, layer in enumerate(m.model.layers):
        a = layer.self_attn
        hid, (cos, sin) = caps[i]
        shape = (*hid.shape[:-1], -1, a.head_dim)
        q, k = a.q_proj(hid).view(shape), a.k_proj(hid).view(shape)
        if hasattr(a, "q_norm"):
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        rep = q.shape[1]//k.shape[1]
        def probs(qq, kk):
            kk = kk.repeat_interleave(rep, 1)
            sc = (qq @ kk.transpose(-1, -2))*a.scaling
            return sc.masked_fill(causal, float("-inf")).softmax(-1)
        qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
        rot.append(probs(qr, kr)); norot.append(probs(q, k))
    model_att = torch.stack(out.attentions, 1)
    return torch.stack(rot, 1), torch.stack(norot, 1), model_att


def recent_share(A):
    j = torch.arange(LC)
    P = A[:, :, :, N + j, 1:N]
    P = P/P.sum(-1, keepdim=True).clamp_min(1e-12)
    return P[..., -8:].sum(-1).mean((0, -1)).numpy()


def main():
    x = w.inputs(np.random.default_rng(0))
    prev = json.load(open("results_writecold.json"))
    res = {}
    for name in MODELS:
        m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
        rot, norot, model_att = attn_maps(m, x)
        err = float((rot - model_att).abs().max())
        r_on, r_off = recent_share(rot), recent_share(norot)
        p = prev[name]
        local = np.array(p["local_mask"]); active = np.array(p["mass"]) >= 0.2
        sel = local & active
        R = (r_off - UNIFORM)/(r_on - UNIFORM)
        M = np.array([p["M_j0_by_s"][str(s)] for s in S])
        d1 = M[2] - 1
        cf = np.full(R.shape, np.nan)
        for l, h in np.argwhere(sel):
            if d1[l, h] > 1:
                cf[l, h] = np.polyfit(S[2:], M[2:, l, h], 1)[0]/d1[l, h]
        both = sel & ~np.isnan(cf)
        rho = spearmanr(R[both], cf[both])
        res[name] = dict(selfcheck_max_abs_err=err, n_local=int(sel.sum()),
                         R=[float(v) for v in R[sel]], recent_on=[float(v) for v in r_on[sel]], recent_off=[float(v) for v in r_off[sel]],
                         R_median=float(np.median(R[sel])), frac_off_above_2x_uniform=float(np.mean(r_off[sel] > 2*UNIFORM)),
                         clockfrac=[float(v) for v in cf[both]], R_for_rho=[float(v) for v in R[both]],
                         spearman_rho=float(rho.statistic), spearman_p=float(rho.pvalue),
                         all_heads_off_above_2x=float(np.mean(r_off[active] > 2*UNIFORM)))
        r = res[name]
        print(f"{name}: self-check max err {err:.1e} | local heads {r['n_local']} | median R {r['R_median']:.2f} | "
              f"off-rotation recent share > 2x uniform: {r['frac_off_above_2x_uniform']:.2f} | rho(R, clock fraction) {r['spearman_rho']:.2f} p {r['spearman_p']:.3f} (n={both.sum()})", flush=True)
        del m, rot, norot, model_att; gc.collect()
    json.dump(res, open("results_norot.json", "w"))


if __name__ == "__main__":
    main()
