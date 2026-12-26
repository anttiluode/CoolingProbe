"""Part 5b (after the fact): each local head's content-averaged score as a function of a continuous time offset,
and whether it reproduces part 4's partial clock fraction. python kernel.py -> results_kernel.json"""
import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
import writecold as w

torch.set_grad_enabled(False)
S, N = w.S_VALUES, w.N
GRID = torch.arange(0, 64.01, 0.05)


def main():
    x = w.inputs(np.random.default_rng(0))
    prev = json.load(open("results_writecold.json"))
    res = {}
    for name in ["Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B"]:
        m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
        caps = {}
        hs = [l.self_attn.register_forward_pre_hook(lambda mod, a, k: caps.__setitem__(mod.layer_idx, k["hidden_states"]), with_kwargs=True) for l in m.model.layers]
        m(x)
        [h.remove() for h in hs]
        p = prev[name]
        sel = np.array(p["local_mask"]) & (np.array(p["mass"]) >= 0.2)
        M = np.array([p["M_j0_by_s"][str(s)] for s in S])
        rot = m.model.rotary_emb
        cos, sin = rot(caps[0], GRID[None])                     # (1, G, D)
        out = []
        for l, h in np.argwhere(sel):
            a = m.model.layers[l].self_attn
            hid = caps[l]; shape = (*hid.shape[:-1], -1, a.head_dim)
            q, k = a.q_proj(hid).view(shape), a.k_proj(hid).view(shape)
            if hasattr(a, "q_norm"):
                q, k = a.q_norm(q), a.k_norm(k)
            rep = q.shape[2]//k.shape[2]
            qh = q[:, N, h]                                        # first query after the context, (B, D)
            kh = k[:, 1:N, h//rep]                                 # context keys, (B, 63, D)
            c, sn = cos[0], sin[0]                                 # (G, D)
            qe = qh[:, None, :]
            qg = qe*c + torch.cat([-qe[..., qe.shape[-1]//2:], qe[..., :qe.shape[-1]//2]], -1)*sn   # (B, G, D): query rotated by offset t
            # score(key d back at time offset t) = <rot(q, t), k>; average key content over the context
            K = torch.einsum("bgd,bkd->bgk", qg, kh).mean((0, 2)).numpy()*a.scaling      # content-averaged kernel (G,)
            Ki = np.interp(np.arange(1, 64), GRID.numpy(), K)
            def mean_offset(s):
                d = np.arange(1, 64); t = 1 + (d - 1)/s
                sc = np.interp(t, GRID.numpy(), K); pr = np.exp(sc - sc.max()); pr /= pr.sum()
                return float((pr*d).sum())
            sim = [mean_offset(s) for s in S]
            def cf(Ms):
                return np.polyfit(S[2:], Ms[2:], 1)[0]/(Ms[2] - 1) if Ms[2] - 1 > 1 else np.nan
            half = np.interp(np.arange(1, 12) + 0.5, GRID.numpy(), K)
            mid = (Ki[:11] + Ki[1:12])/2
            wiggle = float(np.max(np.abs(half - mid))/(np.ptp(Ki[:12]) + 1e-9))
            out.append(dict(layer=int(l), head=int(h), clock_measured=float(cf(M[:, l, h])), clock_sim=float(cf(np.array(sim))),
                            M_measured=M[:, l, h].round(2).tolist(), M_sim=np.round(sim, 2).tolist(), wiggle=wiggle))
        cm = np.array([o["clock_measured"] for o in out]); cs = np.array([o["clock_sim"] for o in out]); wg = np.array([o["wiggle"] for o in out])
        ok = ~np.isnan(cm) & ~np.isnan(cs)
        print(f"{name}: heads {len(out)} | clock fraction measured median {np.nanmedian(cm):.2f}, kernel-simulated median {np.nanmedian(cs):.2f}, "
              f"corr {np.corrcoef(cm[ok], cs[ok])[0,1]:.2f} | between-token wiggle / integer range, median {np.median(wg):.2f}", flush=True)
        res[name] = out
        del m
    json.dump(res, open("results_kernel.json", "w"))


if __name__ == "__main__":
    main()
