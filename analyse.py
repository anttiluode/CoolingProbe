"""Scores results.json against the laws in PREDICTIONS.md. python analyse.py -> prints and writes summary.json."""
import json
import numpy as np
from probe import TARGETS, S_TRAIN, ARMS

R = json.load(open("results.json"))
T = np.array(TARGETS, float)
FIT, HELD = [0, 2, 4, 6], [1, 3, 5, 7]          # intervals 12,20,28,36 to fit; 16,24,32,40 held out
out = {}
for arm in ARMS:
    rows = [r for r in R if r["arm"] == arm]
    e = {"pure": [], "mixed_measured": [], "mixed_functional": [], "none": [], "held_fitL": [], "taught_err": [], "L": [], "loss": []}
    for r in rows:
        s, rec, L = r["s"], np.array(r["recalled"]), np.array(r["L_total"])
        e["taught_err"] += list(np.array(r["taught"]) - T)
        e["L"].append(float(np.mean(L)))
        e["loss"].append(r["loss"])
        if s == 1.0:
            continue
        e["pure"] += list(rec - T/s)
        e["mixed_measured"] += list(rec - ((T - L)/s + L))
        Lf = np.array(r["L_func"])
        e["mixed_functional"] += list(rec - ((T - Lf)/s + Lf))
        e["none"] += list(rec - T)
    # held-out: one L per arm fitted by least squares on the fit intervals across all s>1 runs, then predict held-out
    num = den = 0.0
    for r in rows:
        if r["s"] == 1.0:
            continue
        s, rec = r["s"], np.array(r["recalled"])
        a = 1 - 1/s                                  # rec - T/s = L (1 - 1/s)
        num += (a*(rec[FIT] - T[FIT]/s)).sum(); den += (a*a)*len(FIT)
    Lfit = num/den
    for r in rows:
        if r["s"] == 1.0:
            continue
        s, rec = r["s"], np.array(r["recalled"])
        e["held_fitL"] += list(rec[HELD] - ((T[HELD] - Lfit)/s + Lfit))
    rms = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in e.items() if k not in ("L", "loss")}
    out[arm] = dict(rms=rms, L_measured=float(np.mean(e["L"])), L_fit_from_cooling=float(Lfit), max_loss=float(max(e["loss"])))
    print(f"{arm:9s} measured L {np.mean(e['L']):.2f}  fitted L {Lfit:.2f}  | RMS: taught {rms['taught_err']:.2f}  "
          f"T/s {rms['pure']:.2f}  mixed(measured L) {rms['mixed_measured']:.2f}  mixed(functional L) {rms['mixed_functional']:.2f}  no change {rms['none']:.2f}  "
          f"held-out {rms['held_fitL']:.2f}")
print()
for arm in ARMS:
    for s in S_TRAIN:
        rr = [r for r in R if r["arm"] == arm and r["s"] == s]
        print(f"{arm:9s} s={s:<5} recalled (mean over 3 seeds):", np.round(np.mean([r["recalled"] for r in rr], 0), 1))
json.dump(out, open("summary.json", "w"), indent=1)
