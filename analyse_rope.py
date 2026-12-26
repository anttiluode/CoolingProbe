"""Scores results_rope.json against PREDICTIONS_ROPE.md. python analyse_rope.py -> prints, writes summary_rope.json."""
import json
import numpy as np

R = json.load(open("results_rope.json"))
TS, K = [6, 10, 14, 18], 6
out = []
print(f"{'s':>4} {'seed':>4} | clock recalled per T (pred T/s)              | content shift | mixed (pred K/s) | "
      f"RMS clock  content  mixed | hit rate clock/content/mixed")
for r in R:
    s, rec = r["s"], r["recalled"]
    c = {T: np.median([x["clock"] for x in rec if x["T"] == T]) for T in TS}
    ec = np.array([x["clock"] - x["T"]/s for x in rec])
    en = np.array([x["content"] for x in rec])
    em = np.array([x["mixed"] - K/s for x in rec])
    hit = [float(np.mean(np.abs(e) < 1.0)) for e in (ec, en, em)]
    rms = [float(np.sqrt(np.mean(e**2))) for e in (ec, en, em)]
    base = [float(np.mean(np.abs(np.array([x[k] - (x["T"] if k == "clock" else (0 if k == "content" else K))
                                           for x in r["taught"]])) < 1.0)) for k in ("clock", "content", "mixed")]
    print(f"{s:>4} {r['seed']:>4} | " + " ".join(f"{T}->{c[T]:5.2f}" for T in TS) +
          f" | {np.median(en):+.2f}        | {np.median([x['mixed'] for x in rec]):5.2f} ({K/s:.2f})    | "
          f"{rms[0]:.2f}      {rms[1]:.2f}     {rms[2]:.2f} | {hit[0]:.2f} {hit[1]:.2f} {hit[2]:.2f} (at training speed {base[0]:.2f} {base[1]:.2f} {base[2]:.2f})")
    out.append(dict(s=s, seed=r["seed"], clock_median=c, content_median=float(np.median(en)),
                    mixed_median=float(np.median([x["mixed"] for x in rec])), rms=rms, hit=hit, hit_taught=base))
json.dump(out, open("summary_rope.json", "w"), indent=1)
