"""How many labelled images does a new hospital need to recalibrate the model?

For each external set (Messidor-2, DDR): take n random labelled images, fit the temperature
T on them only, then measure ECE on all the OTHER images. Repeated 50 times per n.
CPU only, reuses results/probs_<name>.csv.

Usage
  python calibrate_site.py            # default sets: messidor2 ddr
Writes results/calibration_site.json and results/calibration_site.png
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIR, BINS, REPEATS = "results", 10, 50
SIZES = [25, 50, 100, 200, 400]
SETS = sys.argv[1:] or ["messidor2", "ddr"]
GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), 300))


def load(name):
    rows = list(csv.DictReader(open(os.path.join(DIR, f"probs_{name}.csv"))))
    P = np.array([[float(r[f"p{k}"]) for k in range(5)] for r in rows])
    return np.log(np.clip(P, 1e-8, 1)), np.array([int(r["true"]) for r in rows])


def scale(L, T):
    z = L / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(L, Y, T):
    return -np.log(scale(L, T)[np.arange(len(Y)), Y]).mean()


def ece(P, Y):
    conf, acc = P.max(1), (P.argmax(1) == Y).astype(float)
    edges, tot = np.linspace(0, 1, BINS + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return tot * 100


rng = np.random.default_rng(0)
res = {"repeats": REPEATS, "bins": BINS, "datasets": {}}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(5.4, 3.6))
COLS = {"messidor2": "#0878A8", "ddr": "#6B7F8A"}

for name in SETS:
    L, Y = load(name)
    raw = ece(scale(L, 1.0), Y)
    out = {"n_images": int(len(Y)), "raw_ECE": round(raw, 2), "by_n": {}}
    print(f"\n{name} ({len(Y)} images)  raw ECE {raw:.2f}%")
    means = []
    for n in SIZES:
        eces, Ts = [], []
        for _ in range(REPEATS):
            idx = rng.permutation(len(Y))
            fit, rest = idx[:n], idx[n:]
            T = GRID[np.argmin([nll(L[fit], Y[fit], t) for t in GRID])]
            Ts.append(T)
            eces.append(ece(scale(L[rest], T), Y[rest]))
        e, s = float(np.mean(eces)), float(np.std(eces))
        means.append((e, s))
        out["by_n"][n] = {"ECE_mean": round(e, 2), "ECE_sd": round(s, 2),
                          "T_mean": round(float(np.mean(Ts)), 3), "T_sd": round(float(np.std(Ts)), 3)}
        print(f"  fit on {n:4d} images: ECE {e:5.2f} ± {s:4.2f}%   T = {np.mean(Ts):.2f} ± {np.std(Ts):.2f}")
    res["datasets"][name] = out
    c = COLS.get(name, "#0878A8")
    m = np.array(means)
    ax.errorbar(SIZES, m[:, 0], yerr=m[:, 1], color=c, lw=2, marker="o", ms=4, capsize=3, label=name)
    ax.axhline(raw, color=c, lw=1, ls="--", alpha=0.6)
    ax.text(SIZES[-1] * 1.03, raw, f"raw {raw:.1f}%", color=c, fontsize=8, va="center")

ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
ax.set_xlabel("Labelled images from the new hospital used to fit T")
ax.set_ylabel("ECE on the remaining images (%)")
ax.set_title("Recalibrating at a new hospital", loc="left", fontsize=11, fontweight="bold", color="#1B2A33")
ax.legend(frameon=False); ax.grid(color="#E3E9EC")
fig.savefig(os.path.join(DIR, "calibration_site.png"), dpi=200, bbox_inches="tight")
json.dump(res, open(os.path.join(DIR, "calibration_site.json"), "w"), indent=2)
print(f"\nsaved {DIR}/calibration_site.json and calibration_site.png")
