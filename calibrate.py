"""Calibration check: are the model's confidences honest?

Runs on CPU in seconds. It reuses the per-image probabilities that clinical_eval.py saved
(results/probs_<name>.csv), so no GPU and no images are needed.

  1. Measures calibration on every dataset: ECE, NLL, Brier score, reliability diagram.
  2. Fits ONE temperature T on IDRiD validation only, then applies it unchanged to the
     external sets (Messidor-2, DDR) - an honest test of whether the fix transfers.

Usage
  python calibrate.py                      # fit on results/probs_idrid.csv
  python calibrate.py --fit probs_idrid.csv --dir results

Writes results/calibration.json and results/reliability_<name>.png
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--fit", default="probs_idrid.csv", help="file used to fit the temperature")
ap.add_argument("--bins", type=int, default=10)
args = ap.parse_args()


def load(path):
    rows = list(csv.DictReader(open(path)))
    P = np.array([[float(r[f"p{k}"]) for k in range(5)] for r in rows])
    Y = np.array([int(r["true"]) for r in rows])
    return np.clip(P, 1e-8, 1), Y


def scale(P, T):                      # temperature on log-probabilities
    z = np.log(P) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(P, Y):
    return float(-np.log(P[np.arange(len(Y)), Y]).mean())


def brier(P, Y):
    oh = np.eye(5)[Y]
    return float(((P - oh) ** 2).sum(1).mean())


def ece(P, Y, bins):
    conf, pred = P.max(1), P.argmax(1)
    acc = (pred == Y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            table.append((lo, hi, 0, None, None)); continue
        total += m.mean() * abs(acc[m].mean() - conf[m].mean())
        table.append((lo, hi, int(m.sum()), float(conf[m].mean()), float(acc[m].mean())))
    return float(total), table


def metrics(P, Y):
    e, _ = ece(P, Y, args.bins)
    return {"accuracy": round(float((P.argmax(1) == Y).mean()) * 100, 2),
            "mean_confidence": round(float(P.max(1).mean()) * 100, 2),
            "ECE": round(e * 100, 2), "NLL": round(nll(P, Y), 4), "Brier": round(brier(P, Y), 4)}


# ---------------- fit T on IDRiD validation only ----------------
Pf, Yf = load(os.path.join(args.dir, args.fit))
grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 400))
T = float(grid[np.argmin([nll(scale(Pf, t), Yf) for t in grid])])
print(f"Temperature fitted on {args.fit} ({len(Yf)} images): T = {T:.3f}"
      f"  ({'model was over-confident' if T > 1 else 'model was under-confident'})\n")

# ---------------- evaluate everywhere ----------------
res = {"fit_on": args.fit, "temperature": round(T, 4), "bins": args.bins, "datasets": {}}
INK, GRID, GREY, BLUE = "#1B2A33", "#E3E9EC", "#9AA8AF", "#0878A8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

for path in sorted(glob.glob(os.path.join(args.dir, "probs_*.csv"))):
    name = os.path.basename(path)[6:-4]
    P, Y = load(path)
    Pc = scale(P, T)
    before, after = metrics(P, Y), metrics(Pc, Y)
    res["datasets"][name] = {"n_images": int(len(Y)), "before": before, "after": after,
                             "fit_here": os.path.basename(path) == args.fit}
    print(f"{name:12s} n={len(Y):5d} | ECE {before['ECE']:5.2f}% -> {after['ECE']:5.2f}% | "
          f"NLL {before['NLL']:.3f} -> {after['NLL']:.3f} | conf {before['mean_confidence']:.1f}% "
          f"vs acc {before['accuracy']:.1f}%")

    # reliability diagram: before (grey) vs after (blue)
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls="--", zorder=1)
    for PP, col, lab in ((P, GREY, f"before (ECE {before['ECE']:.1f}%)"),
                         (Pc, BLUE, f"after T={T:.2f} (ECE {after['ECE']:.1f}%)")):
        _, tab = ece(PP, Y, args.bins)
        xs = [c for _, _, n, c, a in tab if n >= 5]
        ys = [a for _, _, n, c, a in tab if n >= 5]
        ax.plot(xs, ys, "-o", color=col, lw=2, ms=4, label=lab, zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Confidence (top class)"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability: {name}", loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.grid(color=GRID)
    fig.savefig(os.path.join(args.dir, f"reliability_{name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

json.dump(res, open(os.path.join(args.dir, "calibration.json"), "w"), indent=2)
print(f"\nsaved {args.dir}/calibration.json and reliability_*.png")
