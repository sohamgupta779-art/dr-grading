"""Clinical evaluation of a DR-grading model (TorchScript .pth).

Two analyses that screening programmes care about:
  1. Referable DR (grade >= 2 = refer to an eye doctor): AUC, sensitivity, specificity
  2. "Refer when unsure": accuracy when the model only answers its most confident X% of images

Usage
  # class-folder dataset (IDRiD val)
  python clinical_eval.py MODEL.pth --folders /path/to/val --name idrid
  # CSV + image dir (Messidor-2, DDR)
  python clinical_eval.py MODEL.pth --csv labels.csv --images img_dir --name messidor2

Writes results/clinical_<name>.json, results/roc_<name>.png, results/coverage_<name>.png
and results/probs_<name>.csv (per-image probabilities, so analyses can be redone without the GPU).
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--folders", help="dataset with one sub-folder per class")
ap.add_argument("--classmap", default="class_to_idx.txt")
ap.add_argument("--csv", help="CSV with image id + grade (0-4)")
ap.add_argument("--images", help="image directory for --csv")
ap.add_argument("--name", required=True)
ap.add_argument("--out", default="results")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tf = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

# ---------------- collect (path, grade) ----------------
items = []
if args.folders:
    cm = json.load(open(args.classmap))
    for cls, idx in cm.items():
        d = os.path.join(args.folders, cls)
        items += [(os.path.join(d, f), idx) for f in sorted(os.listdir(d))
                  if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif"))]
else:
    files = {}
    for root, _, fs in os.walk(args.images):
        for f in fs:
            p = os.path.join(root, f)
            files[f.lower()] = p
            files[os.path.splitext(f)[0].lower()] = p
    rows = list(csv.DictReader(open(args.csv)))
    cols = {c.lower(): c for c in rows[0]}
    ic = next(cols[c] for c in ("image_id", "image", "id_code", "filename") if c in cols)
    gc = next(cols[c] for c in ("adjudicated_dr_grade", "diagnosis", "level", "grade") if c in cols)
    for r in rows:
        g = str(r[gc]).strip()
        if g in ("", "nan"):
            continue
        n = str(r[ic]).strip().lower()
        p = files.get(n) or files.get(os.path.splitext(n)[0])
        if p and int(float(g)) <= 4:
            items.append((p, int(float(g))))
print(f"{args.name}: {len(items)} images", flush=True)

# ---------------- predict ----------------
model = torch.jit.load(args.model, map_location=device).eval()
probs = []
with torch.no_grad():
    for i in range(0, len(items), 16):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in items[i:i + 16]]).to(device)
        probs.append(model(x).float().exp().cpu())  # model returns log-probabilities
        if (i // 16) % 25 == 0:
            print(f"  {i + x.shape[0]}/{len(items)}", flush=True)
P = torch.cat(probs).numpy()
P = P / P.sum(1, keepdims=True)
Y = np.array([y for _, y in items])
pred = P.argmax(1)

with open(os.path.join(args.out, f"probs_{args.name}.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "true", "p0", "p1", "p2", "p3", "p4"])
    for (p, y), pr in zip(items, P):
        w.writerow([os.path.basename(p), y] + [f"{v:.5f}" for v in pr])


# ---------------- 1. referable DR ----------------
def roc_auc(score, label):
    order = np.argsort(-score)
    s, l = score[order], label[order]
    P_, N_ = l.sum(), (1 - l).sum()
    tpr, fpr, tp, fp = [0.0], [0.0], 0, 0
    for i in range(len(s)):
        tp += l[i]; fp += 1 - l[i]
        if i == len(s) - 1 or s[i] != s[i + 1]:
            tpr.append(tp / P_); fpr.append(fp / N_)
    tpr, fpr = np.array(tpr), np.array(fpr)
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2)), fpr, tpr


ref_true = (Y >= 2).astype(int)
ref_score = P[:, 2:].sum(1)                     # probability of grade >= 2
auc, fpr, tpr = roc_auc(ref_score, ref_true)


def sens_spec(th):
    pr = ref_score >= th
    tp = int(((pr == 1) & (ref_true == 1)).sum()); fn = int(((pr == 0) & (ref_true == 1)).sum())
    tn = int(((pr == 0) & (ref_true == 0)).sum()); fp = int(((pr == 1) & (ref_true == 0)).sum())
    return tp / max(1, tp + fn), tn / max(1, tn + fp)


sens50, spec50 = sens_spec(0.5)
# operating point with >= 90% sensitivity (typical screening target)
ths = np.sort(np.unique(ref_score))[::-1]
th90 = next((t for t in ths if sens_spec(t)[0] >= 0.90), ths[-1])
sens90, spec90 = sens_spec(th90)

# ---------------- 2. refer when unsure ----------------
conf = P.max(1)
order = np.argsort(-conf)
correct = (pred == Y)[order]
cov_grid = np.linspace(0.1, 1.0, 46)
acc_at = [float(correct[: max(1, int(round(c * len(Y))))].mean()) for c in cov_grid]
cov_table = {f"{int(c * 100)}%": round(float(correct[: max(1, int(round(c * len(Y))))].mean()) * 100, 2)
             for c in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)}

res = {
    "dataset": args.name, "n_images": int(len(Y)),
    "accuracy_5class": round(float((pred == Y).mean()) * 100, 2),
    "referable_DR": {"n_referable": int(ref_true.sum()), "AUC": round(auc, 4),
                     "threshold_0.5": {"sensitivity": round(sens50 * 100, 2), "specificity": round(spec50 * 100, 2)},
                     "sensitivity_90_point": {"threshold": round(float(th90), 4),
                                              "sensitivity": round(sens90 * 100, 2), "specificity": round(spec90 * 100, 2)}},
    "accuracy_at_coverage": cov_table,
}
json.dump(res, open(os.path.join(args.out, f"clinical_{args.name}.json"), "w"), indent=2)
print(json.dumps(res, indent=2))

# ---------------- figures ----------------
TEAL, ORANGE, INK, GRID = "#0878A8", "#D9792B", "#1B2A33", "#E3E9EC"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": GRID, "font.size": 10})
fig, ax = plt.subplots(figsize=(4.4, 4.2))
ax.plot(fpr, tpr, color=TEAL, lw=2, label=f"AUC = {auc:.3f}")
ax.plot([0, 1], [0, 1], color="#B8C4CA", lw=1, ls="--")
ax.scatter([1 - spec90], [sens90], color=ORANGE, zorder=3, s=40,
           label=f"Sens {sens90 * 100:.0f}% / Spec {spec90 * 100:.0f}%")
ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
ax.set_title(f"Referable DR (grade ≥ 2): {args.name}", loc="left", fontsize=11, color=INK, fontweight="bold")
ax.legend(frameon=False, loc="lower right"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
fig.savefig(os.path.join(args.out, f"roc_{args.name}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(cov_grid * 100, np.array(acc_at) * 100, color=TEAL, lw=2)
ax.axhline(res["accuracy_5class"], color="#B8C4CA", ls="--", lw=1)
ax.text(12, res["accuracy_5class"] + 0.8, "answer everything", color="#5E7480", fontsize=8.5)
ax.set_xlabel("Coverage: share of images the model answers (%)"); ax.set_ylabel("5-grade accuracy (%)")
ax.set_xlim(100, 10)
ax.set_title(f"Refer when unsure: {args.name}", loc="left", fontsize=11, color=INK, fontweight="bold")
fig.savefig(os.path.join(args.out, f"coverage_{args.name}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("saved figures to", args.out)
