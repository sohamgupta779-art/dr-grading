"""Does Grad-CAM look at real lesions? Quantitative check against pixel-level lesion masks (DDR).

    python lesion_cam.py --ckpt ckpt7_efficientnet_v2_s_s2.pt --name v7 \
        --images ~/ddr_les/lesion_segmentation/images/test \
        --ann ~/ddr_les/lesion_segmentation/annotations/tet

For each image with at least one lesion:
  * Grad-CAM for the most likely DR grade (grades 1-4: "what makes this image look diseased")
  * Pointing game: is the heatmap's peak on a lesion (mask dilated by --tol px at 512 px)?
    Baseline = share of the retina covered by the dilated lesion mask (a random point inside the retina).
  * Energy-in-lesion: share of heatmap mass on lesions, vs. the lesion share of the retina (lift = ratio).
  * Pixel AUC: heatmap as a lesion detector inside the retina.
Writes results/lesioncam_<name>.json, results/lesioncam_<name>.csv and results/lesioncam_<name>.png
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
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models, transforms

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--arch", default="efficientnet_v2_s")
ap.add_argument("--images", required=True)
ap.add_argument("--ann", required=True, help="folder with EX/ HE/ MA/ SE/ sub-folders of masks")
ap.add_argument("--name", required=True)
ap.add_argument("--tol", type=int, default=16, help="mask dilation in px at 512x512")
ap.add_argument("--out", default="results")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 512
LESIONS = ["MA", "HE", "EX", "SE"]
NAMES = {"MA": "microaneurysms", "HE": "haemorrhages", "EX": "hard exudates", "SE": "soft exudates"}

m = getattr(models, args.arch)(weights=None)
if args.arch.startswith("efficientnet"):
    m.classifier[0] = nn.Dropout(0.4)
m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 5)
m.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
m = m.to(device).eval()
acts, grads = {}, {}
m.features[-1].register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
m.features[-1].register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
tf = transforms.Compose([transforms.Resize((S, S)), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def gradcam(img):
    x = tf(img).unsqueeze(0).to(device)
    out = m(x)
    prob = F.softmax(out, 1)[0]
    target = 1 + int(prob[1:].argmax())          # most likely DR grade (1-4)
    m.zero_grad()
    out[0, target].backward()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), int(prob.argmax()), prob.detach().cpu().numpy()


def find_mask(folder, stem):
    if not os.path.isdir(folder):
        return None
    for ext in (".tif", ".tiff", ".png", ".jpg"):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def load_mask(p):
    a = np.array(Image.open(p).convert("L").resize((S, S), Image.NEAREST))
    return a > 0


def dilate(mask, r):
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    k = 2 * r + 1
    return (F.max_pool2d(t, k, stride=1, padding=r)[0, 0] > 0).numpy()


def pixel_auc(score, label):
    if label.all() or not label.any():
        return float("nan")
    r = np.argsort(np.argsort(score))  # ranks (ties broken arbitrarily; fine at this resolution)
    n1 = label.sum(); n0 = len(label) - n1
    return float((r[label].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


rows, examples = [], []
files = sorted(f for f in os.listdir(args.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
for k, f in enumerate(files):
    stem = os.path.splitext(f)[0]
    img = Image.open(os.path.join(args.images, f)).convert("RGB")
    masks = {}
    for les in LESIONS:
        p = find_mask(os.path.join(args.ann, les), stem)
        masks[les] = load_mask(p) if p else np.zeros((S, S), bool)
    union = np.any(np.stack(list(masks.values())), 0)
    if not union.any():
        continue
    small = np.array(img.resize((S, S)))
    retina = small.mean(2) > 15
    cam, pred, prob = gradcam(img)
    tol_union = dilate(union, args.tol) & retina
    py, px = np.unravel_index(np.argmax(cam * retina), cam.shape)
    hit = bool(tol_union[py, px])
    base = float(tol_union.sum() / max(1, retina.sum()))
    camr = cam * retina
    energy = float(camr[union].sum() / max(1e-8, camr.sum()))
    area = float(union.sum() / max(1, retina.sum()))
    ds = (slice(None, None, 4), slice(None, None, 4))           # 128x128 for pixel AUC
    rr = retina[ds]
    auc = pixel_auc(cam[ds][rr], dilate(union, 2)[ds][rr])
    per = {les: (bool(dilate(masks[les], args.tol)[py, px]) if masks[les].any() else None) for les in LESIONS}
    rows.append(dict(image=f, pred=pred, hit=hit, baseline=base, energy=energy, area=area, auc=auc,
                     **{f"has_{l}": bool(masks[l].any()) for l in LESIONS},
                     **{f"hit_{l}": per[l] for l in LESIONS}))
    if len(examples) < 6 and union.sum() > 400:
        examples.append((small, union, cam, (px, py), hit, f))
    if k % 25 == 0:
        print(f"  {k}/{len(files)}", flush=True)

n = len(rows)
hit = np.mean([r["hit"] for r in rows])
base = np.mean([r["baseline"] for r in rows])
energy = np.mean([r["energy"] for r in rows])
area = np.mean([r["area"] for r in rows])
aucs = [r["auc"] for r in rows if not np.isnan(r["auc"])]
summary = {
    "model": args.name, "images_with_lesions": n, "tolerance_px_at_512": args.tol,
    "pointing_game": {"heatmap_peak_on_lesion_%": round(100 * hit, 1),
                      "random_point_baseline_%": round(100 * base, 1),
                      "lift": round(hit / max(1e-8, base), 2)},
    "energy_in_lesions": {"heatmap_share_on_lesions_%": round(100 * energy, 1),
                          "lesion_share_of_retina_%": round(100 * area, 1),
                          "lift": round(energy / max(1e-8, area), 2)},
    "pixel_AUC_mean": round(float(np.mean(aucs)), 3),
    "pointing_by_lesion_type_%": {NAMES[l]: {"peak_on_this_lesion_%": (round(100 * float(np.mean([r[f"hit_{l}"] for r in rows if r[f"has_{l}"]])), 1)
                                                                        if any(r[f"has_{l}"] for r in rows) else None),
                                              "images": int(sum(r[f"has_{l}"] for r in rows))} for l in LESIONS},
}
json.dump(summary, open(os.path.join(args.out, f"lesioncam_{args.name}.json"), "w"), indent=2)
with open(os.path.join(args.out, f"lesioncam_{args.name}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(json.dumps(summary, indent=2))

# figure: image + lesion outline + heatmap peak
if examples:
    fig, axes = plt.subplots(2, len(examples), figsize=(3.0 * len(examples), 7.0), squeeze=False)
    for j, (small, union, cam, (px, py), h, f) in enumerate(examples):
        axes[0, j].imshow(small); axes[0, j].contour(union, levels=[0.5], colors="yellow", linewidths=0.6)
        axes[0, j].set_title("Lesions (expert mask)", fontsize=9)
        axes[1, j].imshow(small); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, j].contour(union, levels=[0.5], colors="white", linewidths=0.4)
        axes[1, j].plot(px, py, marker="x", color="white", markersize=9, mew=2)
        axes[1, j].set_title(("Peak on lesion ✓" if h else "Peak off lesion ✗"), fontsize=9)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle(f"Grad-CAM vs expert lesion masks ({args.name}): peak on lesion {100 * hit:.0f}% "
                 f"vs {100 * base:.0f}% by chance", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"lesioncam_{args.name}.png"), dpi=150)
print("saved to", args.out)
