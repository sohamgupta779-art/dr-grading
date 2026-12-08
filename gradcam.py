"""Grad-CAM heatmaps for a trained DR-grading checkpoint.

    .venv/bin/python gradcam.py --ckpt ckpt6_efficientnet_v2_s_s2.pt --arch efficientnet_v2_s \
        --data /mnt/groups/aid002-a3463-7ef7d056/competition_2026/val --per-class 2 --out results/gradcam

--data: a folder with one sub-folder per class (IDRiD layout), or --images a.jpg b.jpg ...
Saves one PNG per image (original | heatmap overlay, with true/predicted grade and confidence)
plus a summary grid gradcam_grid.png.
"""
import argparse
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

GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--arch", default="efficientnet_v2_s")
ap.add_argument("--data", help="class-folder dataset (e.g. IDRiD val)")
ap.add_argument("--images", nargs="*", help="individual image files")
ap.add_argument("--per-class", type=int, default=2)
ap.add_argument("--classmap", default="class_to_idx.txt")
ap.add_argument("--out", default="results/gradcam")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- model (plain PyTorch, not TorchScript, so we can hook layers) ----
m = getattr(models, args.arch)(weights=None)
if args.arch.startswith("efficientnet"):
    m.classifier[0] = nn.Dropout(0.4)
m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 5)
m.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
m = m.to(device).eval()
target_layer = m.features[-1]  # last conv block

acts, grads = {}, {}
target_layer.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
target_layer.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))

tf = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def gradcam(path):
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device).requires_grad_(True)
    out = m(x)
    prob = F.softmax(out, 1)[0]
    pred = int(prob.argmax())
    m.zero_grad()
    out[0, pred].backward()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)          # channel weights
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))       # weighted activation map
    cam = F.interpolate(cam, size=(512, 512), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return np.array(img.resize((512, 512))), cam.detach().cpu().numpy(), pred, float(prob[pred])


# ---- collect images ----
items = []  # (path, true_label or None)
if args.data:
    classmap = json.load(open(args.classmap))
    for cls, idx in sorted(classmap.items(), key=lambda kv: kv[1]):
        d = os.path.join(args.data, cls)
        fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        items += [(os.path.join(d, f), idx) for f in fs[: args.per_class]]
for p in args.images or []:
    items.append((p, None))

# ---- render ----
results = []
for path, y in items:
    img, cam, pred, conf = gradcam(path)
    results.append((path, y, img, cam, pred, conf))
    fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
    ax[0].imshow(img); ax[0].set_title("Original"); ax[0].axis("off")
    ax[1].imshow(img); ax[1].imshow(cam, cmap="jet", alpha=0.45); ax[1].axis("off")
    title = f"Pred: {GRADES[pred]} ({conf:.0%})" + (f"  |  True: {GRADES[y]}" if y is not None else "")
    ax[1].set_title(title)
    fig.tight_layout()
    name = os.path.splitext(os.path.basename(path))[0]
    fig.savefig(os.path.join(args.out, f"{name}_gradcam.png"), dpi=120)
    plt.close(fig)
    print(f"{name}: pred {GRADES[pred]} ({conf:.0%})" + (f", true {GRADES[y]}" if y is not None else ""), flush=True)

# summary grid: overlays only
n = len(results)
cols = min(5, n)
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.9 * rows), squeeze=False)
for k, ax in enumerate(axes.flat):
    ax.axis("off")
    if k >= n:
        continue
    path, y, img, cam, pred, conf = results[k]
    ax.imshow(img); ax.imshow(cam, cmap="jet", alpha=0.45)
    ok = "" if y is None else (" ✓" if y == pred else " ✗")
    ax.set_title((f"True {GRADES[y]}\n" if y is not None else "") + f"Pred {GRADES[pred]} {conf:.0%}{ok}", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "gradcam_grid.png"), dpi=130)
print("saved to", args.out)
