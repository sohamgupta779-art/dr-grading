"""Try every combination of saved checkpoints (v3 + v4) with TTA on IDRiD val, print the
best subsets, and export the best one as idrid_model.pth. No training.

    .venv/bin/python select_ensemble.py               # search + export best
    SUBSET=0,3 .venv/bin/python select_ensemble.py    # export a specific subset (indices printed)
    FINAL=1 ...                                       # use the *_final checkpoints instead
Note: choosing the subset on val makes the val score a bit optimistic.
"""
import itertools
import json
import os
from typing import List

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models, transforms

DATA_DIR = "/mnt/groups/aid002-a3463-7ef7d056/competition_2026"
IMG_SIZE = 512
FINAL = os.environ.get("FINAL", "0") == "1"
base_dir = os.path.dirname(os.path.abspath(__file__))
classmap = json.load(open(os.path.join(base_dir, "class_to_idx.txt")))
NUM_CLASSES = len(classmap)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
suf = "_final" if FINAL else ""

CANDIDATES = [  # (label, arch, checkpoint file)
    ("v4 effv2s", "efficientnet_v2_s", f"ckpt4_efficientnet_v2_s{suf}.pt"),
    ("v4 convnext", "convnext_tiny", f"ckpt4_convnext_tiny{suf}.pt"),
    ("v4 effb3", "efficientnet_b3", f"ckpt4_efficientnet_b3{suf}.pt"),
    ("v3 effb2", "efficientnet_b2", f"ckpt_efficientnet_b2{suf}.pt"),
    ("v3 convnext", "convnext_tiny", f"ckpt_convnext_tiny{suf}.pt"),
    ("v3 effv2s", "efficientnet_v2_s", f"ckpt_efficientnet_v2_s{suf}.pt"),
]
# v6 checkpoints are added automatically: ckpt6_<arch>_s<seed>[_final].pt
import glob
import re
for f in sorted(glob.glob(os.path.join(base_dir, "ckpt6_*.pt"))):
    m6 = re.match(r"ckpt6_(.+)_s(\d+)(_final)?\.pt$", os.path.basename(f))
    if m6 and bool(m6.group(3)) == FINAL:
        CANDIDATES.append((f"v6 {m6.group(1).replace('efficientnet_', 'eff')} s{m6.group(2)}",
                           m6.group(1), os.path.basename(f)))


def build_model(arch):
    m = getattr(models, arch)(weights=None)
    if arch.startswith("efficientnet"):
        m.classifier[0] = nn.Dropout(0.4)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    return m


class TTAEnsemble(nn.Module):
    def __init__(self, nets: List[nn.Module]):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
        probs: List[torch.Tensor] = []
        for net in self.nets:
            for v in views:
                probs.append(F.softmax(net(v), dim=1))
        return torch.log(torch.stack(probs, 0).mean(0) + 1e-8)


# ---- val data ----
tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
xs, ys = [], []
for cls, idx in classmap.items():
    d = os.path.join(DATA_DIR, "val", cls)
    for f in sorted(os.listdir(d)):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            xs.append(tf(Image.open(os.path.join(d, f)).convert("RGB")))
            ys.append(idx)
X, Y = torch.stack(xs), torch.tensor(ys)
print(f"val images: {len(Y)}", flush=True)

# ---- per-model TTA probabilities ----
nets, labels, probs = [], [], []
for label, arch, ck in CANDIDATES:
    path = os.path.join(base_dir, ck)
    if not os.path.exists(path):
        print(f"skip {label}: {ck} not found", flush=True)
        continue
    m = build_model(arch)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m = m.to(device).eval()
    tta = TTAEnsemble([m]).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            out.append(tta(X[i:i + 16].to(device)).exp().cpu())
    p = torch.cat(out)
    acc = 100 * (p.argmax(1) == Y).float().mean().item()
    print(f"[{len(nets)}] {label:12s} TTA val acc {acc:.2f}%", flush=True)
    nets.append(m.cpu())
    labels.append(label)
    probs.append(p)
    torch.cuda.empty_cache()


def score(idx):
    p = torch.stack([probs[i] for i in idx]).mean(0)
    pred = p.argmax(1)
    acc = 100 * (pred == Y).float().mean().item()
    nll = F.nll_loss(torch.log(p + 1e-8), Y).item()
    return acc, nll, pred


# ---- search all subsets ----
results = []
for r in range(1, len(nets) + 1):
    for idx in itertools.combinations(range(len(nets)), r):
        acc, nll, _ = score(idx)
        results.append((acc, -nll, idx))
results.sort(reverse=True)
print("\nTop subsets (acc, val loss):", flush=True)
for acc, nnll, idx in results[:10]:
    print(f"  {acc:6.2f}%  loss {-nnll:.3f}  {list(idx)}  {[labels[i] for i in idx]}", flush=True)

if os.environ.get("SUBSET"):
    chosen = tuple(int(i) for i in os.environ["SUBSET"].split(","))
else:
    chosen = results[0][2]
acc, nll, pred = score(chosen)
pc = [round(100 * ((pred == c) & (Y == c)).sum().item() / max(1, (Y == c).sum().item())) for c in range(NUM_CLASSES)]
print(f"\nExporting {[labels[i] for i in chosen]}: val acc {acc:.2f}%  loss {nll:.3f}  per-class {pc}", flush=True)

class HalfWrap(nn.Module):
    """fp16 weights (half the file size); takes/returns float32 like the original."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.to(torch.float16)).float()


ens = TTAEnsemble([nets[i] for i in chosen]).eval()
if os.environ.get("HALF", "0") == "1":
    ens = HalfWrap(ens.half()).eval()
    # verify fp16 accuracy on val
    ens = ens.to(device)
    with torch.no_grad():
        pr = torch.cat([ens(X[i:i + 16].to(device)).argmax(1).cpu() for i in range(0, len(X), 16)])
    print(f"fp16 check: val acc {100 * (pr == Y).float().mean().item():.2f}%", flush=True)
    ens = ens.cpu()
for p in ens.parameters():
    p.requires_grad_(False)
out_path = os.path.join(base_dir, "idrid_model.pth")
torch.jit.script(ens).save(out_path)
with torch.no_grad():
    print("reload check:", tuple(torch.jit.load(out_path)(torch.randn(1, 3, 256, 256)).shape))
print(f"Saved {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)", flush=True)