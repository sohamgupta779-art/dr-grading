"""Improved IDRiD training: pretrained EfficientNet + class balancing + AdamW/cosine + AMP.
Eval transform is unchanged (Resize 512 + ImageNet norm), so evaluate.py needs no edits.
Run:  .venv/bin/python train_v2.py   (or  %run train_v2.py  in the notebook)
"""
import copy
import json
import os

import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ---------------- config ----------------
DATA_DIR = "/mnt/groups/aid002-a3463-7ef7d056/competition_2026"
IMG_SIZE = 512          # keep 512: must match evaluate.py
EPOCHS = 30
BATCH = 8
LR = 3e-4
WD = 1e-4
SEED = 42
ARCH = "efficientnet_b2"  # alternatives: efficientnet_b0, convnext_tiny, resnet50

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_dir = os.path.dirname(os.path.abspath(__file__))
classmap = json.load(open(os.path.join(base_dir, "class_to_idx.txt")))
num_classes = len(classmap)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ------------- data (cached at 512 in RAM: big speed-up over 3400px PNGs) -------------
def load_split(split):
    items = []
    for cls, idx in classmap.items():
        d = os.path.join(DATA_DIR, split, cls)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                img = Image.open(os.path.join(d, f)).convert("RGB")
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)  # same as eval Resize
                items.append((img, idx))
    print(f"{split}: {len(items)} images")
    return items


class CachedDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, y = self.items[i]
        return self.tf(img), y


train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
val_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

train_items, val_items = load_split("train"), load_split("val")
train_loader = DataLoader(CachedDS(train_items, train_tf), batch_size=BATCH, shuffle=True,
                          num_workers=4, drop_last=True)
val_loader = DataLoader(CachedDS(val_items, val_tf), batch_size=16, num_workers=4)

# class weights (inverse sqrt frequency) for the imbalance (mild has only 16)
counts = torch.bincount(torch.tensor([y for _, y in train_items]), minlength=num_classes).float()
class_w = (counts.sum() / counts).sqrt()
class_w = class_w / class_w.mean()
print("class counts:", counts.tolist(), "weights:", [round(w, 2) for w in class_w.tolist()])


# ---------------- model ----------------
def build_model(arch):
    if arch.startswith("efficientnet"):
        m = getattr(models, arch)(weights="DEFAULT")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif arch.startswith("convnext"):
        m = getattr(models, arch)(weights="DEFAULT")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:  # resnet
        m = getattr(models, arch)(weights="DEFAULT")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


model = build_model(ARCH).to(device)
loss_fn = nn.CrossEntropyLoss(weight=class_w.to(device), label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
steps = EPOCHS * len(train_loader)
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

# ---------------- train ----------------
best = (-1.0, float("inf"))  # (val acc, val loss)
best_state = None
for epoch in range(1, EPOCHS + 1):
    model.train()
    tl, tc, tn = 0.0, 0, 0
    for x, y in tqdm(train_loader, leave=False):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
            loss = loss_fn(out, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tl += loss.item() * y.size(0)
        tc += (out.argmax(1) == y).sum().item()
        tn += y.size(0)

    model.eval()
    vl, vc, vn = 0.0, 0, 0
    per_cls = torch.zeros(num_classes)
    per_cls_n = torch.zeros(num_classes)
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            vl += nn.functional.cross_entropy(out, y, reduction="sum").item()
            pred = out.argmax(1)
            vc += (pred == y).sum().item()
            vn += y.size(0)
            for c in range(num_classes):
                m = y == c
                per_cls[c] += (pred[m] == c).sum().item()
                per_cls_n[c] += m.sum().item()
    va, vloss = 100 * vc / vn, vl / vn
    pc = (100 * per_cls / per_cls_n.clamp(min=1)).round().int().tolist()
    print(f"Ep {epoch:02d} | train loss {tl/tn:.3f} acc {100*tc/tn:.1f}% | "
          f"val loss {vloss:.3f} acc {va:.1f}% | per-class {pc}")
    if va > best[0] or (va == best[0] and vloss < best[1]):
        best = (va, vloss)
        best_state = copy.deepcopy(model.state_dict())
        print(f"   -> new best val acc {va:.1f}%")

print(f"Best Val Accuracy: {best[0]:.2f}%")

# ---------------- export (TorchScript, as the platform requires) ----------------
model.load_state_dict(best_state)
model = model.to("cpu").eval()
try:
    scripted = torch.jit.script(model)
except Exception as e:
    print("jit.script failed, falling back to trace:", e)
    scripted = torch.jit.trace(model, torch.randn(1, 3, IMG_SIZE, IMG_SIZE))
scripted.save(os.path.join(base_dir, "idrid_model.pth"))
print("Saved idrid_model.pth")
