"""IDRiD v3: 3-backbone ensemble + built-in TTA + EMA + mixup, exported as ONE TorchScript file.

Input contract is unchanged (Resize 512 + ImageNet norm), so evaluate.py needs no edits.

Usage (run in a terminal so it survives a closed browser tab):
    nohup .venv/bin/python train_v3.py > v3.log 2>&1 &
    tail -f v3.log
Final submission (after you're happy with val results) - also trains on val:
    FINAL=1 nohup .venv/bin/python train_v3.py > v3_final.log 2>&1 &

Each backbone's weights are checkpointed (ckpt_*.pt); if the run crashes, rerun
and finished backbones are skipped. Delete ckpt_*.pt to retrain from scratch.
"""
import copy
import json
import os
import random
import time
from typing import List

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ---------------- config ----------------
DATA_DIR = "/mnt/groups/aid002-a3463-7ef7d056/competition_2026"
IMG_SIZE = 512                      # must match evaluate.py
FINAL = os.environ.get("FINAL", "0") == "1"
# (arch, epochs, lr, weight_decay)
BACKBONES = [
    ("efficientnet_b2", 30, 3e-4, 1e-4),
    ("convnext_tiny", 30, 1e-4, 0.05),
    ("efficientnet_v2_s", 30, 2e-4, 1e-4),
]
BATCH = 8
MIXUP_P = 0.5
MIXUP_ALPHA = 0.4
EMA_DECAY = 0.998
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
base_dir = os.path.dirname(os.path.abspath(__file__))
classmap = json.load(open(os.path.join(base_dir, "class_to_idx.txt")))
NUM_CLASSES = len(classmap)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
print(f"device={device}  FINAL={FINAL}", flush=True)


# ---------------- data (cached at 512 in RAM) ----------------
def load_split(split):
    items = []
    for cls, idx in classmap.items():
        d = os.path.join(DATA_DIR, split, cls)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                img = Image.open(os.path.join(d, f)).convert("RGB")
                items.append((img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), idx))
    print(f"{split}: {len(items)} images", flush=True)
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
    transforms.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.9, 1.15)),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.08)),
])
val_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

t0 = time.time()
train_items, val_items = load_split("train"), load_split("val")
if FINAL:
    train_items = train_items + val_items
    print("FINAL mode: training on train+val (val scores below are NOT honest)", flush=True)
print(f"cached in {time.time() - t0:.0f}s", flush=True)

train_loader = DataLoader(CachedDS(train_items, train_tf), batch_size=BATCH, shuffle=True,
                          num_workers=4, drop_last=True, persistent_workers=True)
val_loader = DataLoader(CachedDS(val_items, val_tf), batch_size=16, num_workers=2)

counts = torch.bincount(torch.tensor([y for _, y in train_items]), minlength=NUM_CLASSES).float()
class_w = (counts.sum() / counts).sqrt()
class_w = (class_w / class_w.mean()).to(device)
print("class counts:", counts.int().tolist(), flush=True)


# ---------------- models ----------------
def build_model(arch):
    m = getattr(models, arch)(weights="DEFAULT")
    if arch.startswith("efficientnet"):
        m.classifier[0] = nn.Dropout(0.4)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    elif arch.startswith("convnext"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    else:
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


class TTAEnsemble(nn.Module):
    """Averages softmax over all backbones x 4 flips. Returns log-probs (argmax-compatible)."""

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


@torch.no_grad()
def evaluate(model, loader, is_logprob=False):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    hit = torch.zeros(NUM_CLASSES)
    n = torch.zeros(NUM_CLASSES)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        out = out.float()
        loss_sum += (F.nll_loss(out, y, reduction="sum") if is_logprob
                     else F.cross_entropy(out, y, reduction="sum")).item()
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for c in range(NUM_CLASSES):
            m = y == c
            hit[c] += (pred[m] == c).sum().item()
            n[c] += m.sum().item()
    per_cls = (100 * hit / n.clamp(min=1)).round().int().tolist()
    return 100 * correct / total, loss_sum / total, per_cls


def ema_update(ema, model, decay):
    with torch.no_grad():
        for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(decay).add_(m.detach(), alpha=1 - decay)
            else:
                e.copy_(m)


def train_one(arch, epochs, lr, wd):
    ckpt = os.path.join(base_dir, f"ckpt_{arch}{'_final' if FINAL else ''}.pt")
    model = build_model(arch).to(device)
    if os.path.exists(ckpt):
        print(f"[{arch}] found {os.path.basename(ckpt)}, skipping training", flush=True)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        return model

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.1)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_loader),
                                          pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    beta = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA)
    best, best_state, step = (-1.0, float("inf")), None, 0

    for ep in range(1, epochs + 1):
        t = time.time()
        model.train()
        tl, tn = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            mix = random.random() < MIXUP_P
            if mix:
                lam = beta.sample().item()
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = lam * crit(out, y) + (1 - lam) * crit(out, y[idx]) if mix else crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            ema_update(ema, model, min(EMA_DECAY, (1 + step) / (10 + step)))
            tl += loss.item() * y.size(0)
            tn += y.size(0)

        va, vl, pc = evaluate(ema, val_loader)
        msg = (f"[{arch}] ep {ep:02d} | train loss {tl / tn:.3f} | EMA val loss {vl:.3f} "
               f"acc {va:.1f}% | per-class {pc} | {time.time() - t:.0f}s")
        if FINAL:
            best_state = ema.state_dict()  # use last EMA weights
        elif va > best[0] or (va == best[0] and vl < best[1]):
            best = (va, vl)
            best_state = copy.deepcopy(ema.state_dict())
            msg += "  <- best"
        print(msg, flush=True)

    ema.load_state_dict(best_state)
    torch.save(ema.state_dict(), ckpt)
    if not FINAL:
        print(f"[{arch}] best EMA val acc {best[0]:.2f}%", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return ema


# ---------------- run ----------------
nets = []
for arch, ep, lr, wd in BACKBONES:
    nets.append(train_one(arch, ep, lr, wd).eval())
    va, _, pc = evaluate(TTAEnsemble([nets[-1]]).to(device), val_loader, is_logprob=True)
    print(f"[{arch}] with TTA: val acc {va:.2f}% per-class {pc}", flush=True)

ens = TTAEnsemble(nets).to(device).eval()
va, vl, pc = evaluate(ens, val_loader, is_logprob=True)
print(f"=== ENSEMBLE + TTA: val acc {va:.2f}%  loss {vl:.3f}  per-class {pc} ===", flush=True)

# ---------------- export (single TorchScript file) ----------------
ens = ens.to("cpu").eval()
scripted = torch.jit.script(ens)
out_path = os.path.join(base_dir, "idrid_model.pth")
scripted.save(out_path)
# sanity check: reload and run once
chk = torch.jit.load(out_path)
with torch.no_grad():
    print("reload check output shape:", tuple(chk(torch.randn(1, 3, 256, 256)).shape), flush=True)
print(f"file size: {os.path.getsize(out_path) / 1e6:.0f} MB", flush=True)
print(f"Saved {out_path}", flush=True)
