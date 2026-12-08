"""IDRiD v7 (portfolio): v6 recipe + DDR training data in stage-1 pretraining.
Stage 1: APTOS 2019 + DDR train/valid + IDRiD train  ->  Stage 2: IDRiD train.
Needs ~/aptos512 (prep_aptos.py) and ~/ddr512 (prep_ddr.py).
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup .venv/bin/python train_v7.py > v7.log 2>&1 &
Exports one TorchScript (with TTA) per model: idrid_v7_<arch>_s<seed>.pth
NOTE: DDR test is no longer an external test after this (DDR train is used); Messidor-2 stays external.

(history) IDRiD v6 (= v4 + longer APTOS pretraining, seed ensemble, EfficientNetV2-M).
IDRiD v4: APTOS-2019 pretraining -> IDRiD fine-tuning, ordinal-aware loss,
3-backbone ensemble + built-in TTA + EMA, exported as ONE TorchScript file.

Input contract unchanged (Resize 512 + ImageNet norm) -> evaluate.py needs no edits.

Needs ~/aptos512 from prep_aptos.py.
    nohup .venv/bin/python train_v4.py > v4.log 2>&1 &      # val-honest run
    FINAL=1 nohup .venv/bin/python train_v4.py > v4_final.log 2>&1 &   # also fine-tunes on val
Checkpoints: ckpt4_<arch>_stage1.pt (APTOS-pretrained, reused by FINAL runs too)
             ckpt4_<arch>[_final].pt (fine-tuned). Delete them to retrain.
"""
import copy
import csv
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
APTOS_DIR = os.path.expanduser("~/aptos512")
DDR_DIR = os.path.expanduser("~/ddr512")
IMG_SIZE = 512
FINAL = os.environ.get("FINAL", "0") == "1"
# (arch, stage1 epochs, stage1 lr, stage2 epochs, stage2 lr, weight_decay)
# (arch, seed, batch, stage1 epochs, stage1 lr, stage2 epochs, stage2 lr, weight_decay)
BACKBONES = [
    ("efficientnet_v2_s", 1, 8, 8, 3e-4, 20, 1e-4, 1e-4),
    ("efficientnet_v2_s", 2, 8, 8, 3e-4, 20, 1e-4, 1e-4),
]
BATCH = 8
MIXUP_P = 0.4
MIXUP_ALPHA = 0.4
ORD_W = 0.5          # weight of ordinal (expected-grade) loss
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
GRADES = torch.arange(NUM_CLASSES, dtype=torch.float32, device=device)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
print(f"device={device}  FINAL={FINAL}", flush=True)


# ---------------- data ----------------
def load_idrid(split):
    items = []
    for cls, idx in classmap.items():
        d = os.path.join(DATA_DIR, split, cls)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                img = Image.open(os.path.join(d, f)).convert("RGB")
                items.append((img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), idx))
    print(f"IDRiD {split}: {len(items)}", flush=True)
    return items


def load_csv_dir(d, name):
    """Lazy list of (path, label) from <d>/labels.csv (image files already 512x512 JPEG)."""
    items = []
    for r in csv.DictReader(open(os.path.join(d, "labels.csv"))):
        key = r.get("id_code") or r.get("image_id")
        f = key if key.lower().endswith(".jpg") else key + ".jpg"
        items.append((os.path.join(d, f), int(r["diagnosis"])))
    print(f"{name}: {len(items)}", flush=True)
    return items


class CachedDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, y = self.items[i]
        if isinstance(img, str):  # lazy: load from disk
            img = Image.open(img).convert("RGB")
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
idrid_train, idrid_val = load_idrid("train"), load_idrid("val")
aptos = load_csv_dir(APTOS_DIR, "APTOS")
ddr = load_csv_dir(DDR_DIR, "DDR train+valid")
print(f"cached in {time.time() - t0:.0f}s", flush=True)

ft_items = idrid_train + idrid_val if FINAL else idrid_train
if FINAL:
    print("FINAL mode: fine-tuning on train+val (val scores below are NOT honest)", flush=True)
pre_items = aptos + ddr + idrid_train   # stage 1 never sees IDRiD val


def make_loader(items, batch=BATCH):
    return DataLoader(CachedDS(items, train_tf), batch_size=batch, shuffle=True,
                      num_workers=8, drop_last=True, persistent_workers=True)


val_loader = DataLoader(CachedDS(idrid_val, val_tf), batch_size=16, num_workers=2)


def class_weights(items):
    c = torch.bincount(torch.tensor([y for _, y in items]), minlength=NUM_CLASSES).float()
    w = (c.sum() / c).sqrt()
    print("class counts:", c.int().tolist(), flush=True)
    return (w / w.mean()).to(device)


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


def run_stage(tag, model, items, epochs, lr, wd, select_on_val, batch=BATCH):
    """Train `model`; returns EMA model (best-on-val if select_on_val else last)."""
    loader = make_loader(items, batch)
    cw = class_weights(items)
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader),
                                          pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    beta = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA)
    best, best_state, step = (-1.0, float("inf")), None, 0

    for ep in range(1, epochs + 1):
        t = time.time()
        model.train()
        tl, tn = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            mix = random.random() < MIXUP_P
            lam, idx = 1.0, None
            if mix:
                lam = beta.sample().item()
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            out = out.float()
            # ordinal term: expected grade from softmax should match the (mixed) true grade
            exp_grade = (F.softmax(out, 1) * GRADES).sum(1)
            if mix:
                loss = lam * ce(out, y) + (1 - lam) * ce(out, y[idx])
                tgt = lam * y.float() + (1 - lam) * y[idx].float()
            else:
                loss = ce(out, y)
                tgt = y.float()
            loss = loss + ORD_W * F.smooth_l1_loss(exp_grade, tgt)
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
        msg = (f"[{tag}] ep {ep:02d} | train loss {tl / tn:.3f} | EMA IDRiD-val loss {vl:.3f} "
               f"acc {va:.1f}% | per-class {pc} | {time.time() - t:.0f}s")
        if not select_on_val:
            best_state = ema.state_dict()
        elif va > best[0] or (va == best[0] and vl < best[1]):
            best = (va, vl)
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            msg += "  <- best"
        print(msg, flush=True)

    ema.load_state_dict(best_state)
    if select_on_val:
        print(f"[{tag}] best EMA val acc {best[0]:.2f}%", flush=True)
    del opt
    torch.cuda.empty_cache()
    return ema


def train_one(arch, seed, batch, ep1, lr1, ep2, lr2, wd):
    tag = f"{arch}_s{seed}"
    final_ckpt = os.path.join(base_dir, f"ckpt7_{tag}{'_final' if FINAL else ''}.pt")
    s1_ckpt = os.path.join(base_dir, f"ckpt7_{tag}_stage1.pt")
    random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(arch).to(device)
    if os.path.exists(final_ckpt):
        print(f"[{tag}] found {os.path.basename(final_ckpt)}, skipping", flush=True)
        model.load_state_dict(torch.load(final_ckpt, map_location=device))
        return model
    if os.path.exists(s1_ckpt):
        print(f"[{tag}] loading stage-1 weights", flush=True)
        model.load_state_dict(torch.load(s1_ckpt, map_location=device))
    else:
        model = run_stage(f"{tag} S1", model, pre_items, ep1, lr1, wd, select_on_val=False, batch=batch)
        torch.save(model.state_dict(), s1_ckpt)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    model = run_stage(f"{tag} S2", model, ft_items, ep2, lr2, wd, select_on_val=not FINAL, batch=batch)
    torch.save(model.state_dict(), final_ckpt)
    return model


# ---------------- run ----------------
for cfg in BACKBONES:
    net = train_one(*cfg).eval()
    tta = TTAEnsemble([net]).to(device).eval()
    va, _, pc = evaluate(tta, val_loader, is_logprob=True)
    tag = f"{cfg[0]}_s{cfg[1]}"
    print(f"[{tag}] with TTA: val acc {va:.2f}% per-class {pc}", flush=True)
    exp = TTAEnsemble([copy.deepcopy(net).cpu()]).eval()
    for p in exp.parameters():
        p.requires_grad_(False)
    out = os.path.join(base_dir, f"idrid_v7_{tag}{'_final' if FINAL else ''}.pth")
    torch.jit.script(exp).save(out)
    print(f"[{tag}] exported {os.path.basename(out)}", flush=True)
    del net, tta, exp
    torch.cuda.empty_cache()
print("Done.", flush=True)
