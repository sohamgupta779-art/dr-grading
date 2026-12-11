"""Knowledge distillation: a small, fast student learns from the v6+v7 ensemble (teacher).

Teacher : idrid_v6v7_ens.pth  (2x EfficientNetV2-S + 4-flip TTA, ~163 MB)
Student : MobileNetV3-Large (ImageNet), ~4.2 M params  (STUDENT=efficientnet_b0 to change)

Two students are trained with the SAME recipe, so the effect of distillation is measured fairly:
  kd   : 0.7 x KD loss (teacher soft labels, T=2) + 0.3 x hard-label loss
  nokd : hard-label loss only (the v6 recipe)
Stage 1: APTOS + DDR train/valid + IDRiD train   ->   Stage 2: IDRiD train (best epoch on val)
IDRiD val is never used for training (same protocol as the teacher).

Run (about 1-1.5 h on the A30):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup .venv/bin/python distill.py > distill.log 2>&1 &
Outputs: teacher_probs.pt (cache), ckpt_student_<arch>_<kd|nokd>.pt,
         idrid_student_<arch>_<kd|nokd>.pth (TorchScript with TTA; works with evaluate.py)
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
TEACHER = os.environ.get("TEACHER", "idrid_v6v7_ens.pth")
STUDENT = os.environ.get("STUDENT", "mobilenet_v3_large")
RUNS = [("kd", 0.7), ("nokd", 0.0)]          # (tag, weight of the distillation loss)
KD_T = 2.0                                   # softening temperature
EP1, LR1, EP2, LR2, WD = 12, 1e-3, 20, 3e-4, 1e-4
BATCH, MIXUP_P, MIXUP_ALPHA, ORD_W, EMA_DECAY = 32, 0.4, 0.4, 0.5, 0.998
IMG_SIZE, SEED = 512, 7

random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
base_dir = os.path.dirname(os.path.abspath(__file__))
classmap = json.load(open(os.path.join(base_dir, "class_to_idx.txt")))
NC = len(classmap)
GRADES = torch.arange(NC, dtype=torch.float32, device=device)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
print(f"device={device} student={STUDENT} teacher={TEACHER}", flush=True)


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
    items = []
    for r in csv.DictReader(open(os.path.join(d, "labels.csv"))):
        key = r.get("id_code") or r.get("image_id")
        f = key if key.lower().endswith(".jpg") else key + ".jpg"
        items.append((os.path.join(d, f), int(r["diagnosis"])))
    print(f"{name}: {len(items)}", flush=True)
    return items


class DS(Dataset):
    """Returns (image, hard label, teacher probs)."""

    def __init__(self, items, tf, teach=None):
        self.items, self.tf = items, tf
        self.teach = teach if teach is not None else torch.zeros(len(items), NC)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, y = self.items[i]
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        return self.tf(img), y, self.teach[i]


train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.9, 1.15)),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.08)),
])
val_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

idrid_train, idrid_val = load_idrid("train"), load_idrid("val")
pre_items = load_csv_dir(APTOS_DIR, "APTOS") + load_csv_dir(DDR_DIR, "DDR train+valid") + idrid_train
val_loader = DataLoader(DS(idrid_val, val_tf), batch_size=32, num_workers=2)


# ---------------- 1. teacher soft labels (computed once, cached) ----------------
cache = os.path.join(base_dir, "teacher_probs.pt")
if os.path.exists(cache):
    T_PRE = torch.load(cache)["pre"]
    print(f"loaded teacher cache {T_PRE.shape}", flush=True)
else:
    teacher = torch.jit.load(os.path.join(base_dir, TEACHER), map_location=device).eval()
    out, t0 = [], time.time()
    loader = DataLoader(DS(pre_items, val_tf), batch_size=16, num_workers=8)
    with torch.no_grad():
        for i, (x, _, _) in enumerate(loader):
            out.append(teacher(x.to(device)).float().exp().cpu())   # teacher returns log-probs
            if i % 100 == 0:
                print(f"  teacher {i * 16}/{len(pre_items)}  {time.time() - t0:.0f}s", flush=True)
    T_PRE = torch.cat(out)
    T_PRE = T_PRE / T_PRE.sum(1, keepdim=True)
    torch.save({"pre": T_PRE, "n": len(pre_items)}, cache)
    acc = (T_PRE.argmax(1) == torch.tensor([y for _, y in pre_items])).float().mean() * 100
    print(f"teacher probs cached ({time.time() - t0:.0f}s); teacher train-set acc {acc:.1f}%", flush=True)
    del teacher; torch.cuda.empty_cache()
assert len(T_PRE) == len(pre_items), "teacher cache does not match the data - delete teacher_probs.pt"
T_IDRID = T_PRE[-len(idrid_train):]          # idrid_train is the last part of pre_items


# ---------------- model / helpers ----------------
def build_student():
    m = getattr(models, STUDENT)(weights="DEFAULT")
    if STUDENT.startswith("mobilenet"):
        m.classifier[2] = nn.Dropout(0.3)
    else:
        m.classifier[0] = nn.Dropout(0.3)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NC)
    return m


class TTA(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
        probs: List[torch.Tensor] = []
        for v in views:
            probs.append(F.softmax(self.net(v), dim=1))
        return torch.log(torch.stack(probs, 0).mean(0) + 1e-8)


@torch.no_grad()
def evaluate(model, logprob=False):
    model.eval()
    hit, n, loss = torch.zeros(NC), torch.zeros(NC), 0.0
    for x, y, _ in val_loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            o = model(x).float()
        loss += (F.nll_loss(o, y, reduction="sum") if logprob else F.cross_entropy(o, y, reduction="sum")).item()
        p = o.argmax(1)
        for c in range(NC):
            m = y == c
            hit[c] += (p[m] == c).sum().item(); n[c] += m.sum().item()
    return (100 * hit.sum() / n.sum()).item(), loss / n.sum().item(), (100 * hit / n.clamp(min=1)).round().int().tolist()


def ema_update(ema, model, d):
    with torch.no_grad():
        for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
            e.mul_(d).add_(m.detach(), alpha=1 - d) if e.dtype.is_floating_point else e.copy_(m)


def run_stage(tag, model, items, teach, epochs, lr, kd_w, select_on_val):
    loader = DataLoader(DS(items, train_tf, teach), batch_size=BATCH, shuffle=True, num_workers=8,
                        drop_last=True, persistent_workers=True)
    c = torch.bincount(torch.tensor([y for _, y in items]), minlength=NC).float()
    w = (c.sum() / c).sqrt()
    ce = nn.CrossEntropyLoss(weight=(w / w.mean()).to(device), label_smoothing=0.1)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    beta = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA)
    best, best_state, step = (-1.0, 9e9), None, 0
    for ep in range(1, epochs + 1):
        t, tl, tn = time.time(), 0.0, 0
        model.train()
        for x, y, tp in loader:
            x, y, tp = x.to(device, non_blocking=True), y.to(device, non_blocking=True), tp.to(device)
            lam, idx = 1.0, None
            if random.random() < MIXUP_P:
                lam = beta.sample().item()
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            out = out.float()
            if idx is None:
                hard, tgt, tmix = ce(out, y), y.float(), tp
            else:
                hard = lam * ce(out, y) + (1 - lam) * ce(out, y[idx])
                tgt = lam * y.float() + (1 - lam) * y[idx].float()
                tmix = lam * tp + (1 - lam) * tp[idx]
            loss = hard + ORD_W * F.smooth_l1_loss((F.softmax(out, 1) * GRADES).sum(1), tgt)
            if kd_w > 0:
                soft_t = tmix.clamp_min(1e-8) ** (1 / KD_T)
                soft_t = soft_t / soft_t.sum(1, keepdim=True)
                kd = F.kl_div(F.log_softmax(out / KD_T, 1), soft_t, reduction="batchmean") * KD_T ** 2
                loss = kd_w * kd + (1 - kd_w) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            ema_update(ema, model, min(EMA_DECAY, (1 + step) / (10 + step)))
            tl += loss.item() * y.size(0); tn += y.size(0)
        va, vl, pc = evaluate(ema)
        msg = f"[{tag}] ep {ep:02d} | loss {tl / tn:.3f} | val loss {vl:.3f} acc {va:.1f}% | {pc} | {time.time() - t:.0f}s"
        if not select_on_val:
            best_state = ema.state_dict()
        elif va > best[0] or (va == best[0] and vl < best[1]):
            best, msg = (va, vl), msg + "  <- best"
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        print(msg, flush=True)
    ema.load_state_dict(best_state)
    del opt; torch.cuda.empty_cache()
    return ema


# ---------------- 2. train students ----------------
summary = {}
for tag, kd_w in RUNS:
    name = f"{STUDENT}_{tag}"
    ck = os.path.join(base_dir, f"ckpt_student_{name}.pt")
    random.seed(SEED); torch.manual_seed(SEED)
    net = build_student().to(device)
    if os.path.exists(ck):
        print(f"[{name}] found checkpoint, skipping training", flush=True)
        net.load_state_dict(torch.load(ck, map_location=device))
    else:
        t0 = time.time()
        net = run_stage(f"{name} S1", net, pre_items, T_PRE, EP1, LR1, kd_w, select_on_val=False)
        for p in net.parameters():
            p.requires_grad_(True)
        net = run_stage(f"{name} S2", net, idrid_train, T_IDRID, EP2, LR2, kd_w, select_on_val=True)
        torch.save(net.state_dict(), ck)
        print(f"[{name}] trained in {(time.time() - t0) / 60:.0f} min", flush=True)
    net.eval()
    a1, _, pc1 = evaluate(net)
    a4, _, pc4 = evaluate(TTA(net).to(device), logprob=True)
    params = sum(p.numel() for p in net.parameters()) / 1e6
    exp = TTA(copy.deepcopy(net).cpu()).eval()
    for p in exp.parameters():
        p.requires_grad_(False)
    out = os.path.join(base_dir, f"idrid_student_{name}.pth")
    torch.jit.script(exp).save(out)
    mb = os.path.getsize(out) / 1e6
    summary[name] = {"params_M": round(params, 2), "file_MB": round(mb, 1),
                     "val_acc_no_tta": round(a1, 2), "val_acc_tta": round(a4, 2), "per_class_tta": pc4}
    print(f"[{name}] {params:.2f} M params, {mb:.0f} MB | IDRiD val {a1:.2f}% (no TTA), {a4:.2f}% (TTA) {pc4}", flush=True)
    del net, exp; torch.cuda.empty_cache()

json.dump(summary, open(os.path.join(base_dir, "results", "distill_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
print("Done.", flush=True)
