"""IDRiD v5: fine-tune RETFound (ViT-Large pre-trained on 1.6M retinal images).

Exported model takes the competition input (512x512, ImageNet norm) and resizes to 224
internally, so evaluate.py needs no edits. Built-in 4-flip TTA.

Setup (once):
    .venv/bin/pip install timm huggingface_hub
    # request access on https://huggingface.co/YukunZhou/RETFound_mae_natureCFP, then:
    .venv/bin/huggingface-cli login            # paste your HF token
    .venv/bin/huggingface-cli download YukunZhou/RETFound_mae_natureCFP --local-dir ~/retfound
Run:
    nohup .venv/bin/python train_v5_retfound.py > v5.log 2>&1 &
    FINAL=1 nohup .venv/bin/python train_v5_retfound.py > v5_final.log 2>&1 &   # train+val
"""
import copy
import glob
import json
import os
import random
import time
from typing import List

import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ---------------- config ----------------
DATA_DIR = "/mnt/groups/aid002-a3463-7ef7d056/competition_2026"
RETFOUND_DIR = os.path.expanduser(os.environ.get("RETFOUND_DIR", "~/retfound"))
IMG_SIZE = 512          # competition input size
VIT_SIZE = 224          # RETFound native size
FINAL = os.environ.get("FINAL", "0") == "1"
EPOCHS = 50
BATCH = 8
BLR = 5e-3              # RETFound defaults: lr = blr * batch / 256, layer decay 0.65
LAYER_DECAY = 0.65
WD = 0.05
DROP_PATH = 0.2
EMA_DECAY = 0.998
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
amp_dtype = torch.bfloat16  # A30 supports bf16
base_dir = os.path.dirname(os.path.abspath(__file__))
classmap = json.load(open(os.path.join(base_dir, "class_to_idx.txt")))
NUM_CLASSES = len(classmap)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
print(f"device={device}  FINAL={FINAL}", flush=True)


# ---------------- data ----------------
def load_split(split):
    items = []
    for cls, idx in classmap.items():
        d = os.path.join(DATA_DIR, split, cls)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                img = Image.open(os.path.join(d, f)).convert("RGB")
                items.append((img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), idx))
    print(f"{split}: {len(items)}", flush=True)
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
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
val_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

train_items, val_items = load_split("train"), load_split("val")
if FINAL:
    train_items = train_items + val_items
    print("FINAL mode: training on train+val (val scores below are NOT honest)", flush=True)
train_loader = DataLoader(CachedDS(train_items, train_tf), batch_size=BATCH, shuffle=True,
                          num_workers=6, drop_last=True, persistent_workers=True)
val_loader = DataLoader(CachedDS(val_items, val_tf), batch_size=16, num_workers=2)
counts = torch.bincount(torch.tensor([y for _, y in train_items]), minlength=NUM_CLASSES).float()
class_w = (counts.sum() / counts).sqrt()
class_w = (class_w / class_w.mean()).to(device)
print("class counts:", counts.int().tolist(), flush=True)


# ---------------- model ----------------
class Resized(nn.Module):
    """Competition input (B,3,512,512) -> 224 -> ViT."""

    def __init__(self, vit: nn.Module, size: int):
        super().__init__()
        self.vit = vit
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=[self.size, self.size], mode="bilinear", align_corners=False)
        return self.vit(x)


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


def build_retfound():
    vit = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=NUM_CLASSES,
                            global_pool="avg", drop_path_rate=DROP_PATH)
    files = sorted(glob.glob(os.path.join(RETFOUND_DIR, "**", "*.pth"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No RETFound .pth found in {RETFOUND_DIR}")
    ckpt = torch.load(files[0], map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items()
          if not k.startswith(("decoder", "mask_token", "head.")) and k not in ("norm.weight", "norm.bias")}
    msg = vit.load_state_dict(sd, strict=False)
    print(f"loaded {os.path.basename(files[0])}; missing: {msg.missing_keys}", flush=True)
    vit.set_grad_checkpointing(True)
    nn.init.trunc_normal_(vit.head.weight, std=2e-5)
    nn.init.zeros_(vit.head.bias)
    return Resized(vit, VIT_SIZE)


def param_groups(model, lr):
    """Layer-wise lr decay (RETFound/MAE recipe)."""
    n_layers = len(model.vit.blocks) + 1
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = name.replace("vit.", "", 1)
        if n.startswith(("cls_token", "pos_embed", "patch_embed")):
            lid = 0
        elif n.startswith("blocks."):
            lid = int(n.split(".")[1]) + 1
        else:
            lid = n_layers
        no_wd = p.ndim == 1 or n in ("cls_token", "pos_embed")
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr * LAYER_DECAY ** (n_layers - lid),
                           "weight_decay": 0.0 if no_wd else WD}
        groups[key]["params"].append(p)
    for g in groups.values():
        g["initial_lr"] = g["lr"]
    return list(groups.values())


@torch.no_grad()
def evaluate(model, loader, is_logprob=False):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    hit, n = torch.zeros(NUM_CLASSES), torch.zeros(NUM_CLASSES)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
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
    return 100 * correct / total, loss_sum / total, (100 * hit / n.clamp(min=1)).round().int().tolist()


def ema_update(ema, model, decay):
    with torch.no_grad():
        for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(decay).add_(m.detach(), alpha=1 - decay)
            else:
                e.copy_(m)


# ---------------- train ----------------
model = build_retfound().to(device)
lr = BLR * BATCH / 256
opt = optim.AdamW(param_groups(model, lr), betas=(0.9, 0.999))
total_steps = EPOCHS * len(train_loader)
warm = 5 * len(train_loader)


def lr_factor(step):
    if step < warm:
        return step / warm
    return 0.5 * (1 + torch.cos(torch.tensor((step - warm) / (total_steps - warm) * 3.14159265)).item())


sched = optim.lr_scheduler.LambdaLR(opt, lr_factor)
crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.1)
ema = copy.deepcopy(model).eval()
for p in ema.parameters():
    p.requires_grad_(False)

best, best_state, step = (-1.0, float("inf")), None, 0
for ep in range(1, EPOCHS + 1):
    t = time.time()
    model.train()
    tl, tn = 0.0, 0
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = crit(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        ema_update(ema, model, min(EMA_DECAY, (1 + step) / (10 + step)))
        tl += loss.item() * y.size(0)
        tn += y.size(0)
    va, vl, pc = evaluate(ema, val_loader)
    msg = (f"ep {ep:02d} | train loss {tl / tn:.3f} | EMA val loss {vl:.3f} acc {va:.1f}% "
           f"| per-class {pc} | {time.time() - t:.0f}s")
    if FINAL:
        best_state = ema.state_dict()
    elif va > best[0] or (va == best[0] and vl < best[1]):
        best = (va, vl)
        best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        msg += "  <- best"
    print(msg, flush=True)

ema.load_state_dict(best_state)
torch.save(ema.state_dict(), os.path.join(base_dir, f"ckpt5_retfound{'_final' if FINAL else ''}.pt"))
final = TTA(ema).to(device).eval()
va, vl, pc = evaluate(final, val_loader, is_logprob=True)
print(f"=== RETFound + TTA: val acc {va:.2f}%  loss {vl:.3f}  per-class {pc} ===", flush=True)

# ---------------- export ----------------
class HalfWrap(nn.Module):
    """fp16 weights -> ~600 MB file instead of ~1.2 GB (use if upload size is limited)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.to(torch.float16)).float()


final = final.to("cpu").eval()
if os.environ.get("HALF", "0") == "1":
    final = HalfWrap(final.half()).eval()
    print("exporting in fp16", flush=True)
for p in final.parameters():
    p.requires_grad_(False)
out_path = os.path.join(base_dir, "idrid_model.pth")
try:
    scripted = torch.jit.script(final)
except Exception as e:
    print("script failed, using trace:", e, flush=True)
    scripted = torch.jit.trace(final, torch.randn(1, 3, IMG_SIZE, IMG_SIZE))
scripted.save(out_path)
with torch.no_grad():
    print("reload check:", tuple(torch.jit.load(out_path)(torch.randn(1, 3, IMG_SIZE, IMG_SIZE)).shape))
print(f"file size: {os.path.getsize(out_path) / 1e6:.0f} MB", flush=True)
print(f"Saved {out_path}", flush=True)
