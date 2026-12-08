"""Build one TorchScript ensemble (with 4-flip TTA) from saved checkpoints.

    .venv/bin/python combine_ckpts.py OUT.pth arch:ckpt.pt [arch:ckpt.pt ...]
e.g.
    .venv/bin/python combine_ckpts.py idrid_v6v7_ens.pth \
        efficientnet_v2_s:ckpt6_efficientnet_v2_s_s2.pt efficientnet_v2_s:ckpt7_efficientnet_v2_s_s2.pt
"""
import os
import sys
from typing import List

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


def build(arch):
    m = getattr(models, arch)(weights=None)
    if arch.startswith("efficientnet"):
        m.classifier[0] = nn.Dropout(0.4)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 5)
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


out, specs = sys.argv[1], sys.argv[2:]
nets = []
for spec in specs:
    arch, ck = spec.split(":", 1)
    m = build(arch)
    m.load_state_dict(torch.load(ck, map_location="cpu"))
    nets.append(m.eval())
    print("loaded", arch, ck, flush=True)
ens = TTAEnsemble(nets).eval()
for p in ens.parameters():
    p.requires_grad_(False)
torch.jit.script(ens).save(out)
with torch.no_grad():
    print("reload check:", tuple(torch.jit.load(out)(torch.randn(1, 3, 256, 256)).shape))
print(f"saved {out} ({os.path.getsize(out) / 1e6:.0f} MB)")
