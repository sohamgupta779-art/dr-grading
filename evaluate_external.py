"""Test an exported idrid_model.pth on an external labelled DR dataset (e.g. Messidor-2).

    .venv/bin/python test_external.py MODEL.pth LABELS.csv IMAGE_DIR

LABELS.csv: any CSV with an image-name column and a 0-4 grade column. Recognised names:
  image: image_id, image, id_code, filename      grade: adjudicated_dr_grade, diagnosis, level, grade
If an 'adjudicated_gradable' column exists, ungradable images are skipped.
Images are found by name in IMAGE_DIR (any sub-folder), with or without extension.
Prints accuracy, per-class accuracy, quadratic kappa and the confusion matrix.
"""
import csv
import os
import sys

import torch
from PIL import Image
from torchvision import transforms

model_path, csv_path, img_dir = sys.argv[1], sys.argv[2], sys.argv[3]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tf = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

# index every image file by name (with and without extension, lower-case)
files = {}
for root, _, fs in os.walk(img_dir):
    for f in fs:
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            p = os.path.join(root, f)
            files[f.lower()] = p
            files[os.path.splitext(f)[0].lower()] = p

rows = list(csv.DictReader(open(csv_path)))
cols = {c.lower(): c for c in rows[0].keys()}
img_col = next(cols[c] for c in ("image_id", "image", "id_code", "filename") if c in cols)
grade_col = next(cols[c] for c in ("adjudicated_dr_grade", "diagnosis", "level", "grade") if c in cols)
grad_col = cols.get("adjudicated_gradable")

items, missing, skipped = [], 0, 0
for r in rows:
    if grad_col and str(r[grad_col]).strip() not in ("1", "1.0", "True", "true"):
        skipped += 1
        continue
    g = str(r[grade_col]).strip()
    if g == "" or g.lower() == "nan":
        skipped += 1
        continue
    name = str(r[img_col]).strip().lower()
    p = files.get(name) or files.get(os.path.splitext(name)[0])
    if p is None:
        missing += 1
        continue
    items.append((p, int(float(g))))
print(f"images: {len(items)}  (skipped ungradable/unlabelled: {skipped}, not found: {missing})", flush=True)
if not items:
    sys.exit("No images matched - check IMAGE_DIR and the CSV image column.")

model = torch.jit.load(model_path, map_location=device).eval()
conf = torch.zeros(5, 5, dtype=torch.long)
with torch.no_grad():
    for i in range(0, len(items), 16):
        batch = items[i:i + 16]
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in batch]).to(device)
        pred = model(x).argmax(1).cpu()
        for (_, y), yp in zip(batch, pred.tolist()):
            conf[y, yp] += 1
        if (i // 16) % 20 == 0:
            print(f"  {i + len(batch)}/{len(items)}", flush=True)

n = conf.sum().item()
acc = 100 * conf.diag().sum().item() / n
per = [round(100 * conf[c, c].item() / max(1, conf[c].sum().item())) for c in range(5)]
# quadratic weighted kappa
W = torch.tensor([[(i - j) ** 2 / 16 for j in range(5)] for i in range(5)])
O = conf.float() / n
E = torch.outer(conf.sum(1).float(), conf.sum(0).float()) / n ** 2
kappa = 1 - (W * O).sum().item() / (W * E).sum().item()

print(f"\nAccuracy: {acc:.2f}%   Quadratic kappa: {kappa:.3f}")
print("Per-class accuracy [No DR, Mild, Moderate, Severe, Proliferative]:", per)
print("Confusion matrix (rows = true grade, cols = predicted):")
for c in range(5):
    print("  ", conf[c].tolist())
