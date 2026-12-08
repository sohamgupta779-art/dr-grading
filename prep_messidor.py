"""Convert the Hugging Face copy of Messidor-2 (sngsfydy/Messidor2) into
~/messidor2/images/*.png + ~/messidor2/labels.csv for test_external.py.

    .venv/bin/pip install datasets
    .venv/bin/python prep_messidor.py
"""
import csv
import os

from datasets import load_dataset

out = os.path.expanduser("~/messidor2")
img_dir = os.path.join(out, "images")
os.makedirs(img_dir, exist_ok=True)

ds = load_dataset("sngsfydy/Messidor2", split="train")
print(ds, flush=True)
counts = [0] * 5
with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "diagnosis"])
    for i, ex in enumerate(ds):
        name = f"m2_{i:04d}.png"
        path = os.path.join(img_dir, name)
        if not os.path.exists(path):
            ex["image"].convert("RGB").save(path)
        y = int(ex["label"])
        counts[y] += 1
        w.writerow([name, y])
        if i % 200 == 0:
            print(f"{i}/{len(ds)}", flush=True)
print("done:", sum(counts), "images; grade counts [0..4]:", counts)
