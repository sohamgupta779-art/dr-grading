"""Resize DDR grading train+valid images to 512x512 JPEGs (same resize as evaluate.py).
Expects:  ~/ddr/DR_grading/{train,valid}.txt  and  ~/ddr/DR_grading/{train,valid}/*.jpg
Writes:   ~/ddr512/<split>_<name>.jpg  and  ~/ddr512/labels.csv  (grade 5 = ungradable is skipped)
Run: .venv/bin/python prep_ddr.py
"""
import csv
import os
from multiprocessing import Pool

from PIL import Image

SRC = os.path.expanduser("~/ddr/DR_grading")
DST = os.path.expanduser("~/ddr512")
SIZE = 512
os.makedirs(DST, exist_ok=True)


def work(job):
    split, name, label = job
    out_name = f"{split}_{os.path.splitext(name)[0]}.jpg"
    out = os.path.join(DST, out_name)
    if not os.path.exists(out):
        img = Image.open(os.path.join(SRC, split, name)).convert("RGB")
        img.resize((SIZE, SIZE), Image.BILINEAR).save(out, quality=95)
    return out_name, label


if __name__ == "__main__":
    jobs, skipped = [], 0
    for split in ("train", "valid"):
        for line in open(os.path.join(SRC, f"{split}.txt")):
            parts = line.split()
            if len(parts) != 2:
                continue
            name, label = parts[0], int(parts[1])
            if label > 4:
                skipped += 1
                continue
            jobs.append((split, name, label))
    print(f"{len(jobs)} gradable images ({skipped} ungradable skipped)", flush=True)
    res = []
    with Pool(8) as p:
        for i, r in enumerate(p.imap_unordered(work, jobs, chunksize=16)):
            res.append(r)
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    with open(os.path.join(DST, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "diagnosis"])
        w.writerows(res)
    counts = [sum(1 for _, y in res if y == k) for k in range(5)]
    print("done:", len(res), "images; grade counts [0..4]:", counts)
