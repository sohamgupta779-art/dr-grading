"""Resize APTOS 2019 train images to 512x512 JPEGs (same squash-resize as evaluate.py).
Expects:  ~/aptos/train.csv  and  ~/aptos/train_images/*.png
Writes:   ~/aptos512/<id_code>.jpg  and  ~/aptos512/labels.csv
Run: .venv/bin/python prep_aptos.py
"""
import csv
import os
from multiprocessing import Pool

from PIL import Image

SRC = os.path.expanduser("~/aptos")
DST = os.path.expanduser("~/aptos512")
SIZE = 512
os.makedirs(DST, exist_ok=True)


def work(row):
    out = os.path.join(DST, row["id_code"] + ".jpg")
    if not os.path.exists(out):
        img = Image.open(os.path.join(SRC, "train_images", row["id_code"] + ".png")).convert("RGB")
        img.resize((SIZE, SIZE), Image.BILINEAR).save(out, quality=95)
    return row["id_code"], row["diagnosis"]


if __name__ == "__main__":
    rows = list(csv.DictReader(open(os.path.join(SRC, "train.csv"))))
    with Pool(8) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(work, rows, chunksize=16)):
            res.append(r)
            if i % 500 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    with open(os.path.join(DST, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id_code", "diagnosis"])
        w.writerows(res)
    print("done:", len(res), "images ->", DST)
