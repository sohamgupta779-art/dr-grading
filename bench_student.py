"""Compress + benchmark the distilled student (CPU only, no GPU needed).

  1. Export the KD student to ONNX (fp32) and quantize it to int8 (static, 100 IDRiD-train
     images for calibration).
  2. Accuracy on IDRiD val (84) and Messidor-2 (external), each with and without 4-flip TTA.
  3. CPU speed (batch 1, 4 threads) and file size: teacher vs student vs int8 student.

  .venv/bin/python bench_student.py
Writes student_kd.onnx, student_kd_int8.onnx, results/compress_summary.json
"""
import csv
import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image
from torch import nn
from torchvision import models

DATA_DIR = "/mnt/groups/aid002-a3463-7ef7d056/competition_2026"
MESS = os.path.expanduser("~/messidor2")
STUDENT = os.environ.get("STUDENT", "mobilenet_v3_large")
THREADS = 4
base = os.path.dirname(os.path.abspath(__file__))
classmap = json.load(open(os.path.join(base, "class_to_idx.txt")))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
torch.set_num_threads(THREADS)


def prep(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((512, 512), Image.BILINEAR), np.float32) / 255
    return ((a.transpose(2, 0, 1) - MEAN) / STD)[None].astype(np.float32)


def idrid(split):
    return [(os.path.join(DATA_DIR, split, c, f), i) for c, i in classmap.items()
            for f in sorted(os.listdir(os.path.join(DATA_DIR, split, c)))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))]


val = idrid("val")
mess = [(os.path.join(MESS, "images", r["image_id"]), int(r["diagnosis"]))
        for r in csv.DictReader(open(os.path.join(MESS, "labels.csv")))]
print(f"IDRiD val {len(val)} | Messidor-2 {len(mess)}", flush=True)

# ---------------- 1. ONNX export + int8 ----------------
m = getattr(models, STUDENT)(weights=None)
m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 5)
m.load_state_dict(torch.load(os.path.join(base, f"ckpt_student_{STUDENT}_kd.pt"), map_location="cpu"))
m.eval()
fp32 = os.path.join(base, "student_kd.onnx")
int8 = os.path.join(base, "student_kd_int8.onnx")
kw = dict(input_names=["image"], output_names=["logits"], opset_version=17,
          dynamic_axes={"image": {0: "b"}, "logits": {0: "b"}})
try:
    torch.onnx.export(m, torch.randn(1, 3, 512, 512), fp32, dynamo=False, **kw)
except TypeError:
    torch.onnx.export(m, torch.randn(1, 3, 512, 512), fp32, **kw)


class Calib(CalibrationDataReader):
    def __init__(self, paths):
        self.it = iter([{"image": prep(p)} for p in paths])

    def get_next(self):
        return next(self.it, None)


train = idrid("train")
calib = [p for p, _ in np.random.default_rng(0).permutation(np.array(train, dtype=object))[:100]]
quantize_static(fp32, int8, Calib(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
print("exported fp32 + int8 ONNX", flush=True)

so = ort.SessionOptions()
so.intra_op_num_threads = THREADS
S = {"fp32": ort.InferenceSession(fp32, so, providers=["CPUExecutionProvider"]),
     "int8": ort.InferenceSession(int8, so, providers=["CPUExecutionProvider"])}


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def predict(sess, x, tta):
    views = [x, x[..., ::-1], x[..., ::-1, :], x[..., ::-1, ::-1]] if tta else [x]
    return np.mean([softmax(sess.run(None, {"image": np.ascontiguousarray(v)})[0]) for v in views], 0)


def kappa(y, p, k=5):
    O = np.zeros((k, k))
    for a, b in zip(y, p):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


# ---------------- 2. accuracy ----------------
res = {"accuracy": {}}
for dname, items in (("idrid_val", val), ("messidor2", mess)):
    Y = np.array([y for _, y in items])
    preds = {k: [] for k in ("fp32", "fp32_tta", "int8", "int8_tta")}
    t0 = time.time()
    for i, (p, _) in enumerate(items):
        x = prep(p)
        for q in ("fp32", "int8"):
            pr = predict(S[q], x, tta=True)                 # TTA probs
            preds[q + "_tta"].append(pr.argmax())
            preds[q].append(predict(S[q], x, tta=False).argmax())
        if i % 300 == 0:
            print(f"  {dname} {i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    res["accuracy"][dname] = {k: {"acc": round(float((np.array(v) == Y).mean()) * 100, 2),
                                  "kappa": round(float(kappa(Y, np.array(v))), 3)} for k, v in preds.items()}
    print(dname, json.dumps(res["accuracy"][dname]), flush=True)

# ---------------- 3. CPU speed + size (batch 1) ----------------
x = prep(val[0][0])


def bench(fn, n):
    for _ in range(2):
        fn()
    t = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t) / n * 1000


xt = torch.from_numpy(x)
teacher = torch.jit.load(os.path.join(base, "idrid_v6v7_ens.pth"), map_location="cpu").eval()
student_ts = torch.jit.load(os.path.join(base, f"idrid_student_{STUDENT}_kd.pth"), map_location="cpu").eval()
with torch.no_grad():
    speed = {
        "teacher_ensemble_tta (2 nets x 4 flips)": bench(lambda: teacher(xt), 5),
        "student_torchscript_tta (4 flips)": bench(lambda: student_ts(xt), 15),
        "student_onnx_fp32 (1 pass)": bench(lambda: S["fp32"].run(None, {"image": x}), 30),
        "student_onnx_int8 (1 pass)": bench(lambda: S["int8"].run(None, {"image": x}), 30),
    }
size = {"teacher_ensemble": "idrid_v6v7_ens.pth", "student_torchscript": f"idrid_student_{STUDENT}_kd.pth",
        "student_onnx_fp32": "student_kd.onnx", "student_onnx_int8": "student_kd_int8.onnx"}
res["cpu_ms_per_image"] = {k: round(v, 1) for k, v in speed.items()}
res["size_MB"] = {k: round(os.path.getsize(os.path.join(base, f)) / 1e6, 1) for k, f in size.items()}
res["threads"] = THREADS
json.dump(res, open(os.path.join(base, "results", "compress_summary.json"), "w"), indent=2)
print(json.dumps({"cpu_ms_per_image": res["cpu_ms_per_image"], "size_MB": res["size_MB"]}, indent=2))
print("Done.", flush=True)
