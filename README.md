**[▶ Try the live demo](https://huggingface.co/spaces/soh7/dr-grading-demo)**: runs in your browser, no install needed.
# Diabetic Retinopathy Grading from Fundus Photographs

Five-grade diabetic retinopathy (DR) classification with EfficientNetV2-S, external-data pretraining, an ordinal-aware loss and test-time augmentation, **validated on three datasets from three countries**, evaluated with **clinical screening metrics**, and with Grad-CAM **measured against expert lesion masks**.

Built from the IDRiD 2026 course competition (Deep Learning Architecture, Chang Gung University) and extended into a portfolio project.

<p align="center"><img src="results/gradcam_grid.png" width="95%" alt="Grad-CAM heatmaps on IDRiD validation images"></p>

---

## Highlights

| | |
|---|---|
| **IDRiD validation** | **83.3%** accuracy (single model) vs **54.8%** baseline |
| **IDRiD hidden test** (competition) | **75.7%** accuracy (ensemble retrained on train + val) |
| **Messidor-2** (France, unseen) | **73.3%** accuracy, quadratic κ **0.76** |
| **DDR test** (China) | **81.4%** accuracy, quadratic κ **0.83** |
| **Referable DR** (grade ≥ 2) | AUC **0.99 / 0.95 / 0.96** (IDRiD / Messidor-2 / DDR) |
| **Explainability** | Grad-CAM peak lands on an expert-marked lesion in **67%** of images vs **24%** by chance (2.9× lift) |
| **Calibration** | Confidence matches accuracy on unseen hospitals: ECE **5.1%** (Messidor-2), **4.7%** (DDR) |
| **Small, fast model** | Distilled 17 MB MobileNetV3: **18 ms** per image on CPU (**56× faster**, **10× smaller**), 79.8% on IDRiD |

---

## The task

Diabetic retinopathy is a leading cause of preventable blindness. Graders classify a retinal photo on the international 0–4 scale:

| Grade | Name | What is visible |
|---|---|---|
| 0 | No DR | No lesions |
| 1 | Mild | Microaneurysms only |
| 2 | Moderate | More than microaneurysms, less than severe |
| 3 | Severe | Many haemorrhages in all four quadrants |
| 4 | Proliferative | New abnormal blood vessels (neovascularisation) |

IDRiD offers only **329 training images**, and Mild has just **16** of them, so the problem is small-data and heavily imbalanced.

---

## Method

```
IDRiD + APTOS (+ DDR) ──► Stage 1: pretrain ──► Stage 2: fine-tune on IDRiD ──► 4-flip TTA ──► TorchScript
      512 × 512             8–15 epochs              20 epochs, lower LR             averaged softmax     one file
```

- **Backbone:** EfficientNetV2-S (ImageNet weights), new head: Dropout 0.4 → Linear(1280, 5)
- **External data:** APTOS 2019 (3,662 images, India); DDR train + valid (8,763 images, China) for v7
- **Loss:** class-weighted, label-smoothed cross-entropy **+ 0.5 × ordinal SmoothL1** between the expected grade Σ k·pₖ and the true grade, so near misses cost less than far ones
- **Regularisation:** flips, 180° rotation, scale/shift, colour jitter, random erasing, mixup (p = 0.4), EMA weights (0.998)
- **Optimisation:** AdamW, one-cycle LR, batch 8, mixed precision, one NVIDIA A30
- **Inference:** test-time augmentation over 4 flips, built into the exported TorchScript model

---

## Results

### Experiment history (IDRiD validation, 84 images)

| Version | Change | Val. acc. | Decision |
|---|---|---|---|
| Baseline | Provided 3-layer CNN | 54.8% | Reference |
| v2 | Pretrained EfficientNet-B2, class weights | 73.8% | Overfit (98% train) |
| v3 | 3-model ensemble, EMA, mixup, TTA | 75.0% | Small gain |
| v4 | APTOS pretraining + ordinal loss | 76.2% | Recipe kept |
| v5 | RETFound ViT-L at 224 px | 60.7% | Lesions lost at low resolution |
| **v6** | Longer pretraining, EfficientNetV2-S | **83.3%** | Competition model |
| v7 | + DDR data in pretraining | 81.0% | Better cross-hospital |

### Generalisation across hospitals

| Model | IDRiD val (India) | Messidor-2 (France) | DDR test (China) |
|---|---|---|---|
| v6 (APTOS pretraining) | **83.3%** | 72.7% · κ **0.769** | 67.4% · κ 0.639 |
| v7 (+ DDR pretraining) | 81.0% | 71.7% · κ 0.748 | **81.4% · κ 0.831** |
| **v6 + v7 ensemble (final)** | 82.1% | **73.3%** · κ 0.764 | 75.4% · κ 0.753 |

κ = quadratic weighted kappa. Messidor-2 is never used for training, so it is the true external test. DDR **test** is held out, but v7 trained on DDR's separate train split.

**What this shows**

- The competition model (v6) generalised to France but **under-graded Moderate disease on Chinese images** (half predicted as No DR).
- Adding DDR data fixed that (Moderate 32% → 62%, κ 0.64 → 0.83) without improving the fully unseen French data: new data mostly helps its own domain.
- The **v6 + v7 ensemble** is the most balanced model: best accuracy on the unseen dataset and strong everywhere else.

---

## Clinical evaluation (final v6 + v7 ensemble)

Screening programmes ask one question: **does this patient need an eye doctor?** (referable DR = grade 2 or higher).

| Referable DR | IDRiD (India) | Messidor-2 (France) | DDR (China) |
|---|---|---|---|
| **ROC AUC** | **0.990** | **0.953** | **0.961** |
| Specificity at 90% sensitivity | 96.8% | 85.6% | 90.2% |
| Sensitivity / specificity at threshold 0.5 | 92.5% / 96.8% | 76.4% / 97.1% | 60.7% / 99.1% |

The default threshold under-refers on unfamiliar cameras, so **each site needs its own operating point**. Once tuned, the model reaches 90% sensitivity everywhere.

<p align="center"><img src="results/roc_messidor2.png" width="45%"> <img src="results/coverage_messidor2.png" width="50%"></p>

**Refer when unsure.** If the model hands its least confident images to a human grader, 5-grade accuracy rises on every dataset:

| Images the model answers | IDRiD | Messidor-2 | DDR |
|---|---|---|---|
| 100% | 82.1% | 73.3% | 75.4% |
| 90% | 84.2% | 76.6% | 78.9% |
| 80% | 85.1% | 80.2% | 82.4% |

---

## Calibration: are the confidences honest?

A screening tool needs confidences you can trust: "80% sure" should be right about 80% of the time. I measured the expected calibration error (ECE) of the ensemble, then tested whether temperature scaling helps.

| | IDRiD (84) | Messidor-2 (1,744) | DDR (3,759) |
|---|---|---|---|
| Mean confidence vs accuracy | 68.3% vs 82.1% | 68.5% vs 73.3% | 74.3% vs 75.4% |
| **ECE, raw model** | 14.1% | **5.1%** | **4.7%** |
| ECE after temperature fitted on IDRiD (T = 0.62) | 7.5% | 10.4% (worse) | 11.2% (worse) |

**How many labelled images does a new hospital need to recalibrate?** I fitted T on *n* images from each external set and measured ECE on the rest (50 repeats):

| Images used to fit T | Messidor-2 ECE | DDR ECE |
|---|---|---|
| none (raw) | 5.1% | 4.7% |
| 25 | 6.3 ± 3.8% | 7.7 ± 3.1% |
| 100 | 4.1 ± 1.9% | 5.6 ± 0.9% |
| 200 | 3.4 ± 1.5% | 5.7 ± 1.0% |

<p align="center"><img src="results/reliability_messidor2.png" width="45%"> <img src="results/calibration_site.png" width="50%"></p>

- The raw ensemble is **already well calibrated on unseen hospitals** (ECE about 5%); label smoothing, mixup and ensembling are the likely reasons.
- A temperature fitted on one hospital **does not transfer**: it doubled ECE on the other two.
- Per-site recalibration **helps only with ~200+ labelled images** (Messidor-2), and with fewer than 100 it makes things worse.

---

## Small, fast model: knowledge distillation

The ensemble (2 × EfficientNetV2-S with 4-flip TTA) takes about 1 s per image on a CPU. I distilled it into a **MobileNetV3-Large** (4.2 M parameters), trained with the same data and recipe plus the teacher's soft labels (KL loss, T = 2, weight 0.7). A second copy trained on hard labels only shows what distillation adds.

| Model | Size | CPU time / image (4 threads) | IDRiD val | Messidor-2 |
|---|---|---|---|---|
| Teacher: ensemble + TTA | 163 MB | 1,004 ms | 82.1% | 73.3% (κ 0.76) |
| Student, hard labels only | 17 MB | — | 77.4% | — |
| **Student, distilled (ONNX, 1 pass)** | **17 MB** | **18 ms** | **79.8%** | **66.6% (κ 0.71)** |
| Student, distilled, int8 | 4.7 MB | 16 ms | 67.9% | 66.1% (κ 0.56) |

- **56× faster and 10× smaller** for −2.4 points on IDRiD; distillation added +2.4 points over hard labels (2 images on 84, so treat it as a small gain).
- The gap is **larger on the unseen hospital** (−6.7 points): the small model generalises less well than the ensemble.
- **Static int8 quantization failed** for MobileNetV3 (−12 points on IDRiD, almost no speed-up), so the fp32 ONNX model is the one to deploy.
- TTA adds nothing for the student, so a single pass is enough.

---

## Explainability: is the model looking at real lesions?

Heatmaps alone can be misleading, so I **measured** them. On the 225 DDR lesion-segmentation test images, with pixel masks drawn by experts, I checked where the Grad-CAM peak falls. The v6 model never saw any DDR image.

| | v6 | v7 | Random point |
|---|---|---|---|
| **Heatmap peak on a lesion** (16 px tolerance) | **67.1%** | 62.7% | 23.5% |
| Heatmap energy on lesions vs lesion area | 2.0× | 2.2× | 1.0× |
| Pixel AUC (heatmap as lesion detector) | 0.70 | 0.74 | 0.50 |

<p align="center"><img src="results/lesioncam_v6.png" width="100%" alt="Grad-CAM peaks (x) against expert lesion outlines"></p>

By lesion type, the peak lands most often on **haemorrhages** (39–45%) and **hard exudates** (30–40%), and less on **microaneurysms** (21–27%), which are only a few pixels wide, finer than Grad-CAM's 16 × 16 grid.

| Correct: Mild (93%) | Failure case: No DR predicted as Mild |
|---|---|
| <img src="results/IDRiD_079_gradcam.png" width="100%"> | <img src="results/IDRiD_078_gradcam.png" width="100%"> |

---

## Run-to-run variance

Same data and settings, two random seeds:

| | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|
| v6, IDRiD validation accuracy | 76.2% | 83.3% | 79.8 ± 5.0% |
| v7, Messidor-2 kappa | 0.721 | 0.748 | 0.735 ± 0.019 |
| v7, DDR kappa | 0.802 | 0.831 | 0.817 ± 0.021 |

On the 84-image IDRiD validation set one image is 1.2%, so single-run numbers there should be read with care; the large external sets are far more stable.

---

## Lessons learned

1. **Transfer learning was the biggest single gain** (+19 points over the baseline).
2. **More relevant data beat bigger models:** external pretraining helped more than any architecture change.
3. **Resolution matters:** a retinal foundation model (RETFound) at 224 px underperformed CNNs at 512 px because microaneurysms are tiny.
4. **Small validation sets are noisy:** the same recipe scored 76% or 83% depending only on the random seed (1 image = 1.2%).
5. **One-hospital accuracy is not enough:** external validation exposed a weakness invisible on IDRiD.
6. **Thresholds must be set per site:** the AUC transfers well, but the best cut-off does not.
7. **Measure explanations:** checking Grad-CAM against expert masks showed it finds larger lesions well but misses microaneurysms.
8. **Calibration does not transfer either:** a temperature fitted on one hospital made the others worse; the untouched ensemble was best.
9. **Smaller models pay most on new hospitals:** distillation kept in-domain accuracy close, but the external gap grew; int8 quantization broke MobileNetV3.

---

## Repository structure

```
├── prep_aptos.py          # resize APTOS 2019 to 512 px
├── prep_ddr.py            # resize DDR train/valid to 512 px (skips ungradable)
├── prep_messidor.py       # convert Messidor-2 (Hugging Face) for testing
├── train_aptos.py         # APTOS pretraining + IDRiD fine-tuning (competition model)
├── train_aptos_ddr.py     # + DDR data in pretraining
├── select_ensemble.py     # score model combinations, export TorchScript
├── build_ensemble.py      # build an ensemble from checkpoints
├── evaluate_external.py   # accuracy, per-class accuracy, kappa, confusion matrix
├── gradcam.py             # Grad-CAM heatmaps
├── lesion_cam.py          # Grad-CAM vs expert lesion masks (pointing game, energy, pixel AUC)
├── clinical_eval.py       # referable-DR AUC, sensitivity/specificity, accuracy vs coverage
├── calibrate.py           # ECE, reliability diagrams, temperature scaling
├── calibrate_site.py      # recalibration with n labelled images from a new hospital
├── distill.py             # knowledge distillation into MobileNetV3 (with a hard-label control)
├── bench_student.py       # ONNX export, int8 quantization, CPU speed and accuracy
├── experiments/           # earlier versions from the experiment history
│   ├── v2_efficientnet_b2.py
│   ├── v3_ensemble_tta.py
│   ├── v4_aptos_ordinal.py
│   └── v5_retfound.py
└── results/               # figures
```

## Reproduce

```bash
pip install torch torchvision pillow matplotlib huggingface_hub
python prep_aptos.py && python prep_ddr.py
python train_aptos_ddr.py                                 # ~1.5 h on one A30
python build_ensemble.py model.pth efficientnet_v2_s:ckpt6_efficientnet_v2_s_s2.pt efficientnet_v2_s:ckpt7_efficientnet_v2_s_s2.pt
python evaluate_external.py model.pth <labels.csv> <image_dir>
python gradcam.py --ckpt ckpt7_efficientnet_v2_s_s2.pt --data <class-folder dataset> --out results/
python clinical_eval.py model.pth --csv <labels.csv> --images <image_dir> --name messidor2
python lesion_cam.py --ckpt ckpt6_efficientnet_v2_s_s2.pt --name v6 --images <ddr lesion images> --ann <ddr lesion masks>
python calibrate.py && python calibrate_site.py          # CPU, uses results/probs_*.csv
python distill.py                                         # ~1.5 h on one A30
python bench_student.py                                   # CPU
```

Datasets are not included; see their own licences: [IDRiD](https://idrid.grand-challenge.org/), [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection), [DDR](https://github.com/nkicsl/DDR-dataset), [Messidor-2](https://www.adcis.net/en/third-party/messidor2/).

---

## Author

**Soham Gupta**, M.S. Artificial Intelligence, Chang Gung University, Taiwan
Competition team: Soham Gupta, Jona M. Hallbauer, Vo Bich Loan
