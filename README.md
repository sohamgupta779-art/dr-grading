# Diabetic Retinopathy Grading from Fundus Photographs

Five-grade diabetic retinopathy (DR) classification with EfficientNetV2-S, external-data pretraining, an ordinal-aware loss and test-time augmentation, **validated on three datasets from three countries** and explained with Grad-CAM.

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
| **Explainability** | Grad-CAM shows attention on lesions, not borders or artefacts |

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

## Explainability (Grad-CAM)

| Correct: Mild (93%) | Failure case: No DR predicted as Mild |
|---|---|
| <img src="results/IDRiD_079_gradcam.png" width="100%"> | <img src="results/IDRiD_078_gradcam.png" width="100%"> |

The model attends to lesion regions inside the retina, not the image border or optic disc. On healthy eyes, which have nothing to find, attention is diffuse and occasionally latches onto a single spot, which explains some false positives.

---

## Lessons learned

1. **Transfer learning was the biggest single gain** (+19 points over the baseline).
2. **More relevant data beat bigger models:** external pretraining helped more than any architecture change.
3. **Resolution matters:** a retinal foundation model (RETFound) at 224 px underperformed CNNs at 512 px because microaneurysms are tiny.
4. **Small validation sets are noisy:** the same recipe scored 76% or 83% depending only on the random seed (1 image = 1.2%).
5. **One-hospital accuracy is not enough:** external validation exposed a weakness invisible on IDRiD.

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
```

Datasets are not included; see their own licences: [IDRiD](https://idrid.grand-challenge.org/), [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection), [DDR](https://github.com/nkicsl/DDR-dataset), [Messidor-2](https://www.adcis.net/en/third-party/messidor2/).

---

## Author

**Soham Gupta**, M.S. Artificial Intelligence, Chang Gung University, Taiwan
Competition team: Soham Gupta, Jona M. Hallbauer, Vo Bich Loan
