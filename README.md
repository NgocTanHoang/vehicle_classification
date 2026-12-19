# Vehicle Image Classification (7 Classes)

An end-to-end computer vision pipeline for road vehicle classification across **7 canonical classes** (`ambulance`, `bicycle`, `bus`, `car`, `fire_truck`, `motorcycle`, `truck`).

### Key Engineering Highlights

- **Data Audit & Zero Leakage:** Removed **2,611** offline `aug_*` files before splitting, filtered **198** non-image XMLs, and removed **77** exact MD5 + **288** perceptual-hash (pHash) duplicates across all sources (`0` MD5 overlap between `train`, `val`, and `test`).
- **Taxonomy Consolidation:** Merged `taxi` into `car` (`157` original taxi images preserved inside `car` during undersampling so the model still recognizes taxis as cars).
- **Targeted Data Enrichment:** Supplemented underrepresented classes from **Open Images V7** (`+700` `bicycle`, `+500` `truck`, `+191` `fire_truck`), then handled the remaining mild imbalance on `fire_truck` (`905` images vs `1,800`) via inverse-frequency `class_weights` (`1.849` in `CrossEntropyLoss`) and on-the-fly augmentation.
- **Reproducible Training & Evaluation:** Trained 4 PyTorch models on **Kaggle GPU Tesla T4** with `torch.amp` mixed precision, `AdamW`, `CosineAnnealingLR`, and `EarlyStopping` on validation Macro F1, benchmarked against a classical **HOG + LinearSVC** baseline.

---

## Pipeline Overview

```text
Data Audit (01) ─▶ Clean, MD5/pHash Dedup & Stratified Split (02)
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
Classical ML Baseline (03)      PyTorch DL on Kaggle T4 (04–07)
  HOG (64×64) + LinearSVC         Custom CNN / MobileNetV2 / EfficientNet-B0 / ViT-B/16
        └───────────────┬───────────────┘
                        ▼
        Evaluation, Confusion Matrix & Grad-CAM (08) ─▶ Streamlit App (app/streamlit_app.py)
```

---

## Dataset Summary

### Cleaning & Deduplication (`data/metadata/cleaning_summary.csv`)

| Rejection Reason                                    | Count | Notes                                                     |
| --------------------------------------------------- | ----: | --------------------------------------------------------- |
| `aug_prefix`                                      | 2,611 | Offline augmented copies excluded to prevent leakage      |
| `near_phash_duplicate`                            |   288 | Near-duplicate images (Hamming distance $\le 6$)        |
| `non_image`                                       |   198 | Annotation XML files in external bicycle source           |
| `exact_md5_duplicate`                             |    77 | Byte-identical duplicates across raw and external         |
| `corrupted` / `too_small` / `unmapped_folder` |     0 | All remaining images valid RGB, short side $\ge 100$ px |

### Stratified Split (`data/metadata/split_report.csv`)

| Class                        |     Train (70%) |       Val (15%) |      Test (15%) |            Total | Undersampled Dropped |
| ---------------------------- | --------------: | --------------: | --------------: | ---------------: | -------------------: |
| `ambulance`                |           1,260 |             270 |             270 |  **1,800** |                  145 |
| `bicycle`                  |           1,260 |             270 |             270 |  **1,800** |                    6 |
| `bus`                      |           1,260 |             270 |             270 |  **1,800** |                   83 |
| `car` *(incl. 157 taxi)* |           1,260 |             270 |             270 |  **1,800** |                1,557 |
| `fire_truck`               |             633 |             136 |             136 |    **905** |                    0 |
| `motorcycle`               |           1,260 |             270 |             270 |  **1,800** |                   73 |
| `truck`                    |           1,260 |             270 |             270 |  **1,800** |                   96 |
| **TOTAL**              | **8,193** | **1,756** | **1,756** | **11,705** |      **1,960** |

![Class Distribution](reports/figures/class_distribution.png)

---

## Model Benchmark (`reports/model_comparison.csv`)

Evaluated on the held-out Test Set (`N = 1,756`):

| Model                                   |     Params |      Size | Best Epoch |     Val Macro F1 |    Test Accuracy |    Test Macro F1 | `fire_truck` F1 | `truck` Recall |
| --------------------------------------- | ---------: | --------: | ---------: | ---------------: | ---------------: | ---------------: | ----------------: | ---------------: |
| **HOG + LinearSVC** (`C=0.005`) |         — |   0.14 MB |         — |           0.5489 |           55.81% |           0.5370 |            0.3566 |           26.67% |
| **Custom CNN**                    |    390,695 |   1.50 MB |          8 |           0.5981 |           61.79% |           0.6184 |            0.6351 |           36.67% |
| **MobileNetV2**                   |  2,232,839 |   8.75 MB |          9 |           0.9254 |           92.88% |           0.9251 |            0.8806 |     **88.89%** |
| **EfficientNet-B0** *(Best)*    |  4,016,515 |  15.61 MB |         11 | **0.9386** | **94.13%** | **0.9388** |            0.9051 |           88.15% |
| **ViT-B/16**                      | 85,804,039 | 327.37 MB |         11 |           0.9293 |           92.48% |           0.9228 |  **0.9064** |           80.00% |

### Anti-Shortcut Audit & 3-Milestone Comparison

To eliminate resolution, JPEG compression, and letterbox-bar shortcuts across data sources, all `11,705` images were standardized to **Direct Resize `256×256` (`BICUBIC`, JPEG `Q=70`, `subsampling=2`)** with `RandomResizedCrop(224, ratio=(0.55, 1.80))`, `RandomJPEGCompression(40..95)`, and `RandomBlurOrDownscale` during training:

| Dataset Stage | Metadata-only 5-fold CV (LogReg / RF) | Border-only 5-fold CV (LogReg / RF) | Letterboxed Images |
|---|---:|---:|---:|
| `raw + external` (`14,030` orig) | 47.36% / 37.66% | — | — |
| `processed` Before Fix (short side 256, `Q=92`) | 35.88% / 28.25% | — | — |
| `processed` Letterbox (`256×256`, `Q=80`) | 20.57% / 16.89% | 22.30% / 21.90% | 1,458 |
| **`processed` Direct Resize (`256×256`, `Q=70`)** | **20.47% / 17.01%** | **15.38% / 15.38%** *(majority const.)* | **0 / 11,705** |

*(Random baseline for 7 classes = `14.29%`.)*

| Model | Milestone | Test Accuracy | Test Macro F1 | `car` F1 | `truck` Recall | `fire_truck` F1 |
|---|---|---:|---:|---:|---:|---:|
| **MobileNetV2** | Before Fix | 91.40% | 0.9082 | **0.9151** | 80.37% | 0.8350 |
| **MobileNetV2** | Letterbox (`v5`) | 91.29% | 0.9066 | 0.8944 | 81.48% | 0.8203 |
| **MobileNetV2** | **Direct Resize (`v6`)** | **92.88%** | **0.9251** | 0.8959 | **88.89%** | **0.8806** |
| **EfficientNet-B0** | Before Fix | **94.59%** | **0.9426** | 0.9222 | 87.78% | 0.9030 |
| **EfficientNet-B0** | Letterbox (`v2`) | 94.48% | 0.9397 | **0.9279** | **88.52%** | 0.8769 |
| **EfficientNet-B0** | **Direct Resize (`v3`)** | 94.13% | 0.9388 | 0.9132 | 88.15% | **0.9051** |

> **Scope note:** The classifier is optimized for **single-vehicle images**. Crowded multi-vehicle street scenes should pass through an upstream object detector (e.g., YOLOv5) before classification.

---

## Deployment Benchmark (CPU)

Single-image (`batch_size = 1`, `224×224`) CPU inference benchmark for `EfficientNet-B0` (`10` warm-up + `100` timed runs; details in `models/efficientnet_b0/onnx_benchmark.json`):

| Format | File Size | Mean Latency (ms/img) | Speedup vs PyTorch | Numerical Parity (`8/8` samples) |
|---|---:|---:|---:|---|
| **PyTorch FP32** (`best_model.pth`) | 15.61 MB | 69.07 ms | 1.00× | Baseline |
| **ONNX Runtime FP32** (`model.onnx`, opset 17) | 15.31 MB | **16.45 ms** | **4.20×** | `max_abs_diff` logits `7.03e-06`, probs `1.16e-09`, Top-1 match **8/8 (100%)** |

*(Dynamic INT8 quantization was also evaluated but discarded because CPU dynamic Conv quantization degraded top-1 accuracy and ran slower than FP32 at `80.11 ms/img`.)*

---

## Visual Diagnostics

### Training & Validation Curves

![Training Curves](reports/figures/training_curves.png)

### Confusion Matrix (EfficientNet-B0)

![Confusion Matrix](reports/figures/confusion_matrix.png)

### Grad-CAM Saliency Analysis

![Grad-CAM Examples](reports/figures/gradcam_examples.png)

### Sample Predictions

![Sample Predictions](reports/figures/sample_predictions.png)

---

## Repository Structure

```text
vehicle-image-classification/
├── app/
│   ├── sample_images/              # 8 curated test samples (7 classes + 1 challenging error)
│   └── streamlit_app.py            # Interactive Streamlit demo with Grad-CAM
├── data/
│   ├── metadata/                   # class_mapping.json, split_report.csv, cleaning_summary.csv, dataset_summary.csv
│   ├── processed/                  # train/ val/ test/ (ignored by git)
│   └── raw/                        # 8 raw classes + external_sources/ (ignored by git)
├── models/                         # Saved checkpoints, history.json, metrics.json (ignored by git)
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_ml_baseline_hog_svm.ipynb
│   ├── 04_custom_cnn_training.ipynb
│   ├── 05_transfer_learning_mobilenet.ipynb
│   ├── 06_transfer_learning_efficientnet.ipynb
│   ├── 07_vit_experiment.ipynb
│   ├── 08_model_evaluation.ipynb
│   └── kernel-metadata.json
├── reports/
│   ├── audit/                      # 24 audit reports (CSV/MD/JSON)
│   ├── figures/                    # All 5 evaluation & distribution plots
│   ├── final_report.md             # Detailed technical report
│   └── model_comparison.csv        # 5-model summary metrics
├── src/
│   ├── config.py                   # Auto-detects local / Kaggle / Colab environments
│   ├── data/                       # download_openimages.py, clean_dataset.py, split_dataset.py, augmentation.py
│   ├── models/                     # custom_cnn.py, mobilenet.py, efficientnet.py, vit.py
│   ├── training/                   # train.py (AMP), callbacks.py, metrics.py
│   ├── evaluation/                 # evaluate.py, confusion_matrix.py, gradcam.py
│   └── inference/                  # class_names.py, predict.py
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Installation

```bash
pip install -r requirements.txt
```

*(Install `timm` if running `ViT-B/16` inference locally.)*

### 2. Run Notebooks / Training

- **Local preprocessing & evaluation:** run `notebooks/02_data_preprocessing.ipynb`, `03_ml_baseline_hog_svm.ipynb`, and `08_model_evaluation.ipynb`.
- **Kaggle GPU T4 training:** upload `data/processed/` + `data/metadata/` via `kaggle datasets create` and push `notebooks/04_`–`07_` using `notebooks/kernel-metadata.json`.

### 3. Launch Streamlit Demo

```bash
streamlit run app/streamlit_app.py
```

### 4. Deploy on Streamlit Community Cloud

- Connect this repository on [Streamlit Community Cloud](https://share.streamlit.io/).
- Set **Main file path** to `app/streamlit_app.py`.
- The deployed app automatically loads `EfficientNet-B0` (`15.61 MB`) and `MobileNetV2` (`8.75 MB`) directly from the repo (`ViT-B/16` is excluded due to GitHub's 100 MB file-size limit).

---

## Limitations & Future Work

- **`fire_truck` sample count:** Remains at `905` images (`~50%` of the `1,800` target per class). Adding more diverse fire truck images from Roboflow or domain datasets should further improve `fire_truck` vs `truck` separation.
- **Single-label crop assumption:** Current classifiers assume one primary vehicle per image. Integrating a **YOLOv5** detection stage (`models/detection/yolov5s.pt`) before classification will enable multi-vehicle street scene analysis.
- **Deployment optimization:** Export `EfficientNet-B0` (`15.61 MB`) or `MobileNetV2` (`8.75 MB`) to **ONNX / TensorRT** for low-latency edge inference.
