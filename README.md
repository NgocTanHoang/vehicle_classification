# Vehicle Image Classification (7 Classes)

An end-to-end computer vision pipeline for road vehicle classification across **7 canonical classes** (`ambulance`, `bicycle`, `bus`, `car`, `fire_truck`, `motorcycle`, `truck`).

**[Try the live demo](https://vehicleclassification-dmejxgnf8jb2vfamfzeqvy.streamlit.app/)** · [Technical report (Vietnamese)](reports/final_report.md) · [Kaggle run details](reports/kaggle_runs.md) · [Metrics CSV](reports/model_comparison.csv)

EfficientNet-B0 correctly classified **1,653 of 1,756** test images. MobileNetV2 made 22 more errors but uses only 8.75 MB of weights. For a quick comparison, try the same image from [the sample gallery](app/sample_images/) with both models. The app shows the top three scores and an optional Grad-CAM overlay. A score describes one prediction, while test accuracy summarizes the full test set.

![Five models ranked by test accuracy](reports/figures/test_accuracy.png)

### Key Engineering Highlights

- **Data audit and duplicate checks:** Removed **2,611** offline `aug_*` files before splitting, filtered **198** non-image XMLs, and removed **77** exact MD5 + **288** perceptual-hash (pHash) duplicates across all sources (`0` MD5 overlap between `train`, `val`, and `test`).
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

### Source mix and cleaning

Bus, car and motorcycle images each came from a single source. Color shows the source share within each class, while the numbers count original images.

![Images per class and source](reports/figures/data_source_heatmap.png)

Deduplication reduced 14,030 original images to 13,665. Capping each class at 1,800 retained 11,705 images, including all 905 remaining fire trucks.

![Original, deduplicated and final counts](reports/figures/dataset_cleaning_summary.png)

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

| Model | Parameters | Size (MB) | Best epoch | Val Macro F1 | Test accuracy | Test Macro F1 | Fire truck F1 | Truck recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG + LinearSVC | — | 0.14 | — | 0.5452 | **54.27%** | 0.5216 | 0.3215 | 24.07% |
| Custom CNN v5 | 390,695 | 1.50 | 5 | 0.5687 | **57.92%** | 0.5793 | 0.5948 | 38.52% |
| MobileNetV2 v6 | 2,232,839 | 8.75 | 9 | 0.9254 | **92.88%** | 0.9251 | 0.8806 | 88.89% |
| EfficientNet-B0 v3 | 4,016,515 | 15.61 | 11 | 0.9386 | **94.13%** | 0.9388 | 0.9051 | 88.15% |
| ViT-B/16 v2 | 85,804,039 | 327.37 | 1 | 0.8954 | **89.46%** | 0.8824 | 0.7521 | 73.33% |

The best epoch maximizes validation Macro F1. Each class contributes equally to this score, including the 136 fire trucks. Accuracy counts every test image equally. HOG uses validation to select `C=0.005` instead of an epoch. The [archived results](reports/results/) include class counts and confusion matrices for all five models.

![Per-class F1 across five models](reports/figures/class_f1.png)

### Kaggle runs · 19 December 2026

Both jobs completed on Tesla T4. Custom CNN v5 peaked at epoch 5 of 10. ViT-B/16 v2 peaked at epoch 1 of 6. Both stopped after five epochs without a better validation Macro F1. Compared with the previous local checkpoints, test accuracy dropped by 3.87 and 3.02 percentage points respectively. The differences alone cannot identify a cause.

![Rows are true labels and columns are predictions](reports/figures/kaggle_confusion.png)

### Anti-Shortcut Audit & 3-Milestone Comparison

To reduce the risk of resolution, JPEG compression, and letterbox-bar shortcuts across data sources, all `11,705` images were standardized to **Direct Resize `256×256` (`BICUBIC`, JPEG `Q=70`, `subsampling=2`)** with `RandomResizedCrop(224, ratio=(0.55, 1.80))`, `RandomJPEGCompression(40..95)`, and `RandomBlurOrDownscale` during training:

| Dataset Stage | Metadata-only 5-fold CV (LogReg / RF) | Border-only 5-fold CV (LogReg / RF) | Letterboxed Images |
|---|---:|---:|---:|
| `raw + external` (`14,030` orig) | 47.36% / 37.66% | — | — |
| `processed` Before Fix (short side 256, `Q=92`) | 35.88% / 28.25% | — | — |
| `processed` Letterbox (`256×256`, `Q=80`) | 20.57% / 16.89% | 22.30% / 21.90% | 1,458 |
| **`processed` Direct Resize (`256×256`, `Q=70`)** | **20.47% / 17.01%** | **15.38% / 15.38%** *(majority const.)* | **0 / 11,705** |

Border-only accuracy fell to the majority baseline (15.38%) after removing padding. Metadata still carried some class information. See the [audit findings](reports/audit/final_audit_conclusion.md).

![Five-fold CV of metadata and border features against uniform random guessing](reports/figures/shortcut_cv_comparison.png)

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
├── models/                         # Local training outputs and selected deployment weights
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
│   ├── audit/                      # Audit reports (CSV/MD/JSON)
│   ├── figures/                    # Evaluation and distribution plots
│   ├── results/                    # Archived metrics and epoch histories
│   ├── build_figures.py            # Offline chart regeneration
│   ├── kaggle_runs.md              # Run diagnostics and reproduction steps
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
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python 3.11 (recommended for local reproduction; `requirements.txt` also supports Python 3.11–3.14 with CPU-only PyTorch wheels). The requirements cover Streamlit, inference and notebook 08. For local ViT inference, place the matching weights in `models/vit/best_model.pth`. For notebooks 01–03, also install `scikit-image imagehash joblib`. To run the optional ONNX export benchmark, install `onnx onnxruntime`.

To rebuild the benchmark CSV, five evaluation charts and four dataset charts without downloading images or weights, run the following from the repository root. The script uses the existing CSV for model sizes and parameter counts, validates the archived test counts and scores, then replaces the generated files.

```bash
python -m pip install numpy matplotlib
python reports/build_figures.py
python reports/build_eda.py
```

### 2. Run Notebooks / Training

Run `jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=900 notebooks/08_model_evaluation.ipynb` with the processed test images and [local model outputs](reports/kaggle_runs.md) available. Use the offline scripts above for a fresh clone without those files.

- **Local preprocessing & evaluation:** run `notebooks/02_data_preprocessing.ipynb`, `03_ml_baseline_hog_svm.ipynb`, and `08_model_evaluation.ipynb`.
- **Kaggle GPU T4 training:** attach [the processed dataset](https://www.kaggle.com/datasets/ngctnhong/vehicle-7cls-processed) to notebooks 04–07. The current metadata targets **ViT only**. Match the notebook ID and code file before submitting another model. See [the reproduction guide](reports/kaggle_runs.md).

### 3. Launch Streamlit Demo

```bash
python -m streamlit run app/streamlit_app.py
```

### 4. Deploy on Streamlit Community Cloud

Live application on [Streamlit Community Cloud](https://vehicleclassification-dmejxgnf8jb2vfamfzeqvy.streamlit.app/).

- Connect this repository on [Streamlit Community Cloud](https://share.streamlit.io/).
- Set **Main file path** to `app/streamlit_app.py`.
- `requirements.txt` pins CPU-only PyTorch wheels (`--extra-index-url https://download.pytorch.org/whl/cpu`) and prebuilt `numpy`/`opencv-python-headless` wheels for clean deployment on Streamlit Cloud (Python 3.11–3.14).
- The deployed app automatically loads `EfficientNet-B0` (`15.61 MB`) and `MobileNetV2` (`8.75 MB`) directly from the repo (`ViT-B/16` is excluded due to GitHub's 100 MB file-size limit).

---

## Limitations & Future Work

- **`fire_truck` sample count:** Remains at `905` images (`~50%` of the `1,800` target per class). Adding more diverse fire truck images from Roboflow or domain datasets should further improve `fire_truck` vs `truck` separation.
- **Single-label crop assumption:** Current classifiers assume one primary vehicle per image. Integrating a **YOLOv5** detection stage (`models/detection/yolov5s.pt`) before classification will enable multi-vehicle street scene analysis.
- **Deployment optimization:** Benchmark the existing EfficientNet-B0 ONNX export on target devices and compare it with MobileNetV2 under the same workload.
