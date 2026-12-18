# Dataset Audit Report (Updated — Shortcut & Source Leakage Analysis)

## 1. Confirmed Root Cause of Real-World Domain Shift
Quantitative auditing in `01_data_audit.ipynb` confirms a severe **source / resolution / aspect-ratio / JPEG compression shortcut** across the 7 vehicle classes:

| Source | Mean W×H | Mean Aspect Ratio | Mean File Size | Bytes/Pixel | Est. JPEG Quality |
|---|---:|---:|---:|---:|---:|
| `data_final` | 256×256 | 1.00 | 13.89 KB | 0.22 | **66.61** |
| `firetruck_dataset_candidate` | 256×256 | 1.00 | 30.92 KB | 0.48 | **93.37** |
| `kaggle_ambulance_dataset` | 256×256 | 1.00 | 31.89 KB | 0.50 | **93.37** |
| `kaggle_bicycle_dataset` | 2881×3580 | 0.83 | 3,647.06 KB | 0.37 | **93.69** |
| `openimages_v7` | 994×759 | 1.35 | 199.86 KB | 0.27 | **89.36** |

- `bus` (1,890), `car` (3,360), and `motorcycle` (1,874) are **100% from `data_final`** (`256×256`, heavily compressed `Q≈67`).
- `openimages_v7` and `kaggle_bicycle_dataset` (high-res, non-square, `Q≈89–94`) appear **only in `bicycle`, `truck`, and `fire_truck`**.
- `ambulance` (96.1%) and `fire_truck` (61.6%) rely heavily on `Q≈93` external datasets.
- `fire_truck` also has **17.3%** (158/913) white/studio background images (vs 0.6% for `car`).

## 2. Metadata-Only Shortcut Classifier Accuracy (5-fold CV)
Random baseline for 7 classes: **`14.29%`**.

| Dataset | LogisticRegression Acc | RandomForest Acc |
|---|---:|---:|
| `raw + external` (14,030 orig images) | **47.36% ± 0.71%** (3.31× random) | **37.66% ± 0.98%** |
| `processed` BEFORE fix (11,705 images) | **35.88% ± 0.37%** (2.51× random) | **28.25% ± 0.96%** |

## 3. Aspect Ratio & Label Cross-Check
- Extreme aspect ratios (`>= 1.5` wide or `<= 0.7` tall) exist only in `bicycle` (7.0% wide, 4.0% tall), `truck` (6.5% wide), and `fire_truck` (6.1% wide), risking front/rear cutoff under `CenterCrop(224)`.
- Label order verified: `src.config.CLASS_NAMES == data/metadata/class_mapping.json["class_names"]` (`['ambulance', 'bicycle', 'bus', 'car', 'fire_truck', 'motorcycle', 'truck']`).
- `IMAGENET_MEAN = (0.485, 0.456, 0.406)`, `IMAGENET_STD = (0.229, 0.224, 0.225)`.
