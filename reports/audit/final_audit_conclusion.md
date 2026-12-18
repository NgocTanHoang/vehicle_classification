# Final Audit Conclusion (Updated)

## Key Findings
1. **Primary root cause of real-world drop:** Severe shortcut learning driven by mismatched JPEG quality (`Q≈67` in `data_final` vs `Q≈89–94` in external sources), resolution, and aspect ratio (`100%` square in `bus/car/motorcycle/ambulance` vs non-square Open Images V7 only in `bicycle/truck/fire_truck`).
2. **Metadata-only 5-fold CV accuracy** reached **47.36%** on `raw + external` and **35.88%** on the previous `processed/` dataset (vs **14.29%** random baseline).
3. **Secondary factors:**
   - `CenterCrop(224)` risks clipping wide vehicles (`aspect_ratio >= 1.5`: 6.1–7.0% in `bicycle/truck/fire_truck`).
   - `fire_truck` contains **17.3%** white/studio background images (`158/913`).

## Required Remediation (Implemented in `02_data_preprocessing.ipynb`)
1. Export **all 7 classes** with uniform **Letterbox `256×256` RGB** and unified **JPEG `Q=80`, `subsampling=2`** (`src/data/split_dataset.py`).
2. Replace `CenterCrop` with `LetterboxPad(224)` in `get_train_transforms()`, `get_eval_transforms()`, `predict.py`, and `gradcam.py`.
3. Add `RandomJPEGCompression(quality=(40, 95), p=0.5)` and `RandomBlurOrDownscale(p=0.25)` during training (`src/data/augmentation.py`).
4. Re-verify **metadata-only accuracy** drops close to random baseline after preprocessing.
5. Future enrichment recommendation: balance multi-source high-res photos across all 7 classes (especially `car` SUV/pickup/side-view, `bus`, `motorcycle`, `ambulance`, and extra non-studio `fire_truck`).
