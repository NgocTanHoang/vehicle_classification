# Dataset audit and final preprocessing decision

The final export uses **Direct Resize 256x256, JPEG Q=70, subsampling=2** with bicubic interpolation and no padding. Training applies random crops, JPEG recompression and blur or downscaling. Evaluation resizes to 224×224 and applies ImageNet normalization.

## What the audit detected

Image source, resolution, aspect ratio and compression correlate with class. For example, all 1,890 original bus images came from one source, while the 913 fire truck images came from three. A classifier can exploit these cues without learning vehicle shape. The [source counts](source_class_distribution.csv) describe 14,030 originals before deduplication.

The audit used stratified five-fold cross-validation with logistic regression and random forest. Metadata features included dimensions, aspect ratio, file size, bytes per pixel and estimated JPEG quality. The border experiment used padding indicators and bar ratios. These are diagnostic classifiers, separate from the five vehicle classifiers evaluated on the held-out test set.

## Evidence and trade-offs

- [Original and early processed datasets](shortcut_audit_summary.json) yielded metadata-only logistic regression accuracies of 47.36% and 35.88%. The raw and processed cohorts differ in size and class balance.
- [Letterbox Q=80](shortcut_after_fix.json) reduced metadata accuracy to 20.57% but introduced a [border-only shortcut](intermediate_letterbox_grid.png). The [historical benchmark table](../../README.md#anti-shortcut-audit--3-milestone-comparison) recorded 1,458 padded images and border-only accuracy of 22.30% for logistic regression and 21.90% for random forest.
- [Direct resize](shortcut_after_direct_resize.json) removed detectable bars from all 11,705 images. Both border classifiers reached 15.38%, consistent with always predicting a largest class (1,800/11,705). Uniform random guessing yields 14.29%. Metadata accuracy remained at 20.47% and 17.01%, respectively.

Direct resize can distort vehicle proportions. It was selected to reduce padding cues, not to maximize every benchmark score. Residual metadata signal remains. These measurements quantify a systematic risk but cannot establish which cues an individual network used or explain all errors on real-world photos. A source-disjoint evaluation would help measure generalization to unseen sources.
