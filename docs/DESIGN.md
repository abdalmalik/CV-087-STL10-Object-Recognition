# Design notes: why each step is done this way

L5, L11 and L12 refer to the COM404 lectures on SIFT, on support vector machines, and on k-means with the bag of
visual words.

* **Dense grid instead of the DoG detector (L5).** The detector keeps few, high-contrast blobs on a
  96x96 image; recognition works better when every region votes, so SIFT descriptors are computed on a
  regular grid (11 x 11 = 121 patches). Orientation assignment is skipped (upright SIFT): object
  categories have a canonical orientation.
* **Patch size vs OpenCV.** OpenCV's SIFT window is 6 x `KeyPoint.size` pixels wide, so a 16 px patch
  uses `size = 16/6`. The common shortcut `KeyPoint(x, y, 16)` would make every "local" descriptor
  cover the entire 96 px image. `tests/test_features.py` checks the support.
* **Lossless compact cache.** OpenCV's SIFT values are whole numbers in 0..255, so descriptors are
  stored as `uint8` (15.5 KB per image). The cache key is a hash of all feature parameters (and the
  OpenCV version), so changing a parameter never reuses stale features.
* **k-means vocabulary from unlabelled images (L12).** k-means needs no labels; each centre is a
  prototype patch ("visual word"). MiniBatchKMeans with k-means++ seeding makes clustering 10^5
  128-D vectors fast on a laptop and avoids poor local minima.
* **Fair labelled/unlabelled comparison.** Both vocabularies are built by the same function from
  *exactly* `vocabulary.n_descriptors` descriptors with the same k-means settings and seed; only
  the image source differs. The labelled vocabulary uses exactly the labelled images the SVM trains on.
* **L1 normalisation (L12).** Turns word counts into frequencies, so images with different numbers of
  patches stay comparable. Optional Hellinger (square-root) mapping and a 2x2 spatial pyramid are
  implemented but off by default. The improved model ([`configs/improved.yaml`](../configs/improved.yaml))
  switches the pyramid on and appends a colour histogram (`encoding.color_bins`).
* **C by cross-validation (L11).** The soft-margin C trades margin width against training errors and is
  chosen by stratified 5-fold CV on the training images only. Standardisation sits inside the sklearn
  `Pipeline`, so it is re-fitted on each CV split. The test set is used once, for the final score.
  The best C depends strongly on the vocabulary size. Measured: CV accuracy levels off from C ≈ 0.01 for
  k = 50–100, the best C is 1e-4 for k = 500 and 1e-5 for k = 2000. More visual words mean more weights to fit,
  so stronger regularisation pays off. That is why the grid spans 1e-6 to 0.1, and why C must be re-tuned
  for every k rather than fixed once.
* **Reproducibility.** Every random step has an explicit seed; each run saves its full configuration,
  library versions and timestamp in `results/metrics/<run>.json`.

## Additions to the suggested project layout

The project brief suggested a file layout. `pipeline.py`, `significance.py`, `compare_vocabularies.py` and the two
`demo.py` files were added to it.
`pipeline.py` holds the end-to-end run, so that `train.py`, `run_experiments.py`, `run_baseline.py` and the
smoke test all execute identical code. `tests/test_config.py` (configuration system), `tests/test_classifier.py`
(C search, χ² kernels), `tests/test_significance.py` (McNemar's test) and `tests/test_demo.py` (live demo) are
extra test files.
