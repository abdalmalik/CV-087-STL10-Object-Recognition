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

## Improved model v2: the choices behind it

Details and the measured numbers are in [RESULTS.md](RESULTS.md#improved-model-v2-a-second-extension).

* **Soft votes for the 5 nearest words (L12).** Hard assignment gives a patch's whole vote to one word, even when
  the patch lies halfway between two. Each patch now splits one vote over its m = 5 nearest words, with weights
  exp(−β (d² − d₁²) / s). Dividing by s, the vocabulary's k-means error per descriptor, makes β = 5 independent of
  the descriptors' scale. The 5 nearest of 2,000 words come from one matrix product per batch
  (‖x − c‖² = ‖x‖² − 2 x·c + ‖c‖²); batches run in threads with a single-threaded BLAS, so the result does not
  depend on the number of threads.
* **Max pooling.** A word's value in a region is its strongest vote there, which detects a part instead of
  measuring its area, so a small object is not drowned out by a large background. The vector of all regions is
  then L2-normalised.
* **No TF-IDF.** TF-IDF multiplies each word by a constant idf > 0, and the scaler divides every feature by its
  standard deviation, so the SVM would not change at all (unit test). The spatial pyramid, which the brief also
  suggests, is used (v1 and v2).
* **Mirror images without new SIFT.** A mirrored patch's SIFT descriptor is a fixed reordering of the original's 128
  numbers: the 4 × 4 cells swap left and right, and gradient direction b becomes (4 − b) mod 8. So the mirror image
  of every training and test image is encoded from the cached descriptors, and patch positions x become 95 − x.
  A unit test compares the reordering with OpenCV's descriptors of mirrored images.
* **No leak from mirror twins.** The C search uses its own cross-validation loop, so that an image and its mirror
  image are always in the same fold. Validating on the twin of a training image would make CV look better than the
  test set.
* **Scaling without centring.** `StandardScaler(with_mean=False)` keeps the zeros of the vectors, so they stay sparse
  (about a third non-zero), and three SVM fits on 10,000 vectors run side by side. Its CV accuracy was no worse
  (60.94% against 60.36% for v1's vectors); only the best C moved.
* **Calibrated probabilities.** A softmax of the SVM scores at temperature T (Guo et al. 2017), with T fitted on the
  training images' out-of-fold CV scores, never on test images. It is a single number fitted on 5,000 scores, so it
  hardly overfits, and it changes no prediction.
* **Exact explanations.** A linear SVM's score is Σⱼ wⱼ xⱼ + b. Each visual word's term wⱼ xⱼ is split over the
  patches that voted for it: in proportion to their votes for sum pooling, all to the strongest vote for max
  pooling. So the evidence map of an image adds up exactly to its score (unit test), and no approximation such as
  occlusion is needed.

## Additions to the suggested project layout

## Additions to the suggested project layout

The project brief suggested a file layout. `pipeline.py`, `significance.py`, `compare_vocabularies.py`, the two
`demo.py` files, `explain.py` (exact explanations), `report.py` and `evaluate_models.py` (the evaluation report) were
added to it.
`pipeline.py` holds the end-to-end run, so that `train.py`, `run_experiments.py`, `run_baseline.py` and the
smoke test all execute identical code. `tests/test_config.py` (configuration system), `tests/test_classifier.py`
(C search, χ² kernels), `tests/test_significance.py` (McNemar's test), `tests/test_demo.py` (live demo) and the five
files for the extensions (`test_encoding_upgrades.py`, `test_classifier_upgrades.py`, `test_explain.py`,
`test_demo_upgrades.py`, `test_report.py`) are extra test files.
