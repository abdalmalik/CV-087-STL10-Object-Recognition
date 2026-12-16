# CV-087: Object recognition on STL-10 with a visual vocabulary

COM404 Computer Vision course project (Al-Farabi University). A purely **classical** pipeline:
no deep learning and no pretrained CNN features anywhere.

**Problem (brief).** STL-10 has few labelled images (500 per class) but 100,000 unlabelled ones:
build the visual vocabulary from the unlabelled data.

```
96x96 RGB image -> grayscale
  -> dense SIFT: 121 patches of 16x16 px every 8 px, 128-D each          (Lecture 5)
  -> nearest visual word; vocabulary = k-means centres of descriptors
     sampled from UNLABELLED images (MiniBatchKMeans, k-means++)         (Lecture 12)
  -> k-bin bag-of-visual-words histogram, L1-normalised                  (Lecture 12)
  -> linear SVM, C chosen by 5-fold CV on the training images only       (Lecture 11)
  -> accuracy, per-class accuracy, macro-F1, confusion matrix
```

The same pipeline with a vocabulary built from the **labelled** training images (same number of
descriptors, same k-means settings) is the comparison the brief asks for; the vocabulary size
k is swept from 50 to 2,000 words. A 32x32 raw-pixel baseline with a linear SVM gives the first number.

## Status and results

Steps 1 and 2 are complete. Step 3 is implemented and covered by 73 unit tests. Step 4's sweep over vocabulary
source and size has been run under both protocols: all 5,000 training images, and the official 10 folds. McNemar's
test checks whether the two vocabularies really differ (results below). Step 7 is in progress: `scripts/demo.py` is the
live classroom demo (step 12 of the guide), and a fresh clone reproduced every committed result exactly (see
*Reproducibility check* below). An improved model, an extension beyond the brief, reaches 61.2% (see *Improved
model* below). Measured on 2026-12-12 (the improved model on 2026-12-15) on this project's laptop (Intel
i7-13700HX, 24 threads, 24 GB RAM, Python 3.14.7):

| Run | Train / test images | Test accuracy (± binomial SE) | Macro-F1 | Wall time |
|---|---|---|---|---|
| Baseline: 32x32 grayscale pixels + linear SVM | 5,000 / 8,000 | 29.5% ± 0.5 | 0.274 | 1–2.5 min |
| BoVW: unlabelled vocabulary, k = 500, linear SVM | 5,000 / 8,000 | 43.2% ± 0.6 | 0.422 | 20–45 s |
| **BoVW: unlabelled vocabulary, k = 2000, linear SVM** | 5,000 / 8,000 | **44.6% ± 0.6** | 0.432 | 3–4 min |
| BoVW: labelled vocabulary, k = 2000, linear SVM | 5,000 / 8,000 | 44.7% ± 0.6 | 0.432 | 2.7 min |
| Extension: improved model (denser multi-scale SIFT + 2×2 pyramid + colour, k = 2000, linear SVM) | 5,000 / 8,000 | 61.2% ± 0.5 | 0.604 | 3.1 min |
| Baseline, official 10 folds | 1,000 per fold / 8,000 | 27.5% ± 0.6 (SD over folds) | 0.253 | 3 min |
| BoVW: unlabelled vocabulary, k = 1000, official 10 folds | 1,000 per fold / 8,000 | 38.5% ± 0.7 (SD over folds) | 0.368 | 23 s |
| BoVW: labelled vocabulary, k = 1000, official 10 folds | 1,000 per fold / 8,000 | 38.8% ± 0.6 (SD over folds) | 0.376 | 6.6 min |
| Smoke test (`quick.yaml`): baseline | 1,000 / 1,000 | 28.6% ± 1.4 | 0.264 | 8 s |
| Smoke test (`quick.yaml`): BoVW, unlabelled, k = 100 | 1,000 / 1,000 | 34.2% ± 1.5 | 0.329 | 6 s |

Chance is 10%. Repeated runs gave identical accuracies, because everything is seeded. Wall times varied by up
to 2x with machine load. Outputs are in `results/` (see step 11 of the guide).

### Step 4: labelled vs unlabelled vocabulary, and the effect of vocabulary size

These runs come from `python scripts/run_experiments.py`: 12 runs in 12 min 43 s. All use the `full` protocol (train
5,000 / test 8,000) and a linear SVM whose C is tuned by 5-fold CV in every run. Both vocabularies are built
from exactly 100,000 descriptors with identical k-means settings.

| k (visual words) | 50 | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|
| Unlabelled vocabulary | 36.60% | 39.44% | 41.17% | 43.23% | 43.64% | 44.62% |
| Labelled vocabulary | 36.52% | 39.95% | 41.98% | 43.65% | 43.85% | 44.70% |
| Difference, labelled − unlabelled: test images (points) | −6 (−0.1) | +41 (+0.5) | +64 (+0.8) | +34 (+0.4) | +17 (+0.2) | +6 (+0.1) |
| Best C (unlabelled / labelled) | 0.01 / 0.01 | 0.01 / 0.001 | 1e-4 / 1e-4 | 1e-4 / 1e-4 | 1e-5 / 1e-5 | 1e-5 / 1e-5 |

Each accuracy has a binomial standard error of about ±0.55 points (8,000 test images).

![Test accuracy against vocabulary size](results/figures/accuracy_vs_k.png)

The two curves are drawn slightly left and right of each k so that their error bars do not overlap.

What the numbers show:

* **More visual words help, with diminishing returns.** Accuracy rises 8 points from k = 50 to 2000, but only
  1.0–1.4 points from 500 to 2000. Every BoVW run beats the raw-pixel baseline (29.5%) by 7–15 points.
* **The unlabelled vocabulary is practically as good as the labelled one.** At every k the two differ by at most
  64 of the 8,000 test images (0.8 points); at k = 50 and 2000 the difference is just 6 images. That is small
  next to the effect of k (8 points) and the gain over the baseline (7–15 points). Each vocabulary also fits its
  own descriptor sample about equally well: the k-means error per descriptor differs by about 1% at most
  (81,557 vs 82,333 at k = 500). So the vocabulary can be learned from unlabelled images with almost no loss,
  which is the point of the brief.
* **Labelled is slightly ahead at k = 100–2000 (by 6–64 images), but that is consistent with chance:** McNemar's
  test finds no significant difference at any k (next section).
* **Confusions (k = 2000, unlabelled; `results/figures/confusion_matrix_default_unlabeled_k2000_full_linear.png`):**
  * vehicles are mixed up with vehicles: truck → car 29.5%, truck → ship 22.2%, airplane → ship 19.5%;
  * animals are mixed up with animals: dog → monkey 24.1%, cat → deer 22.2%, cat → monkey 22.0%;
  * dog (16.2%) and cat (20.4%) are the hardest classes; car (70.0%) and ship (66.0%) are the easiest.

  A bag of words throws away the spatial layout, so classes with similar local textures get confused.

### Is the labelled-vs-unlabelled gap real? McNemar's test

`python scripts/compare_vocabularies.py` compares the two vocabularies image by image on the same 8,000 test
images. Its output is `results/tables/mcnemar_labeled_vs_unlabeled.csv`. For each k it counts the images that only
one of the two gets right:

| k (visual words) | 50 | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|
| Only the unlabelled vocabulary right (images) | 963 | 952 | 780 | 896 | 708 | 800 |
| Only the labelled vocabulary right (images) | 957 | 993 | 844 | 930 | 725 | 806 |
| Difference, labelled − unlabelled (points) | −0.1 | +0.5 | +0.8 | +0.4 | +0.2 | +0.1 |
| 95% interval for the true difference (points) | −1.1 to +1.0 | −0.6 to +1.6 | −0.2 to +1.8 | −0.6 to +1.5 | −0.7 to +1.1 | −0.9 to +1.1 |
| p-value (exact McNemar test) | 0.91 | 0.36 | 0.12 | 0.44 | 0.67 | 0.90 |
| p-value, Holm-corrected for the 6 tests | 1 | 1 | 0.71 | 1 | 1 | 1 |

Why this test? Both vocabularies are scored on the same images, so their results are paired. McNemar's test looks
only at the images where exactly one of the two is right (the first two rows). If the vocabularies were equally
good, each of those images would be a coin flip between them. The p-value is the chance of a split at least as
uneven as the one observed. Holm's correction accounts for testing six values of k at once. Details are in
`src/stl10_bovw/significance.py`.

What it shows:

* **No difference is significant**, not even before the correction: the smallest p-value is 0.12 (k = 200).
  Every 95% interval contains 0.
* **The two vocabularies do make different mistakes.** At every k they disagree on 1,433–1,945 test images
  (18–24%): one gets the image right, the other wrong. Those disagreements split almost evenly, so the overall
  accuracies come out nearly the same.
* **How large could a real difference be?** The intervals reach at most +1.8 points in favour of the labelled
  vocabulary (k = 200) and 1.1 points in favour of the unlabelled one (k = 50). If labelled images help at all,
  it is by less than about 2 points.
* **For the brief:** with this pipeline, building the vocabulary from unlabelled images costs no measurable
  accuracy.

### Official STL-10 protocol: 10 folds of 1,000 training images

STL-10's official protocol trains on each of its 10 predefined folds (1,000 labelled images, 100 per class) and
tests each time on all 8,000 test images. The result is the mean ± SD over the 10 folds. The runs come from
`python scripts/run_experiments.py --protocol folds`: 12 runs, 120 SVMs, 28 min 22 s here. The unlabelled
vocabulary is the same for every fold. The labelled one is rebuilt from each fold's 1,000 images (still 100,000
descriptors, 100 per image). The baseline under this protocol (`run_baseline.py --protocol folds`, 3 min) scores
**27.53% ± 0.55**.

| k (visual words) | 50 | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|
| Unlabelled vocabulary | 32.70% ± 0.74 | 34.59% ± 0.44 | 36.88% ± 1.18 | 37.86% ± 0.57 | 38.47% ± 0.66 | 38.41% ± 0.73 |
| Labelled vocabulary | 33.03% ± 0.91 | 35.02% ± 0.88 | 36.84% ± 0.97 | 38.60% ± 0.90 | 38.78% ± 0.59 | 38.84% ± 0.83 |
| Difference, labelled − unlabelled (points, mean ± SD) | +0.33 ± 1.33 | +0.43 ± 0.75 | −0.04 ± 1.33 | +0.74 ± 0.75 | +0.31 ± 0.53 | +0.43 ± 1.13 |
| Folds where labelled / unlabelled is ahead | 7 / 3 | 7 / 3 | 3 / 7 | 9 / 1 | 8 / 2 | 7 / 3 |
| Sign test p (Holm-corrected for the 6 tests) | 0.34 (1) | 0.34 (1) | 0.34 (1) | 0.021 (0.13) | 0.11 (0.55) | 0.34 (1) |

![Test accuracy against vocabulary size, official 10-fold protocol](results/figures/accuracy_vs_k_folds_linear.png)

What the numbers show:

* **Everything is 3.5–6 points lower than with 5,000 training images**, and the gap grows with k (for example
  38.4% vs 44.6% for the unlabelled vocabulary at k = 2000), because each SVM learns from a fifth of the labelled
  data. The best BoVW result is still 11 points above the baseline.
* **Accuracy levels off at k = 1000.** k = 2000 adds nothing (+0.06 labelled, −0.06 unlabelled), while with 5,000
  training images it still added about 1 point. More visual words mean more features, and those need more labelled
  images to train the classifier.
* **Same confusions as with 5,000 images, only stronger** (k = 1000, unlabelled, summed over the 10 folds:
  `results/figures/confusion_matrix_default_unlabeled_k1000_folds_linear.png`). Truck is predicted as car 30.2%
  and as ship 29.8% of the time, and is right only 22.9%. Dog → monkey is 27.8%. Dog (13.8%) and cat (17.7%) are
  still the hardest classes; car (63.6%) and ship (63.5%) the easiest.
* **The labelled vocabulary is slightly ahead on average** (+0.3 to +0.7 points at five of the six sizes, and in
  7–9 of 10 folds there). That is smaller than the fold-to-fold variation (SD 0.5–1.3 points) and **not
  significant**. The sign test asks whether one vocabulary wins more folds than coin flips would. 9 of 10 folds
  at k = 500 gives p = 0.021, but 0.13 after correcting for the six sizes tested.
* **Per-fold McNemar tests** (`python scripts/compare_vocabularies.py --protocol folds`): 4 of the 60 fold-level
  comparisons are significant after Holm correction, in both directions (three favour the labelled vocabulary,
  one the unlabelled). In three of the four, the two runs chose different values of C. For example, at k = 2000
  on fold 8 the unlabelled run picked C = 1e-4 over 1e-5 on a CV difference of 0.2 points. With 1,000 training
  images, single folds can swing by 2–3 points either way.
* **C-grid warnings can be ignored here.** With 1,000 training images, some folds picked a C at the edge of the
  grid: C = 1e-6 at large k (strong regularisation, since there are more features than training images), and
  C = 0.01 at k = 50. The four runs with the most edge folds or the largest CV gain at the edge were re-run with a
  wider grid (down to 1e-7, or up to 1). The means changed by −0.17 to 0.00 points, never upwards. The other edge
  cases had CV gains of at most 0.5 points in single folds.
* **For the brief:** the official protocol agrees with the full-data comparison. Any advantage of a labelled
  vocabulary is small (under 1 point on average) and not statistically significant. Building it from unlabelled
  images works as well.

### Reproducibility check (Step 7)

On 2026-12-15 the repository (commit b863a19) was cloned into a new folder outside OneDrive and run from
scratch with this README.
* **Environment:** a new venv was installed from `requirements.txt` and got the same versions. Only `urllib3`
  (a dependency of `requests`) was 2.8.1 instead of 2.8.0.
* **Cache:** the feature cache was empty (`STL10_CACHE_DIR` pointed to a new folder), so every SIFT descriptor and
  vocabulary was computed again. The dataset was only verified, not downloaded again.
* **Every step passed:**
  * the 59 tests;
  * data check and exploration;
  * both baselines and the quick smoke test;
  * the full and folds sweeps;
  * McNemar's test and the demo.
* **Time:** the guide's steps 5–12 took 26 min (full sweep 6.4 min, folds sweep 15.8 min). Creating the venv and
  installing took 3 min.
* **Result:** all 26 runs reproduced the committed results exactly: accuracy, confusion matrix, chosen C, CV scores
  and vocabulary.
  * Every file in `results/predictions/` came out byte-identical, so every test image got the same prediction.
  * The regenerated figures were byte-identical too.
  * The demo printed the same tables.

### Improved model (an extension beyond the brief)

**Why.** In the live demo, pictures from the internet were often misclassified, for example a kitten as a deer, a
German shepherd as a bird and a sika deer as a horse. The main model's per-class results on the 8,000 test images
explain this:
* Cats (20.4%) and dogs (16.2%) are its weakest classes.
* The true class is often close: it is among the three highest scores for 79.8% of the test images.
* Each image is described by only 121 grayscale patches. These hit about 104 of the 2,000 visual words, with no
  colour and no layout.

**How the upgrades were chosen.** By 5-fold cross-validation on the 5,000 training images only; no choice used the
test set. The vocabulary recipe (20,000 unlabelled images, 100,000 descriptors, k = 2000) and the linear SVM stay
the same. Each row adds one change to the row above:

| Change | Patches per image | Different words per image | CV accuracy |
|---|---|---|---|
| Main model (a 16 px patch every 8 px) | 121 | 104 | 43.10% |
| Denser grid: a patch every 4 px | 441 | 293 | 50.00% |
| + patches at 4 sizes: 12, 16, 24 and 32 px | 1,575 | 594 | 54.94% |
| + the image's colour histogram (8 × 8 × 8 RGB bins) | 1,575 | 594 | 56.28% |
| + 2 × 2 spatial pyramid | 1,575 | 594 | **60.36%** |

Tried but not kept: Hellinger normalisation (42.72% against 43.10%). The colour histogram alone, on the main
model's grid, gave 46.18%.

**Why each step helps:**
* **Denser grid (L12).** A histogram of 441 patches estimates an image's word frequencies better than one of 121.
* **Several patch sizes (L5, scale).** Small patches see fur and texture; large ones see whole parts, such as an eye
  with the nose.
* **Colour.** SIFT only sees the grayscale image. Without colour, green grass, blue sky and brown fur look alike.
* **Spatial pyramid (Lazebnik et al. 2006).** Word histograms of the whole image and of each of its 4 quarters.
  Plain BoVW ignores where in the image a word occurs.

**Test result.** The test set was used once, after all choices were made. The test accuracy (61.2%) is close to
the cross-validation estimate (60.4%), so the choices carried over to new images.

| Run | Test accuracy (± binomial SE) | Macro-F1 | CV accuracy | Chosen C |
|---|---|---|---|---|
| Main model (unlabelled vocabulary, k = 2000) | 44.6% ± 0.6 | 0.432 | 43.10% | 1e-5 |
| **Improved model** | **61.2% ± 0.5** | 0.604 | 60.36% | 1e-5 |

Per class (800 test images each):

| Class | airplane | bird | car | cat | deer | dog | horse | monkey | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Main model | 58.0% | 39.4% | 70.0% | 20.4% | 52.1% | 16.2% | 48.9% | 40.8% | 66.0% | 34.5% |
| Improved model | 78.0% | 53.5% | 78.2% | 45.4% | 59.2% | 26.9% | 74.0% | 53.6% | 77.0% | 66.2% |
| Gain (points) | +20.0 | +14.1 | +8.2 | +25.0 | +7.1 | +10.7 | +25.1 | +12.8 | +11.0 | +31.7 |

Every class gained, and cats more than doubled. Dogs (26.9%) and cats (45.4%) are still the hardest classes.

**Pictures from the internet.** The demo was tried on 15 downloaded photos (not in the repository): 13 cats (3 of
them wild cats), 1 sika deer and 1 German shepherd. The sample is small and mostly of the hardest class, so it shows
the direction, not a rate:

| | Main model | Improved model |
|---|---|---|
| True class has the highest score | 1 of 15 | 6 of 15 |
| True class among the 3 highest scores | 8 of 15 | 13 of 15 |

Of the three examples above, the kitten and the sika deer are now right. The German shepherd is still called a
bird, but dog is now a close second (0.38 against 0.30); the main model had it third.

**How to train and use it:**

```powershell
python scripts/train.py --config configs/improved.yaml
```

* **Outputs** go to `results/improved/`, with models and logs git-ignored, so the main results are never
  overwritten. The demo then uses this model; `--main` gives the main model.
* **The main method is unchanged.** `configs/default.yaml` still matches the brief: plain L1 BoVW, no pyramid, no
  colour.
* **Costs:**
  * **Disk:** the dense-SIFT cache takes 6.2 GB (1,575 patches × 128 bytes for 33,000 images). The saved model
    is enough for the demo, so the cache can be deleted after training.
  * **Memory:** the SVM fits run 6 at a time (`classifier.n_jobs`), because 24 parallel fits on 10,512 features
    ran out of the laptop's 24 GB of RAM.
  * **Time:** 3 min 06 s on this laptop, with the vocabulary already cached. Dense SIFT for all 33,000 images took
    47 s and the SVM tuning 63 s.
  * **The demo stays fast:** classifying one of your pictures takes about 14 ms, and 8 test images 64 ms.
* **Limits:** it is still a classical bag of words, with no deep learning (brief, line 38).

## Project structure

```
.
├── README.md                  this file: overview + Windows run guide
├── pyproject.toml             package metadata (pip install -e .)
├── requirements.txt           pinned, tested versions
├── configs/
│   ├── default.yaml           full experiment settings (the brief's main method)
│   ├── improved.yaml          improved model, an extension beyond the brief -> results/improved/
│   └── quick.yaml             smoke test (subsets, small k) -> results/quick/
├── src/stl10_bovw/
│   ├── config.py              YAML -> validated dataclasses, env vars, CLI overrides
│   ├── data.py                download (resumable), MD5, safe extraction, memmap loading, folds
│   ├── features.py            dense SIFT grid + chunked disk cache; baseline features
│   ├── vocabulary.py          fair descriptor sampling + MiniBatchKMeans vocabularies
│   ├── encoding.py            nearest-word assignment, BoVW histograms (+ optional pyramid, colour)
│   ├── classifier.py          SVM pipelines (linear / chi2 / chi2_approx), CV tuning of C
│   ├── evaluation.py          accuracy, per-class accuracy, macro-F1, confusion matrices, predictions
│   ├── significance.py        McNemar's test (+ Holm correction): labelled vs unlabelled, image by image
│   ├── plotting.py            sample grids, confusion matrix, accuracy-vs-k figures
│   ├── pipeline.py            end-to-end runs shared by all scripts and the smoke test
│   ├── demo.py                live demo: load a saved model, classify test images, demo figures
│   └── utils.py               logging, seeding, timing, hashing, JSON helpers
├── scripts/
│   ├── download_data.py       Step 1: download + verify STL-10
│   ├── explore_data.py        Step 1: 50-sample grid + class counts
│   ├── run_baseline.py        Step 2: tiny-image / colour-histogram baseline
│   ├── train.py               one full run: features -> vocab -> BoVW -> SVM -> eval
│   ├── run_experiments.py     Step 4: k sweep x {labelled, unlabelled}
│   ├── compare_vocabularies.py  Steps 4-5: is the labelled-vs-unlabelled gap significant? (McNemar)
│   └── demo.py                Step 7: live classroom demo (random test images + "under the hood" view)
├── tests/                     pytest on synthetic STL-10-format data (no download needed)
├── docs/problem_statement.md  3-line problem statement (draft)
├── data/                      default data folder (git-ignored; better: STL10_DATA_DIR)
└── results/                   figures/, tables/, metrics/, predictions/, improved/ (+ models/, logs/, quick/, demo/ git-ignored)
```

`pipeline.py`, `significance.py`, `compare_vocabularies.py` and the two `demo.py` files are additions to the
suggested layout.
`pipeline.py` holds the end-to-end run, so that `train.py`, `run_experiments.py`, `run_baseline.py` and the
smoke test all execute identical code. `tests/test_config.py` (configuration system), `tests/test_classifier.py`
(C search, χ² kernels), `tests/test_significance.py` (McNemar's test) and `tests/test_demo.py` (live demo) are
extra test files.

## Step-by-step: run training locally (Windows PowerShell)

All commands are for **Windows PowerShell 5.1** (no `&&`). Each block is one command.

### 1. Prerequisites

* **Python 3.12, 3.13 or 3.14** (tested with 3.14.7). Check what you have:

  ```powershell
  py -0p
  ```

  If none of these versions is listed, install one (then open a new terminal):

  ```powershell
  winget install --id Python.Python.3.12 -e --source winget
  ```

* **Git** (only needed for version control, not to run the code):

  ```powershell
  winget install --id Git.Git -e --source winget
  ```

* **Disk:** about 6 GB for the dataset (2.6 GB archive + 3.1 GB extracted; `--delete-archive` frees 2.6 GB)
  plus about 0.5 GB of feature caches. Put it **outside OneDrive** (step 5).
* **RAM:** 8 GB is enough. A run's main process peaks at 0.3–0.8 GB; each parallel worker adds about 150 MB.

### 2. Open PowerShell in the project folder

In File Explorer, right-click the project folder and choose **Open in Terminal**, or:

```powershell
Set-Location "$env:OneDrive\Desktop\Object recognition on STL-10 with a visual vocabulary"
```

The path contains spaces, so always keep the quotes.

### 3. Create and activate the virtual environment

```powershell
py -3.14 -m venv .venv
```

(Use `-3.12` or `-3.13` if that is the version you have.)

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell answers *"running scripts is disabled on this system"*, allow local scripts for your
user once, then run `Activate.ps1` again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The prompt now starts with `(.venv)`. Every later command assumes the venv is active. (Without
activating, replace `python` by `.\.venv\Scripts\python.exe`.)

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m pip install -e .
```

Check the installation (all 73 tests use small synthetic images, so no download is needed):

```powershell
python -m pytest -q
```

Expected: `73 passed` in under a minute (28 s on this project's laptop).

### 5. Download and verify the dataset (optionally outside OneDrive)

Keep the data out of OneDrive (it would try to upload ~6 GB). Set the data folder once for your user:

```powershell
setx STL10_DATA_DIR "$HOME\stl10_data"
```

`setx` only affects **new** terminals: close PowerShell, open it again in the project folder and
re-activate the venv (step 3). Then:

```powershell
python scripts/download_data.py
```

* Downloads `stl10_binary.tar.gz` (2.64 GB) from the official STL-10 site with a progress bar,
  checks its MD5, extracts only the 7 expected files and verifies byte sizes, labels and folds.
* **Interrupted?** Run the same command again: it resumes where it stopped. Once verified, re-running does nothing.
* **Time:** depends on your connection: about 45 min at 1 MB/s, 5 min at 10 MB/s (35 min here). The checksum and
  extraction then take about 15 s on an SSD. **Disk:** 2.6 GB + 3.1 GB; add `--delete-archive` to remove the
  archive afterwards. **RAM:** negligible (streamed).
* One-off different folder: `python scripts/download_data.py --data-dir "D:\stl10"` (also works for every other script).
* Already downloaded into `.\data`? Move the whole `data` folder to e.g. `$HOME\stl10_data` and set
  `STL10_DATA_DIR` as above; nothing needs to be re-downloaded.

### 6. Explore the data (Step 1)

```powershell
python scripts/explore_data.py
```

Saves `results/figures/samples_grid.png` (50 random labelled images with class names),
`results/figures/unlabeled_samples_grid.png` and `results/tables/class_distribution.csv`, and prints
the class counts. Takes a few seconds. Check that the images are upright and not mirrored. Then
edit `docs/problem_statement.md`.

### 7. Run the baseline (Step 2)

```powershell
python scripts/run_baseline.py
```

32x32 grayscale pixels + standardised linear SVM (C tuned by 5-fold CV on the 5,000 training images, then
tested once on the 8,000 test images).

* **Measured:** 29.5% test accuracy in 1–2.5 min (C search 55 s – 2 min 20 s depending on machine load,
  best C = 1e-4); peak RAM
  0.8 GB in the main process plus about 150 MB per worker.
* Almost all of the time goes into the C search: on 1,024 raw-pixel dimensions the larger C values (0.001, 0.01)
  need many solver iterations. On a 4-core laptop, expect roughly 5–10 min (estimate).
* **Lighter:** `python scripts/run_baseline.py --set "classifier.c_grid=[0.00001,0.0001,0.001]"`, or add
  `--n-jobs 4` to save RAM.
* Colour-histogram variant: `python scripts/run_baseline.py --features color_hist`.

### 8. Run the quick smoke test

```powershell
python scripts/train.py --config configs/quick.yaml
```

Same pipeline on 1,000 training / 1,000 test images with a 100-word vocabulary; results go to
`results/quick/`. The **first** run also extracts dense SIFT for all 13,000 labelled images and
2,000 unlabelled ones and caches it (every later run reuses the cache).

* **Measured:** the first run took 7 s. Dense SIFT for 15,000 images took 2.4 s with 24 workers; single-threaded
  it is about 1 ms per image, so expect under a minute anywhere. The cache is 222 MB. Later runs take about 6 s.
  Peak RAM 0.3 GB + workers.
* **Expected output:** about 34% accuracy (the baseline on the same 1,000/1,000 subset: about 29%). Anything near
  10% means something is broken (see Troubleshooting).
* Quick baseline: `python scripts/run_baseline.py --config configs/quick.yaml`.
* Quick version of the Step 4 sweep (6 small runs, about 10 s):
  `python scripts/run_experiments.py --config configs/quick.yaml`.

### 9. Run the full training (default config, unlabelled vocabulary)

```powershell
python scripts/train.py
```

Unlabelled vocabulary with k = 500 words built from 100,000 descriptors of 20,000 unlabelled images,
trained on all 5,000 labelled images, tested on all 8,000 test images.

* **Measured:** about 25 s on the first run: dense SIFT of 18,000 more unlabelled images 3 s, k-means 2 s,
  encoding 2 s, C search (5 values x 5 folds) 13 s. Peak RAM 0.35 GB in the main process. Features
  and vocabulary are cached, so a rerun takes 18–45 s, depending on machine load.
* **Result:** 43.2% test accuracy (macro-F1 0.42) against 29.5% for the baseline. The hardest classes are dog
  (18%) and cat (22%); the easiest are car, ship and airplane (60–65%).
* **Lighter:** `--n-jobs 4`, or a smaller vocabulary (`--k 200`).

Other single runs, for example:

```powershell
python scripts/train.py --vocab-source labeled --k 1000
```

```powershell
python scripts/train.py --kernel chi2_approx
```

The second SVM option, a χ² kernel, works on the unstandardised histograms and searches `classifier.c_grid_chi2`
instead of `c_grid`. `chi2` is the exact kernel (precomputed; its memory grows with the square of the number of
training images: 5,000² × 8 bytes = 0.2 GB). `chi2_approx` is the fast explicit-feature-map version.
On the quick subset (k = 100) both beat the linear SVM: chi2 37.0%, chi2_approx 38.1%, linear 34.2%.
On the full data, `python scripts/train.py --kernel chi2_approx` (k = 500) reached 44.2% against 43.2% for the
linear SVM. It was measured in the Step 7 check, and its files are not among the committed results.

### 10. Labelled vs unlabelled comparison and the vocabulary-size sweep (Step 4)

```powershell
python scripts/run_experiments.py
```

Runs k = 50, 100, 200, 500, 1000, 2000 for both vocabulary sources (12 runs) and writes
`results/tables/vocab_size_results.csv` and `results/figures/accuracy_vs_k.png` (plus a confusion matrix per run).

* **Time (measured here, 24 threads):** **the whole sweep took 12 min 43 s** (a re-run with every vocabulary
  already cached took 6 min 46 s). Per run, first time: 9–15 s for k = 50–100,
  24 s for k = 200, 38–52 s for k = 500, 93–95 s for k = 1000, and 2.7–3.3 min for k = 2000. Four unlabelled
  vocabularies (k = 50, 100, 500, 2000) were reused from earlier runs; building them adds roughly half a minute
  (k = 2000 alone took 29 s). On a 4-core laptop expect roughly 1–1.5 h (estimate: the C search, which dominates,
  runs 25 fits in parallel).
* **RAM:** peak 0.6 GB in the main process for k = 2000, plus about 150 MB per worker.
* **Disk:** about 15 MB more (measured: `results/` 7 MB including the models, plus a few MB of cached vocabularies).
* **Lighter:** `--k-list 50 100 200 500` (skips the two slowest vocabularies), or fewer C values (see below).
* Three runs log a WARNING that the best C (0.01) is at the top of the grid: unlabelled k = 50 and 100, and
  labelled k = 50. All three were re-run with C = 0.1 and 1 added: CV accuracy stayed level (within 0.1 points),
  so the warning can be ignored here.

Features and vocabularies are cached, so if it is interrupted just start it again with
`--skip-existing` to continue where it stopped:

```powershell
python scripts/run_experiments.py --skip-existing
```

The official 10-fold protocol (mean +/- std over the predefined folds; the labelled vocabulary is
rebuilt from each fold's 1,000 images):

```powershell
python scripts/run_experiments.py --protocol folds
```

That trains 10 SVMs per run instead of 1, each on 1,000 images, and the labelled source builds 10 vocabularies.

* **Measured:** the whole folds sweep took **28 min 22 s** here, plus 3 min for the folds baseline
  (`python scripts/run_baseline.py --protocol folds`). The labelled runs dominate because each builds 10
  vocabularies: 12.5 min for k = 2000 and 6.6 min for k = 1000. The unlabelled runs took 12–74 s each. On a 4-core
  laptop expect roughly 1–2 h (estimate).
* Accuracies are lower than with `full` because each SVM sees only 1,000 training images.

**Is the labelled-vs-unlabelled difference significant?** After the sweep, run McNemar's test. It compares the
two vocabularies image by image at every k, from the predictions each run saves in `results/predictions/`:

```powershell
python scripts/compare_vocabularies.py
```

It needs only the `results/` folder (no dataset, no training) and takes a few seconds. It writes
`results/tables/mcnemar_labeled_vs_unlabeled.csv`. Add `--protocol folds` after a folds sweep: one test per fold,
plus a per-k summary with a sign test over the folds. Or add `--config configs/quick.yaml` for the quick runs. Runs made with an older version of this code have no
predictions file; the script names them, and they need to be re-run first.

### 11. Where to find the results

| What | Where |
|---|---|
| Accuracy of both vocabularies, every k (one row per run) | `results/tables/vocab_size_results.csv` |
| Effect of vocabulary size (labelled vs unlabelled curves, baseline line) | `results/figures/accuracy_vs_k.png` |
| Confusion matrix of each run (figure, raw CSV, row-normalised CSV) | `results/figures/confusion_matrix_<run>.png`, `results/tables/confusion_matrix_<run>*.csv` |
| All metrics + full config + library versions + timestamp | `results/metrics/<run>.json` |
| Predicted class of every test image (one column per split) | `results/predictions/<run>.csv` |
| McNemar's test, labelled vs unlabelled at every k | `results/tables/mcnemar_labeled_vs_unlabeled.csv` |
| Official 10-fold protocol: same files with `folds` in the name | e.g. `results/figures/accuracy_vs_k_folds_linear.png`, `results/tables/mcnemar_labeled_vs_unlabeled_folds_linear.csv` (+ `_summary.csv`) |
| Baseline results | `results/tables/baseline_results.csv`, `results/metrics/default_baseline_*.json` |
| Trained vocabularies + SVMs (git-ignored) | `results/models/<run>.joblib` |
| Logs (git-ignored) | `results/logs/` |

Run names look like `default_unlabeled_k500_full_linear` (experiment, source, k, protocol, kernel).
Smoke-test outputs live under `results/quick/` and the improved model's under `results/improved/`, with the
same layout.

### 12. Live classroom demo (Step 7)

Nothing is trained in class. The demo loads a saved model and classifies random **test** images, which were never
used to build the vocabulary or to train the SVM. It needs the saved model and the two test files (`test_X.bin`,
`test_y.bin`), not the 2.8 GB unlabelled file.
* **Which model:** the improved model (see *Improved model* above) once
  `python scripts/train.py --config configs/improved.yaml` has saved it. Otherwise the brief's main model from
  steps 9–10 (unlabelled vocabulary, k = 2000).
* `--main` always picks the main model, and so does any of `--vocab-source`, `--k` or `--protocol`.
* The console's first lines say which model is running.

```powershell
$env:STL10_DATA_DIR = "$HOME\stl10_data"
```

```powershell
python scripts/demo.py
```

A window opens with 8 random test images. Each one shows the verdict (✓ Correct or ✗ Misclassified), the true and
predicted class, and the image's BoVW histogram. **Click an image** to see how the model sees it:
* the dense SIFT grid (L5);
* one patch and its 128-number descriptor;
* the BoVW histogram that is the SVM's input (L12). The improved model's SVM also gets the same histogram for each
  quarter of the image, and the colour histogram;
* the ten SVM scores, of which the highest wins (L11).

**Press N** (or the button) for new random images, and **Q** to close a window.

**Your own pictures.** Press **U** (or the button *Open your pictures…*) and choose up to 10 pictures on this
computer: JPG, PNG, BMP, WebP, TIFF or GIF. Each one goes through exactly the same steps as a test image: dense
SIFT, nearest visual words, BoVW histogram, and the same saved SVM. Click a card to see how the model sees it.
* **Each picture is shrunk first.** The model only knows 96 × 96 images, the size of STL-10. So the demo cuts the
  centre square out of the picture and shrinks it to 96 × 96, and each patch then covers the same share of the
  picture as in training. The card shows exactly this small image. Pictures where the object fills the middle
  work best.
* **✓ or ✗ needs the true class, and only you know it.** Put the class in the file name, for example `cat_1.jpg`
  or `my dog.png`. Otherwise the card says "? True class not given" and shows only the prediction.
* **The model knows only the 10 STL-10 classes.** A picture of anything else, such as a person or a chair, still
  gets the class with the highest score.
* **Checked with the real main model:**
  * test image #3709 saved as a PNG file scored ship +0.437 and airplane +0.248, exactly as in the random demo;
  * a grayscale copy of test image #2855 scored exactly like the colour image, because SIFT only uses the
    grayscale image. The improved model also uses colour, so for it a grayscale copy scores differently.
  The unit tests check that a lossless copy of a test image gets the test image's histogram and prediction.
* **Files OpenCV cannot read:** iPhone photos (HEIC) and AVIF files must be saved as JPG first. The demo names
  such files and says why, instead of failing.
* In the figures, a file name with Arabic letters is shown as "image 1", "image 2", ..., because matplotlib cannot
  join Arabic letters. The console prints the real names.

| Option | Effect |
|---|---|
| `--n 5` | 5 images instead of 8 (1 to 10) |
| `--seed 7` | the same images every time. Each draw prints its seed, so any draw can be repeated. |
| `--indices 4 130 7999` | chosen test images (0-based test-set indices) |
| `--images cat_1.jpg D:\photos` | your own pictures instead of test images: files, or folders of pictures. With `--no-window` it also saves every picture's "under the hood" view. |
| `--explain 130` | only the "under the hood" view of test image 130 |
| `--vocab-source labeled` | the model with the labelled vocabulary. With the same `--seed` it sees the same images. |
| `--main` | the brief's main model, even when the improved model is trained |
| `--k 500`, `--protocol folds --split fold3` | another saved model of the main method (default: unlabelled vocabulary, k = 2000, full protocol) |
| `--no-window`, `--save` | save PNGs to `results/demo/` instead of, or as well as, opening a window |

* **Measured:**
  * 2.7 s from the command to the figure, mostly Python imports.
  * About 0.25 s for each new draw: classifying 8 images takes about 10 ms, and drawing takes the rest.
  * About 0.05 s to read, shrink and classify one of your own pictures, even a 12-megapixel JPEG.
* **Proof that it is the real model:**
  * For every draw, the console prints the true class, the predicted class and the three highest SVM scores.
  * It compares every live prediction with the one the evaluation run saved, for example "Same prediction as the
    saved evaluation for 8 of 8 images".
  * Classifying all 8,000 test images this way gave 44.62% (unlabelled vocabulary) and 44.70% (labelled). Both
    match the saved predictions for all 8,000 images.
* **Explaining a mistake:** for a wrong prediction the table says where the true class ranked, for example "true
  class ranked 2nd". The "under the hood" view shows all ten scores.
* **No saved model yet?** The script prints the `train.py` command that makes one, and lists the models it can use.

### Making a run lighter (slow laptop or little RAM)

| Knob | Effect | Example |
|---|---|---|
| fewer workers | less RAM (each worker holds ~150 MB) | `--n-jobs 2` |
| fewer unlabelled images | faster first feature extraction, smaller cache | `--set vocabulary.n_unlabeled_images=10000` |
| fewer k-means descriptors (applies to both sources) | faster k-means, less RAM | `--set vocabulary.n_descriptors=50000` |
| smaller / fewer vocabularies | faster k-means, encoding and SVM | `--k 200` or `--k-list 50 100 200 500` |
| fewer C values / CV folds | faster SVM tuning (the C search is the slowest part of every run) | `--set "classifier.c_grid=[0.00001,0.0001,0.001]"`, `--set classifier.cv_folds=3` |

Any value in the YAML files can be overridden with `--set section.key=value` (quote it when the value contains
commas or brackets). The effective configuration is saved in each run's `results/metrics/<run>.json`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip` tries to **build numpy/opencv from source** or fails with a compiler error | Your Python is too new/old for the pinned wheels. Use Python 3.12-3.14 (`py -0p`), delete `.venv` and recreate it with `py -3.12 -m venv .venv`. |
| `ImportError: DLL load failed` for `cv2` | Use the pinned `opencv-python` (not `opencv-contrib-python` at the same time): `python -m pip uninstall -y opencv-contrib-python opencv-python`, then reinstall from `requirements.txt`. |
| *"running scripts is disabled on this system"* when activating | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or skip activation and call `.\.venv\Scripts\python.exe` directly. |
| `ModuleNotFoundError: No module named 'stl10_bovw'` | Activate the venv and run `python -m pip install -e .` (the scripts also fall back to `src/`). |
| **`Dataset not found`** | Run `python scripts/download_data.py`, or point `STL10_DATA_DIR` / `--data-dir` to the folder that contains `raw\stl10_binary`. Check the value with `$env:STL10_DATA_DIR`. A terminal opened before `setx` (or inside another app that was already running) keeps the old value: open a new one, or set it for this session with `$env:STL10_DATA_DIR = "$HOME\stl10_data"`. |
| Download stops / `MD5 mismatch` | Re-run the download script (it resumes). On MD5 mismatch delete `<data_dir>\raw\stl10_binary.tar.gz` and run it again. |
| **Out of memory** (`MemoryError`, laptop freezes) during k-means, encoding or SVM tuning | Use `--n-jobs 2`, lower `vocabulary.n_descriptors` (e.g. 50000) and/or `vocabulary.n_unlabeled_images`, and avoid k > 1000 on 8 GB machines. Close browsers. |
| **OneDrive**: `PermissionError` / *file in use* while writing results, or the PC slows down while syncing | Keep data and caches outside OneDrive (`STL10_DATA_DIR`). Pause OneDrive syncing during long runs (OneDrive icon -> Pause syncing). If `.venv` sync causes trouble, create the venv outside OneDrive (e.g. `py -3.14 -m venv "$HOME\venvs\stl10"`) and activate that one instead. |
| Path too long errors | Windows long paths are usually enabled; otherwise run once as administrator: `New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`, or move the project to a shorter path such as `C:\cv087`. |
| Worker crash (`BrokenProcessPool`, `TerminatedWorkerError`) | Usually out of memory in a worker: lower `--n-jobs`. |
| Results look wrong (near 10% = chance) | Run `python -m pytest -q`; check `results/figures/samples_grid.png` (images upright?). The tests cover the image transpose, the 1..10 -> 0..9 label shift and histogram normalisation. |
| The demo says *Cannot open a window* | This Python was installed without Tcl/Tk, an option of the python.org installer. The demo then saves PNGs to `results/demo/` instead. To get the window, run the installer again (Modify) and tick "tcl/tk and IDLE". |
| First run is slow, later runs fast | Expected: dense SIFT descriptors and vocabularies are cached under `<data_dir>\cache`. Delete that folder to free disk space (it is rebuilt when needed). |

## Design notes (why each step is done this way)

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
  implemented but off by default.
* **C by cross-validation (L11).** The soft-margin C trades margin width against training errors and is
  chosen by stratified 5-fold CV on the training images only. Standardisation sits inside the sklearn
  `Pipeline`, so it is re-fitted on each CV split. The test set is used once, for the final score.
  The best C depends strongly on the vocabulary size. Measured: CV accuracy levels off from C ≈ 0.01 for
  k = 50–100, the best C is 1e-4 for k = 500 and 1e-5 for k = 2000. More visual words mean more weights to fit,
  so stronger regularisation pays off. That is why the grid spans 1e-6 to 0.1, and why C must be re-tuned
  for every k rather than fixed once.
* **Reproducibility.** Every random step has an explicit seed; each run saves its full configuration,
  library versions and timestamp in `results/metrics/<run>.json`.

## Version control

The repository already has its first commit (`git log`). The usual cycle after a change:

```powershell
git add -A
```

```powershell
git commit -m "Step 4: vocabulary-size sweep results"
```

On a new machine without the repository, `git init`, `git add -A` and `git commit` create the first commit;
git asks once for `git config user.name` / `user.email`.

`.gitignore` excludes the data, caches, `.venv`, trained models, logs, smoke-test outputs, demo PNGs and the
course PDFs (lecture material should not be redistributed through a public repository).
