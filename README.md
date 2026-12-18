<div align="center">

# Object Recognition on STL-10 with a Visual Vocabulary

**Classical computer vision, no deep learning: dense SIFT → a k-means visual vocabulary learned from *unlabelled*
images → bag-of-visual-words histograms → linear SVM.**

[![Tests](https://github.com/abdalmalik/CV-087-STL10-Object-Recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/abdalmalik/CV-087-STL10-Object-Recognition/actions/workflows/tests.yml)
[![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![OpenCV SIFT](https://img.shields.io/badge/OpenCV-SIFT-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-k--means%20%C2%B7%20SVM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
![Deep learning: none](https://img.shields.io/badge/deep%20learning-none-555555)

*COM404 Computer Vision · Project CV-087 · Al-Farabi University*

[Overview](#overview) · [Results](#results) · [How it works](#how-it-works) · [Installation](#installation) ·
[Usage](#usage) · [Live demo](#live-demo) · [Documentation](#documentation)

</div>

<p align="center">
  <img src="docs/images/demo_random_test_images.png" width="920"
       alt="The live demo on eight random STL-10 test images, each with its verdict, true and predicted class and the three most likely classes with their probabilities; five of the eight are correct">
</p>
<p align="center"><sub>The live demo on 8 random test images that the model never saw in training (<code>--seed 7</code>), each
with the model's three most likely classes: 5 of 8 are correct on this draw, and 68.3% of all 8,000 test images.</sub></p>

## Overview

[STL-10](https://cs.stanford.edu/~acoates/stl10/) has 96 × 96 colour images of 10 classes: airplane, bird, car, cat,
deer, dog, horse, monkey, ship and truck. It has only **500 labelled training images per class** but
**100,000 unlabelled images**. This project asks whether the *visual vocabulary* of a bag-of-visual-words classifier
can be learned from the unlabelled images, so that the scarce labels are needed only to train the classifier.

**Answer: yes.**
* **No loss from unlabelled images.** A vocabulary learned from them is as good as one learned from the labelled
  training images. At every vocabulary size the two differ by at most 0.8 percentage points, and McNemar's test finds
  no significant difference (smallest p = 0.12).
* **Main model:** 44.6% test accuracy, against 29.5% for a raw-pixel baseline (chance is 10%).
* **Improved models (extensions beyond the brief, still a bag of visual words):**
  * **v1: 61.2%**, with denser multi-scale SIFT, a colour histogram and a 2 × 2 spatial pyramid;
  * **v2: 68.3%**, where each patch also votes for its 5 nearest visual words (max pooling), and mirror images are
    used in training and testing. It also gives calibrated class probabilities.
* **Every number is checked:** `scripts/evaluate_models.py` recomputes accuracy, precision, recall, F1, 95% intervals
  and McNemar's tests from the per-image predictions that each run saved.

### Objectives

The course brief asks for:

1. **A visual vocabulary from unlabelled data:** dense SIFT descriptors, clustered with k-means on unlabelled images.
2. **Classification** with bag-of-visual-words (BoVW) histograms and an SVM.
3. **A comparison** of a vocabulary built from labelled images with one built from unlabelled images.
4. **Reported results:** the accuracy of both vocabularies, the effect of vocabulary size and the confusion matrix,
   against a simple baseline.

Two rules apply throughout:
* **Classical computer vision only:** no deep-learning frameworks and no pretrained CNN features.
* **The test set stays out of training:** it is never used to build a vocabulary, tune a parameter or select a model.

### Key features

* **Dense SIFT** on a regular grid of 121 patches per image (OpenCV), with a lossless `uint8` disk cache keyed by a
  hash of every feature parameter.
* **A fair vocabulary comparison:** k-means (MiniBatchKMeans, k-means++) runs on exactly 100,000 descriptors from
  either source, with identical settings, so only the source of the images differs.
* **BoVW encoding** with L1 normalisation. Optional: a 2 × 2 spatial pyramid, Hellinger mapping, a colour histogram,
  soft votes for the nearest visual words and max pooling.
* **SVM classifiers:** a linear SVM, plus exact and approximate χ² kernels. The soft-margin C is chosen by stratified
  5-fold cross-validation on the training images only. Optional: mirror images in training and testing (mirrored
  SIFT descriptors are computed by reordering the 128 numbers, not by running SIFT again), and class probabilities
  calibrated on the cross-validation scores.
* **Both evaluation protocols:** training on all 5,000 labelled images, and STL-10's official 10 folds of 1,000
  images (mean ± SD).
* **Statistical testing:** an exact McNemar test with Holm correction compares the two vocabularies image by image,
  and a sign test compares them across folds.
* **An evaluation report** (`scripts/evaluate_models.py`) compares all models on the same 8,000 test images:
  accuracy with 95% intervals, macro precision, recall and F1, top-3 accuracy, per-class results, the confusion
  matrix, calibration, and McNemar's test between consecutive models.
* **A live classroom demo** classifies random test images or your own photos, shows the three most likely classes,
  and explains each prediction: which image regions and which visual words spoke for the class (exact for a linear
  SVM), and each step "under the hood".
* **Reproducible:** every random step is seeded, and each run saves its full configuration and library versions. A
  fresh clone reproduced all 26 committed runs exactly.
* **Tested:** 116 unit tests run on synthetic STL-10-format data, with no download needed. GitHub Actions runs them on
  Python 3.12, 3.13 and 3.14.
* **Laptop-friendly:**
  * memory-mapped loading of the 2.8 GB unlabelled file;
  * a resumable, MD5-checked download;
  * a step-by-step Windows guide.

## Results

All numbers are measured on the STL-10 test set (8,000 images, 800 per class), with the SVM trained on all 5,000
labelled training images. ± is one binomial standard error.

| Model | Vocabulary built from | Test accuracy | Macro-F1 |
|---|---|:---:|:---:|
| Baseline: 32 × 32 grayscale pixels + linear SVM | none | 29.5% ± 0.5 | 0.274 |
| BoVW + linear SVM, k = 2,000 | labelled training images | 44.7% ± 0.6 | 0.432 |
| **BoVW + linear SVM, k = 2,000 (main method)** | **unlabelled images** | **44.6% ± 0.6** | **0.432** |
| Improved model v1 (extension): denser multi-scale SIFT + colour + 2 × 2 pyramid | unlabelled images | 61.2% ± 0.5 | 0.604 |
| **Improved model v2 (extension): v1 + soft votes, max pooling, mirror images** | **unlabelled images** | **68.3% ± 0.5** | **0.679** |

<p align="center">
  <img src="results/evaluation/figures/model_comparison.png" width="720"
       alt="Test accuracy with 95% confidence intervals: baseline 29.54%, main model 44.62%, improved v1 61.21%, improved v2 68.26%; chance is 10%">
</p>

Each step up is significant on the same 8,000 test images (McNemar's test): v2 gets 983 images right that v1 gets
wrong, and 419 the other way round (p = 1.6 × 10⁻⁵²). These numbers come from `python scripts/evaluate_models.py`,
which recomputes them from the saved predictions and writes `results/evaluation/report.html`.

### Labelled vs unlabelled vocabulary, and the effect of vocabulary size

<p align="center">
  <img src="results/figures/accuracy_vs_k.png" width="640"
       alt="Test accuracy against vocabulary size k from 50 to 2000: the labelled and unlabelled curves almost coincide, rising from about 36.5% to 44.7%, far above the 29.5% baseline">
</p>

* **More visual words help, with diminishing returns:** accuracy rises 8 points from k = 50 to k = 2,000, but only
  1.0–1.4 points from k = 500 to k = 2,000.
* **The two vocabularies are practically equal.** At any k, the numbers of test images they get right differ by at
  most 64 of 8,000 (0.8 points). McNemar's test finds no significant difference at any k: p ≥ 0.12, and p ≥ 0.71
  after Holm correction.
* **The official 10-fold protocol agrees.** Each fold trains on 1,000 images. At k = 1,000 the unlabelled vocabulary
  scores 38.5% ± 0.7 and the labelled one 38.8% ± 0.6, against 27.5% for the baseline. No difference is significant
  after correction.
* **For context:** Coates et al. (2011), who introduced STL-10, report 31.8% with raw pixels and 51.5% ± 1.7 with
  single-layer k-means features on the same folds. Their features add soft coding and spatial pooling, two
  ingredients that plain BoVW lacks. Improved model v2 adds both, but it was trained on all 5,000 labelled images,
  not on the 1,000-image folds, so its 68.3% cannot be compared with their 51.5%.

### Where the models go wrong

| Main model: 44.6% | Improved model v2: 68.3% |
|:---:|:---:|
| <img src="results/figures/confusion_matrix_default_unlabeled_k2000_full_linear.png" width="430" alt="Row-normalised confusion matrix of the main model"> | <img src="results/improved_v2/figures/confusion_matrix_improved_v2_unlabeled_k2000_full_linear.png" width="430" alt="Row-normalised confusion matrix of improved model v2"> |

* **The main model confuses similar classes:**
  * vehicles with vehicles: truck → car 29.5%, truck → ship 22.2%;
  * animals with animals: dog → monkey 24.1%, cat → deer 22.2%.
* **Why:** a bag of words ignores *where* in the image each visual word occurs, so classes with similar local
  textures get confused.
* **Improved model v2 still mixes up animals:** dog → horse 16.2%, dog → monkey 12.0%, dog → cat 11.9%. Of all its
  mistakes, 69% take one animal for another and 17% one vehicle for another; fur, legs and wheels look alike to SIFT.

### Improved models (extensions beyond the brief)

Every upgrade was chosen by cross-validation (CV) on the 5,000 training images only. The test set was used once per
model, at the end. The vocabulary (k = 2,000 words from unlabelled images) and the linear SVM stay the same.

| Change (each row adds one) | Patches per image | CV accuracy |
|---|:---:|:---:|
| Main model: 16 px patches every 8 px | 121 | 43.1% |
| Denser grid: a patch every 4 px | 441 | 50.0% |
| + patches at 4 sizes (12, 16, 24 and 32 px) | 1,575 | 54.9% |
| + the image's colour histogram (8 × 8 × 8 RGB bins) | 1,575 | 56.3% |
| + 2 × 2 spatial pyramid: **improved model v1** | 1,575 | **60.4%** |
| Scaling without centring, so the vectors stay sparse | 1,575 | 60.9% |
| + soft votes for the 5 nearest visual words, max pooling | 1,575 | 63.5% |
| + average the scores of each image and its mirror image | 1,575 | 65.7% |
| + mirror images in training: **improved model v2** | 1,575 | **66.6%** |

On the test set v1 reaches **61.2%** and v2 **68.3%**, both close to their CV estimates. Every class gains:

| Test accuracy (%) | airplane | bird | car | cat | deer | dog | horse | monkey | ship | truck |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Main model | 58.0 | 39.4 | 70.0 | 20.4 | 52.1 | 16.2 | 48.9 | 40.8 | 66.0 | 34.5 |
| Improved model v1 | 78.0 | 53.5 | 78.2 | 45.4 | 59.2 | 26.9 | 74.0 | 53.6 | 77.0 | 66.2 |
| Improved model v2 | **82.8** | **61.6** | **81.5** | **55.1** | **65.9** | **39.2** | **76.6** | **57.5** | **84.0** | **78.4** |

v2's class probabilities are calibrated: on the test set its mean confidence is 66.5% against 68.3% accuracy, and
the true class is among its 3 most likely classes for 89.9% of the images.

The method stays classical, and `configs/default.yaml` still runs the brief's plain method. Every table, the
statistical tests and the reproducibility check are in **[docs/RESULTS.md](docs/RESULTS.md)**.

## How it works

```mermaid
flowchart TB
    subgraph learn ["1. Learn the vocabulary once, from unlabelled images"]
        direction LR
        U["20,000 unlabelled<br/>images"] --> K["k-means on 100,000<br/>SIFT descriptors"] --> V[("Vocabulary<br/>k visual words")]
    end
    subgraph classify ["2. Classify an image"]
        direction LR
        I["Image → dense SIFT<br/>121 patches"] --> H["BoVW histogram<br/>nearest word per patch"] --> C["Linear SVM<br/>C by 5-fold CV"] --> P(["Class"])
    end
    learn -- "vocabulary" --> classify
```

| Step | What it does | Lecture |
|---|---|:---:|
| Dense SIFT | 16 × 16 px patches every 8 px on the grayscale image: 121 per image, each described by 128 gradient-orientation numbers | L5 |
| Visual vocabulary | k-means centres of 100,000 descriptors sampled from 20,000 unlabelled images (k = 50 to 2,000); each centre is a "visual word" | L12 |
| Bag of visual words | each patch votes for its nearest visual word; the normalised vote counts describe the image | L12 |
| Linear SVM | one-vs-rest linear SVM on standardised histograms; the soft-margin C is chosen by 5-fold cross-validation | L11 |

The comparison vocabulary is built the same way from the labelled training images: the same number of descriptors and
the same k-means settings. The reasons behind each choice (patch size in OpenCV, the cache, the C grid) are in
**[docs/DESIGN.md](docs/DESIGN.md)**.

## Installation

You need:
* **Python** 3.12, 3.13 or 3.14;
* **Disk:** about 6 GB for the dataset;
* **RAM:** 8 GB.

All results were produced on Windows 11. GitHub Actions also runs the unit tests on Linux.

**Windows (PowerShell)**

```powershell
git clone https://github.com/abdalmalik/CV-087-STL10-Object-Recognition.git
Set-Location CV-087-STL10-Object-Recognition
py -3.14 -m venv .venv                     # or -3.12 / -3.13
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q                        # 116 tests, no dataset needed
```

If PowerShell refuses to run `Activate.ps1`, see
[step 3 of the run guide](docs/GUIDE.md#3-create-and-activate-the-virtual-environment).

**macOS / Linux (bash)**

```bash
git clone https://github.com/abdalmalik/CV-087-STL10-Object-Recognition.git
cd CV-087-STL10-Object-Recognition
python3 -m venv .venv                      # python3 must be 3.12 or newer
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

**Download the dataset** (2.64 GB). The download resumes if interrupted, and the script checks the MD5 checksum and
verifies the extracted files. The data folder can live anywhere: point `STL10_DATA_DIR` at it, and keep it outside
synced folders such as OneDrive.

```powershell
$env:STL10_DATA_DIR = "$HOME\stl10_data"   # bash: export STL10_DATA_DIR="$HOME/stl10_data"
python scripts/download_data.py
```

## Usage

| Goal | Command | Time* |
|---|---|:---:|
| Explore the data (50 samples) | `python scripts/explore_data.py` | seconds |
| Raw-pixel baseline | `python scripts/run_baseline.py` | 1–2.5 min |
| Smoke test on a small subset | `python scripts/train.py --config configs/quick.yaml` | < 1 min |
| One run: unlabelled, k = 500 | `python scripts/train.py` | 20–45 s |
| One run: labelled, k = 2,000 | `python scripts/train.py --vocab-source labeled --k 2000` | 3 min |
| Sweep k = 50 … 2,000, both sources | `python scripts/run_experiments.py` | 13 min |
| Same sweep, official 10 folds | `python scripts/run_experiments.py --protocol folds` | 28 min |
| McNemar's test | `python scripts/compare_vocabularies.py` | seconds |
| Improved model v1 (6.2 GB cache) | `python scripts/train.py --config configs/improved.yaml` | 3 min |
| Improved model v2 (same cache) | `python scripts/train.py --config configs/improved_v2.yaml` | 12 min |
| Evaluation report of all models | `python scripts/evaluate_models.py` | seconds |
| Live demo | `python scripts/demo.py` | 3 s to open |

\* Measured on an Intel i7-13700HX with 24 threads. A 4-core laptop is several times slower; the
[run guide](docs/GUIDE.md) gives the details and ways to make runs lighter.

Notes:
* **Results:** every run writes its metrics, confusion matrix, per-image predictions and figures to `results/`.
* **Overrides:** any setting can be changed from the command line, for example
  `--set vocabulary.n_descriptors=50000` or `--n-jobs 4`.

## Live demo

### How to run the CV-087 live demo

> [!IMPORTANT]
> Open PowerShell in the project folder. Steps 1 and 2 are needed **once** per computer, step 3 **every time**.
>
> **1. Install (once).** Follow [Installation](#installation), including the dataset download.
>
> **2. Train a model (once).** Trained models are not stored on GitHub. This takes 3–4 minutes on the laptop used
> here, and longer on a slower one.
>
> ```powershell
> $env:STL10_DATA_DIR = "$HOME\stl10_data"   # the folder you downloaded the dataset to
> .\.venv\Scripts\python.exe scripts\train.py --k 2000
> ```
>
> **3. Run the demo (every time).** The window *CV-087 live demo* opens after a few seconds.
>
> ```powershell
> $env:STL10_DATA_DIR = "$HOME\stl10_data"
> .\.venv\Scripts\python.exe scripts\demo.py
> ```

* **For the more accurate model in the pictures below** (68.3% instead of 44.6%), run the two *Improved model*
  commands from [Usage](#usage) in step 2. The demo then picks it automatically.
* **On macOS or Linux**, use `export STL10_DATA_DIR="$HOME/stl10_data"` and `.venv/bin/python scripts/demo.py`.
  The window has only been tested on Windows 11.

### What the demo shows

`python scripts/demo.py` loads a saved model; nothing is trained in class. It uses the newest trained improved model
(v2, else v1), and the brief's main model otherwise; `--main` always picks the main model.

A window opens with 8 random **test** images, each with its verdict, true and predicted class and the three most
likely classes (probabilities for v2, SVM scores for the other models).
* **Click an image** to see **why** the model chose its class (below): which regions of the image raised or lowered
  the score of the predicted class and of the true (or second-best) class, all class probabilities, and the visual
  words that spoke most for the class, each next to training patches of the same word. The split is exact, because
  a linear SVM's score is a sum over visual words.
* **H** (or the button) switches to **how** the model sees the image: the dense SIFT grid, one patch and its
  descriptor, the word histogram and the ten class scores. **W** switches back.
* **N** draws new images.
* **U** opens your own pictures: JPG, PNG, BMP, WebP, TIFF or GIF. To get ✓ or ✗, put the class in the file name,
  for example `cat_1.jpg`.
* **Q** closes the window.

<p align="center">
  <img src="docs/images/demo_under_the_hood.png" width="920"
       alt="How the model sees test image 6203, a horse: the dense SIFT grid, one patch and its 128-number descriptor, the visual-word histogram with its three most frequent words, and the ten class probabilities, with horse at 78%">
</p>

<p align="center">
  <img src="docs/images/demo_why.png" width="920"
       alt="Why the model says horse for the same test image: red evidence on the horse's legs for horse, mostly blue evidence for monkey, horse at 78% probability, and the five visual words that spoke most for horse with matching training patches">
</p>

Useful options:
* `--seed 7` repeats a draw;
* `--images D:\photos` classifies a folder of your own pictures;
* `--explain 6203` shows only test image 6203's two views, the ones above;
* `--no-window --save` writes PNGs to `results/demo/` instead of opening a window.

All options are listed in [the run guide](docs/GUIDE.md#12-live-classroom-demo-step-7).

## Project structure

```
CV-087-STL10-Object-Recognition/
├── configs/             YAML settings: default (the brief), improved, improved_v2, quick
├── src/stl10_bovw/      the library: features, vocabulary, BoVW, SVM, demo
├── scripts/             command-line entry points (train, sweep, demo, ...)
├── tests/               116 unit tests on synthetic STL-10-format data
├── results/             figures, tables, metrics and predictions of every run
├── docs/                run guide, detailed results, design notes, images
├── data/                default data folder (git-ignored)
├── .github/workflows/   CI: the unit tests on Python 3.12, 3.13 and 3.14
├── CV-087_Report.pdf    the project report (3 pages)
├── pyproject.toml       package metadata (pip install -e .)
├── requirements.txt     pinned, tested versions
└── LICENSE              MIT
```

<details>
<summary><b>What each module does</b></summary>

| Module (`src/stl10_bovw/`) | Role |
|---|---|
| `config.py` | YAML → validated dataclasses; environment variables and command-line overrides |
| `data.py` | resumable download, MD5 check, safe extraction, memory-mapped loading, the 10 folds |
| `features.py` | dense SIFT grid with a chunked disk cache; baseline features |
| `vocabulary.py` | fair descriptor sampling and MiniBatchKMeans vocabularies |
| `encoding.py` | nearest-word or soft assignment, sum or max pooling, BoVW vectors with optional pyramid and colour |
| `classifier.py` | SVM pipelines (linear, χ², approximate χ²), cross-validated choice of C, mirror images, calibrated probabilities |
| `evaluation.py` | accuracy, precision, recall, F1, top-k accuracy, calibration, confusion matrices, saved predictions and scores |
| `explain.py` | exact split of a linear SVM's score over patches and visual words; training patches of each word |
| `report.py` | the evaluation report: every saved model recomputed, compared and tested |
| `significance.py` | McNemar's test with Holm correction; sign test across folds |
| `plotting.py` | sample grids, confusion matrices, accuracy-vs-k figures |
| `pipeline.py` | the end-to-end runs that every script and the smoke test share |
| `demo.py` | the live demo: classify, explain, and draw the figures |
| `utils.py` | logging, seeding, timing, hashing, JSON helpers |

</details>

## Tech stack

| Library | Used for |
|---|---|
| [OpenCV](https://opencv.org/) | SIFT descriptors on the dense grid; reading your own pictures |
| [scikit-learn](https://scikit-learn.org/) | MiniBatchKMeans, LinearSVC, χ² kernels, StandardScaler, cross-validation, metrics |
| [NumPy](https://numpy.org/) | arrays, memory-mapped dataset files, histograms |
| [SciPy](https://scipy.org/) | the exact binomial test behind McNemar's test |
| [pandas](https://pandas.pydata.org/) | results tables (CSV) |
| [Matplotlib](https://matplotlib.org/) | figures and the interactive demo window |
| [joblib](https://joblib.readthedocs.io/) | parallel feature extraction and SVM tuning; saved models |
| [PyYAML](https://pyyaml.org/), [tqdm](https://tqdm.github.io/), [requests](https://requests.readthedocs.io/) | configuration files, progress bars, the dataset download |
| [pytest](https://pytest.org/), GitHub Actions | unit tests and continuous integration |

## Documentation

| Document | Contents |
|---|---|
| [Project report (PDF)](CV-087_Report.pdf) | The three-page report: problem, method, results, error analysis and the improved models |
| [Run guide](docs/GUIDE.md) | Step-by-step Windows PowerShell guide: install, download, every experiment, the demo, troubleshooting |
| [Results in detail](docs/RESULTS.md) | All runs, the vocabulary-size sweep, McNemar's test, the 10-fold protocol, the reproducibility check, the improved models |
| [Evaluation report](results/evaluation/report.html) | All models compared on the same test images (open it in a browser after cloning) |
| [Design notes](docs/DESIGN.md) | Why each step is done the way it is, with links to the lectures |
| [Problem statement](docs/problem_statement.md) | The problem in three lines (Step 1 of the course plan) |
| [Data folder](data/README.md) | Where the dataset goes |

## Course context

This is the course project CV-087 of **COM404 Computer Vision** at Al-Farabi University. It follows the course's
seven-step plan: set-up → baseline → main method → experiments → evaluation → write-up → a from-scratch check of a
fresh clone.

It uses three lectures: SIFT (L5), support vector machines (L11), and k-means with the bag of visual words (L12).

## References

1. A. Coates, H. Lee, A. Y. Ng. *An Analysis of Single-Layer Networks in Unsupervised Feature Learning.* AISTATS 2011.
   Introduces STL-10.
2. D. G. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV 60(2), 2004.
3. J. Sivic, A. Zisserman. *Video Google: A Text Retrieval Approach to Object Matching in Videos.* ICCV 2003.
4. G. Csurka, C. R. Dance, L. Fan, J. Willamowski, C. Bray. *Visual Categorization with Bags of Keypoints.* ECCV
   Workshop on Statistical Learning in Computer Vision, 2004.
5. S. Lazebnik, C. Schmid, J. Ponce. *Beyond Bags of Features: Spatial Pyramid Matching for Recognizing Natural Scene
   Categories.* CVPR 2006.
6. Q. McNemar. *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages.*
   Psychometrika 12(2), 1947.
7. S. Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics 6(2), 1979.
8. J. C. van Gemert, C. J. Veenman, A. W. M. Smeulders, J.-M. Geusebroek. *Visual Word Ambiguity.* IEEE TPAMI 32(7),
   2010.
9. L. Liu, L. Wang, X. Liu. *In Defense of Soft-assignment Coding.* ICCV 2011.
10. Y.-L. Boureau, J. Ponce, Y. LeCun. *A Theoretical Analysis of Feature Pooling in Visual Recognition.* ICML 2010.
11. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. Temperature
    scaling, used here on SVM scores.

## License

The code is released under the [MIT License](LICENSE).
* **The STL-10 dataset is not part of this repository:** `scripts/download_data.py` downloads it from the official
  site.
* **The course material is not included either:** the brief and the lecture notes.
