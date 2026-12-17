# Run guide (Windows PowerShell)

Step-by-step commands to install, download the data, train, evaluate and run the demo. Everything was
developed and measured on Windows 11, so the commands are PowerShell; on macOS or Linux the Python commands
are the same (see [Installation](../README.md#installation) in the README for the bash versions).
Measured times come from a 24-thread laptop (Intel i7-13700HX, 24 GB RAM).

All commands are for **Windows PowerShell 5.1** (no `&&`). Each block is one command.

## 1. Prerequisites

* **Python 3.12, 3.13 or 3.14** (tested with 3.14.7). Check what you have:

  ```powershell
  py -0p
  ```

  If none of these versions is listed, install one (then open a new terminal):

  ```powershell
  winget install --id Python.Python.3.12 -e --source winget
  ```

* **Git**, to clone the repository (or use *Code → Download ZIP* on GitHub):

  ```powershell
  winget install --id Git.Git -e --source winget
  ```

* **Disk:** about 6 GB for the dataset (2.6 GB archive + 3.1 GB extracted; `--delete-archive` frees 2.6 GB)
  plus about 0.5 GB of feature caches. Put it **outside OneDrive** (step 5).
* **RAM:** 8 GB is enough. A run's main process peaks at 0.3–0.8 GB; each parallel worker adds about 150 MB.

## 2. Get the code

```powershell
git clone https://github.com/abdalmalik/CV-087-STL10-Object-Recognition.git
```

```powershell
Set-Location CV-087-STL10-Object-Recognition
```

Every later command runs in this folder. If you put it in a path with spaces, keep the quotes in
`Set-Location "..."`.

## 3. Create and activate the virtual environment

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

## 4. Install dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m pip install -e .
```

Check the installation (all 116 tests use small synthetic images, so no download is needed):

```powershell
python -m pytest -q
```

Expected: `116 passed` in about a minute (58 s on this project's laptop).

## 5. Download and verify the dataset (optionally outside OneDrive)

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

## 6. Explore the data (Step 1)

```powershell
python scripts/explore_data.py
```

Saves `results/figures/samples_grid.png` (50 random labelled images with class names),
`results/figures/unlabeled_samples_grid.png` and `results/tables/class_distribution.csv`, and prints
the class counts. Takes a few seconds. Check that the images are upright and not mirrored. Then
edit `docs/problem_statement.md`.

## 7. Run the baseline (Step 2)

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

## 8. Run the quick smoke test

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
  10% means something is broken (see [Troubleshooting](#troubleshooting)).
* Quick baseline: `python scripts/run_baseline.py --config configs/quick.yaml`.
* Quick version of the Step 4 sweep (6 small runs, about 10 s):
  `python scripts/run_experiments.py --config configs/quick.yaml`.

## 9. Run the full training (default config, unlabelled vocabulary)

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

## 10. Labelled vs unlabelled comparison and the vocabulary-size sweep (Step 4)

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

## 11. Where to find the results

| What | Where |
|---|---|
| Accuracy of both vocabularies, every k (one row per run) | `results/tables/vocab_size_results.csv` |
| Effect of vocabulary size (labelled vs unlabelled curves, baseline line) | `results/figures/accuracy_vs_k.png` |
| Confusion matrix of each run (figure, raw CSV, row-normalised CSV) | `results/figures/confusion_matrix_<run>.png`, `results/tables/confusion_matrix_<run>*.csv` |
| All metrics + full config + library versions + timestamp | `results/metrics/<run>.json` |
| Predicted class of every test image (one column per split) | `results/predictions/<run>.csv` |
| SVM score (and probability, if calibrated) of every class for every test image; runs made since the evaluation report was added | `<results_dir>/scores/<run>.csv` |
| Evaluation report: all models recomputed and compared (section 13) | `results/evaluation/report.html`, `results/evaluation/tables/`, `results/evaluation/figures/` |
| McNemar's test, labelled vs unlabelled at every k | `results/tables/mcnemar_labeled_vs_unlabeled.csv` |
| Official 10-fold protocol: same files with `folds` in the name | e.g. `results/figures/accuracy_vs_k_folds_linear.png`, `results/tables/mcnemar_labeled_vs_unlabeled_folds_linear.csv` (+ `_summary.csv`) |
| Baseline results | `results/tables/baseline_results.csv`, `results/metrics/default_baseline_*.json` |
| Trained vocabularies + SVMs (git-ignored) | `results/models/<run>.joblib` |
| Logs (git-ignored) | `results/logs/` |

Run names look like `default_unlabeled_k500_full_linear` (experiment, source, k, protocol, kernel).
Smoke-test outputs live under `results/quick/`, and the improved models' under `results/improved/` (v1) and
`results/improved_v2/` (v2), with the same layout.

## 12. Live classroom demo (Step 7)

Nothing is trained in class. The demo loads a saved model and classifies random **test** images, which were never
used to build the vocabulary or to train the SVM. It needs the saved model and the two test files (`test_X.bin`,
`test_y.bin`), not the 2.8 GB unlabelled file.
* **Which model:** the newest trained improved model (section 13): v2 once
  `python scripts/train.py --config configs/improved_v2.yaml` has saved it, else v1
  (`configs/improved.yaml`). Otherwise the brief's main model from steps 9–10 (unlabelled vocabulary, k = 2000).
* `--main` always picks the main model, and so does any of `--vocab-source`, `--k` or `--protocol`.
* The console's first lines say which model is running.

```powershell
$env:STL10_DATA_DIR = "$HOME\stl10_data"
```

```powershell
python scripts/demo.py
```

A window opens with 8 random test images. Each one shows the verdict (✓ Correct or ✗ Misclassified), the true and
predicted class, and the three most likely classes: probabilities for improved model v2, SVM scores for the other
models.

**Click an image** to see **why the model chose its class** (improved model v2, and any other model with a linear
SVM):
* two evidence maps: where in the image the patches raised (red) or lowered (blue) the score of the predicted class,
  and of the true class (or the second best, if the prediction is right). Under each map, the score is split into
  patches, colour and bias. The split is exact: a linear SVM's score is a sum over visual words, and each word's
  value comes from the patches that voted for it;
* all class probabilities (or SVM scores);
* the 5 visual words that spoke most for the class: where each one is in this image (framed), next to patches of
  1,000 training images that are closest to the same word (L12).

**Press H** (or the button) for **how the model sees the image**, and **W** to go back:
* the dense SIFT grid (L5);
* one patch and its 128-number descriptor;
* the BoVW histogram (L12): for each visual word, the share of patches that have it as their nearest word. The
  improved models' SVM also gets the same for each quarter of the image, and the colour histogram. For v2 the
  caption says what changes: each patch votes for its 5 nearest words, and each word keeps its strongest vote;
* the ten SVM scores, of which the highest wins (L11); for v2 as probabilities.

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
| `--explain 6203` | only test image 6203's explanation (the README's figures); with `--no-window`, both views are saved as PNGs (`why_...` and `under_the_hood_...`) |
| `--vocab-source labeled` | the model with the labelled vocabulary. With the same `--seed` it sees the same images. |
| `--main` | the brief's main model, even when the improved model is trained |
| `--k 500`, `--protocol folds --split fold3` | another saved model of the main method (default: unlabelled vocabulary, k = 2000, full protocol) |
| `--no-window`, `--save` | save PNGs to `results/demo/` instead of, or as well as, opening a window |

* **Measured:**
  * 2.7 s from the command to the figure, mostly Python imports.
  * About 0.25 s for each new draw: classifying 8 images takes about 10 ms with the main model and 140 ms with
    improved model v2, and drawing takes the rest.
  * About 0.05 s to read, shrink and classify one of your own pictures with the main model, even a
    12-megapixel JPEG; v2 needs about 0.05 s for the classification alone.
  * About 0.1 s to compute and draw the "why" view.
* **Proof that it is the real model:**
  * For every draw, the console prints the true class, the predicted class and the three highest SVM scores.
  * It compares every live prediction with the one the evaluation run saved, for example "Same prediction as the
    saved evaluation for 8 of 8 images".
  * Classifying all 8,000 test images this way gave 44.62% (unlabelled vocabulary) and 44.70% (labelled). Both
    match the saved predictions for all 8,000 images. The unit tests check the same for a v2-style model, including
    its mirror images and probabilities.
* **Explaining a mistake:** for a wrong prediction the table says where the true class ranked, for example "true
  class ranked 2nd". The "why" view puts the evidence for the predicted class next to the evidence for the true
  class.
* **No saved model yet?** The script prints the `train.py` command that makes one, and lists the models it can use.

## 13. Improved models and the evaluation report (extensions)

Two improved models go beyond the brief (see [docs/RESULTS.md](RESULTS.md#improved-model-an-extension-beyond-the-brief)).
They use the same unlabelled vocabulary recipe and a linear SVM, with denser multi-scale SIFT, so their feature cache
takes 6.2 GB under `<data_dir>\cache`. v2 reuses v1's cache and vocabulary.

```powershell
python scripts/train.py --config configs/improved.yaml      # v1: 61.2%, 3 min
python scripts/train.py --config configs/improved_v2.yaml   # v2: 68.3%, 12 min (11 min 33 s here)
```

* **v2's outputs** go to `results/improved_v2/`. It also saves every test image's class scores and probabilities
  (`scores/`), and the training patches of each visual word inside its model file, for the demo's "why" view.
* **Memory:** v2's SVM fits run 3 at a time (`classifier.n_jobs`), on sparse vectors. Peak RAM of the main process
  was 2.5 GB.

Then compare every model that has been trained:

```powershell
python scripts/evaluate_models.py
```

* **What it does:** it reads each run's saved per-image predictions (and scores, if saved), recomputes every metric,
  and checks it against the accuracy the run recorded. It takes a few seconds, and needs neither the dataset nor the
  saved models, so it also works on a fresh clone.
* **Models compared:** the raw-pixel baseline, the main model (unlabelled vocabulary, k = 2000), v1 and v2. Models
  not trained yet are skipped.
* **Output:** `results/evaluation/report.html`, one self-contained page to open in a browser, with tables (CSV) and
  figures next to it. The console prints the summary and McNemar's tests.
* **Exit code:** 0 when every recomputed accuracy equals the recorded one, 2 otherwise.

## Making a run lighter (slow laptop or little RAM)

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
