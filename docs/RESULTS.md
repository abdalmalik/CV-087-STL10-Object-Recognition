# Results in detail

Every number on this page was measured on one laptop (Intel i7-13700HX, 24 threads, 24 GB RAM, Windows 11,
Python 3.14.7): the main runs on 2026-12-12, improved model v1 on 2026-12-15, improved model v2 and the evaluation
report on 2026-12-17. The files behind each number are in
[`results/`](../results). The [README](../README.md) has the overview; the [run guide](GUIDE.md) has the commands.

## All runs

| Run | Train / test images | Test accuracy (± binomial SE) | Macro-F1 | Wall time |
|---|---|---|---|---|
| Baseline: 32x32 grayscale pixels + linear SVM | 5,000 / 8,000 | 29.5% ± 0.5 | 0.274 | 1–2.5 min |
| BoVW: unlabelled vocabulary, k = 500, linear SVM | 5,000 / 8,000 | 43.2% ± 0.6 | 0.422 | 20–45 s |
| **BoVW: unlabelled vocabulary, k = 2000, linear SVM** | 5,000 / 8,000 | **44.6% ± 0.6** | 0.432 | 3–4 min |
| BoVW: labelled vocabulary, k = 2000, linear SVM | 5,000 / 8,000 | 44.7% ± 0.6 | 0.432 | 2.7 min |
| Extension: improved model v1 (denser multi-scale SIFT + 2×2 pyramid + colour, k = 2000, linear SVM) | 5,000 / 8,000 | 61.2% ± 0.5 | 0.604 | 3.1 min |
| Extension: improved model v2 (v1 + soft votes for the 5 nearest words, max pooling, mirror images in training and test) | 5,000 / 8,000 | 68.3% ± 0.5 | 0.679 | 11.6 min |
| Baseline, official 10 folds | 1,000 per fold / 8,000 | 27.5% ± 0.6 (SD over folds) | 0.253 | 3 min |
| BoVW: unlabelled vocabulary, k = 1000, official 10 folds | 1,000 per fold / 8,000 | 38.5% ± 0.7 (SD over folds) | 0.368 | 23 s |
| BoVW: labelled vocabulary, k = 1000, official 10 folds | 1,000 per fold / 8,000 | 38.8% ± 0.6 (SD over folds) | 0.376 | 6.6 min |
| Smoke test (`quick.yaml`): baseline | 1,000 / 1,000 | 28.6% ± 1.4 | 0.264 | 8 s |
| Smoke test (`quick.yaml`): BoVW, unlabelled, k = 100 | 1,000 / 1,000 | 34.2% ± 1.5 | 0.329 | 6 s |

Chance is 10%. Repeated runs gave identical accuracies, because everything is seeded. Wall times varied by up
to 2x with machine load. Outputs are in `results/` (see [where to find the results](GUIDE.md#11-where-to-find-the-results)).

## Step 4: labelled vs unlabelled vocabulary, and the effect of vocabulary size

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

![Test accuracy against vocabulary size](../results/figures/accuracy_vs_k.png)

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

## Is the labelled-vs-unlabelled gap real? McNemar's test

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

## Official STL-10 protocol: 10 folds of 1,000 training images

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

![Test accuracy against vocabulary size, official 10-fold protocol](../results/figures/accuracy_vs_k_folds_linear.png)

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

## Reproducibility check (Step 7)

On 2026-12-15 the repository, as of the commit *Step 7: live classroom demo (scripts/demo.py)*, was cloned into a
new folder outside OneDrive and run from scratch with the [run guide](GUIDE.md).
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

## Improved model (an extension beyond the brief)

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
  overwritten. The demo then uses this model (or v2, below, once trained); `--main` gives the main model.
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
* **Limits:** it is still a classical bag of words: the brief allows no deep learning and no pretrained CNN
  features.

## Improved model v2 (a second extension)

**Why.** v1's mistakes pointed at three weaknesses that a bag of visual words can fix without leaving the classical
method:
* **Hard votes.** A patch that lies between two visual words gives its whole vote to one of them, so two nearly
  identical patches can end up as different words.
* **Counting.** With a histogram, a large textured background (grass, water, sky) outweighs the few patches of a
  small object.
* **Few labelled images.** 500 per class, each showing its object one way round.

**How the upgrades were chosen.** As for v1: 5-fold cross-validation on the 5,000 training images only, with the same
folds for every setting. v1's features (1,575 patches per image), the vocabulary and the linear SVM stay the same.
Each row adds one change to the row above; C is the best of the values tried for that row.

| Change | CV accuracy | Best C |
|---|---|---|
| Improved model v1 | 60.36% | 1e-5 |
| Scaling without centring, so the vectors keep their zeros (sparse) | 60.94% | 1e-4 |
| + soft votes for the 5 nearest visual words (β = 5), max pooling, L2 normalisation | 63.52% | 1e-4 |
| + the scores of each image and its mirror image averaged | 65.72% | 1e-4 |
| + mirror images in training (10,000 training vectors): **improved model v2** | **66.64%** | 3e-5 |

The last row is the real training run (`configs/improved_v2.yaml`, C from 3e-6 to 1e-4: 61.1%, 65.3%, 66.6%, 66.2%).

Tried but not kept (CV accuracy without / with the mirror-image average, C = 1e-4, no mirror images in training):

| Setting | CV accuracy | Kept instead |
|---|---|---|
| β = 10 / β = 20 | 63.30% / 65.36%, 63.00% / 65.28% | β = 5: 63.52% / 65.72% |
| 3 / 8 nearest words (β = 10) | 63.48% / 64.96%, 63.30% / 65.36% | 5 nearest words |
| Sum pooling with L1 normalisation (β = 10) | 62.24% / 65.34% | max pooling |
| Max pooling without normalisation (β = 10) | 63.40% / 65.16% | L2 normalisation |

TF-IDF weighting was not tried: it multiplies each visual word by a constant, and the SVM's standardisation divides
every feature by its standard deviation, which removes any constant factor. It would give exactly the same SVM
(`src/stl10_bovw/encoding.py` explains it, and a unit test checks it).

**Why each step helps:**
* **Soft votes (L12; van Gemert et al. 2010, Liu et al. 2011).** Each patch splits one vote over its 5 nearest
  visual words, with weights exp(−β (d² − d₁²) / s) that fall off with the distance d. Here s is the k-means error
  per descriptor of the vocabulary, which makes β independent of the descriptors' scale. A patch between two words
  now counts for both, so nearly identical patches give nearly identical vectors.
* **Max pooling (Boureau et al. 2010).** A word's value in a region is its strongest single vote there, not the sum
  of all votes. It asks "is this kind of patch clearly present here?" instead of "how much of the region looks like
  it?", so a small object is not drowned out by a large background.
* **Mirror images.** A photo and its left-right mirror image show the same class. The SIFT descriptor of a mirrored
  patch is the original descriptor with its 128 numbers reordered: the 4 × 4 cells mirrored and the 8 gradient
  directions reflected. Mirror images therefore cost no extra SIFT; a unit test checks the reordering against
  OpenCV's descriptors of mirrored images. In training the SVM sees 10,000 vectors. At test time the scores of an
  image and its mirror image are averaged.
* **No leak from mirror twins.** An image and its mirror image always fall in the same cross-validation fold, so CV
  never validates on the twin of a training image. A unit test checks this: on random labels, CV stays near chance
  even with exact twins.
* **Scaling without centring.** Subtracting each feature's mean would fill in every zero. Only about a third of v2's
  10,512 numbers per image are non-zero (measured on 200 training images), so a sparse matrix stores just those,
  and the SVM fits on 10,000 vectors run 3 at a time.

**Calibrated probabilities.** SVM scores are not probabilities. v2 turns them into probabilities with a softmax at a
temperature T (temperature scaling, Guo et al. 2017). T = 0.279 was fitted to the training images' out-of-fold CV
scores, so no test image was used. On the test set:

| Measure (8,000 test images) | Value |
|---|---|
| Mean probability of the predicted class (confidence) | 66.5%, against 68.3% accuracy |
| Expected calibration error (10 bins) | 2.4 points |
| Log loss | 0.995 (a uniform guess gives 2.303) |
| True class among the 2 / 3 most likely classes | 82.8% / 89.9% |

![Reliability diagram of improved model v2](../results/evaluation/figures/reliability_improved_v2.png)

When v2 says 90–100%, it is right 95.4% of the time (1,955 images); when it says 20–30%, it is right 29.8% of the
time (430 images).

**Test result.** The test set was used once, after all choices were made. 95% intervals are Wilson intervals.

| Run | Test accuracy (95% interval) | Macro precision | Macro recall | Macro-F1 | CV accuracy | Chosen C |
|---|---|---|---|---|---|---|
| Improved model v1 | 61.21% (60.14–62.27) | 0.605 | 0.612 | 0.604 | 60.36% | 1e-5 |
| **Improved model v2** | **68.26% (67.23–69.27)** | 0.679 | 0.683 | 0.679 | 66.64% | 3e-5 |

The test accuracy is again close to (here 1.6 points above) the CV estimate. Per class (800 test images each):

| Class | airplane | bird | car | cat | deer | dog | horse | monkey | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Improved model v1 | 78.0% | 53.5% | 78.2% | 45.4% | 59.2% | 26.9% | 74.0% | 53.6% | 77.0% | 66.2% |
| Improved model v2 | 82.8% | 61.6% | 81.5% | 55.1% | 65.9% | 39.2% | 76.6% | 57.5% | 84.0% | 78.4% |
| Gain (points) | +4.8 | +8.1 | +3.3 | +9.7 | +6.7 | +12.3 | +2.6 | +3.9 | +7.0 | +12.2 |

Every class gained again, the hardest ones most: dog +12.3 points, truck +12.2, cat +9.7.

**Where it still goes wrong.** Dogs (39.2%) and cats (55.1%) are still the hardest classes. The most frequent
mistakes are dog → horse (130 test images, 16.2% of the dogs), dog → monkey (96, 12.0%), dog → cat (95, 11.9%),
bird → monkey (94, 11.8%) and cat → deer (86, 10.8%). Of all v2's mistakes, 69% take one animal for another and 17%
one vehicle for another: fur, legs and wheels look alike to SIFT, wherever they are in the image.

**Costs:**
* **Time:** 11 min 33 s, with the features and the vocabulary already cached (v1: 3 min 06 s). Soft votes need the 5
  nearest of 2,000 words for each of the 1,575 patches, for every image and its mirror image, and the SVM trains on
  twice as many vectors.
* **Memory:** peak RAM of the main process 2.5 GB.
* **Model file:** 1.9 MB, including up to 6 training patches for each visual word, which the demo shows.
* **Demo:** classifying 8 test images takes about 140 ms (main model: about 10 ms), and computing and drawing the
  "why" view about 0.1 s.

**How to train and use it:**

```powershell
python scripts/train.py --config configs/improved_v2.yaml
```

Outputs go to `results/improved_v2/`, with models and logs git-ignored. The demo uses v2 once it is trained; `--main`
gives the main model.

## Evaluation report: every model recomputed

`python scripts/evaluate_models.py` (3 s) checks every reported number against the per-image predictions that the
runs saved, and compares the models on the same 8,000 test images. It needs neither the dataset nor the trained
models, so it also runs on a fresh clone. It writes `results/evaluation/report.html` (one self-contained page),
with the tables and figures next to it.

* **Recomputed, not copied:** for all four models the recomputed test accuracy equals the accuracy the run recorded
  (exit code 0; it would be 2 otherwise).
* **Metrics:** accuracy with a 95% Wilson interval, macro precision, recall and F1, per-class precision, recall and
  F1, the confusion matrix and its most frequent mistakes; for runs that saved their scores, top-2 and top-3
  accuracy; for calibrated runs, log loss and the reliability diagram.
* **Data separation:** from each run's own saved configuration, the report lists how the data were kept apart: the
  SVM trained on the 5,000 labelled training images and tested once on the 8,000 test images; the vocabulary built
  from unlabelled (or labelled training) images, never from test images; C chosen by cross-validation on the
  training images; v2's temperature fitted on CV scores; mirror twins kept in the same fold.

Is each step up real? McNemar's test on the same 8,000 test images (`results/evaluation/tables/mcnemar.csv`):

| From → to | Test accuracy | Only "from" right (images) | Only "to" right (images) | p-value (exact) |
|---|---|---|---|---|
| Baseline → main model | 29.54% → 44.62% (+15.09) | 840 | 2,047 | 5.3e-115 |
| Main model → improved v1 | 44.62% → 61.21% (+16.59) | 556 | 1,883 | 1.3e-167 |
| Improved v1 → improved v2 | 61.21% → 68.26% (+7.05) | 419 | 983 | 1.6e-52 |
| Main model → improved v2 | 44.62% → 68.26% (+23.64) | 450 | 2,341 | 8.6e-307 |

Every gain is far too large to be chance. v2 is not right on a superset of v1's images: it gets 419 images wrong
that v1 got right, but 983 the other way round.

## Faster and lighter (measured)

* **Vocabulary sampling** now reads only the 5 sampled patches of each image from the memory-mapped feature cache,
  instead of all 1,575. On the improved models' cache (20,000 unlabelled images, 100,000 descriptors) it gives the
  identical sample, checked on the real cache and by a unit test. Its arrays peak at 97 MB instead of 996 MB. With
  the cache files in the operating system's file cache it takes 0.7 s instead of 4.1 s; from a cold disk the
  scattered reads were slower in one measurement (12.6 s against 7.3 s).
* **The nearest-word search for soft votes** is one matrix product per batch of descriptors, with the batches run in
  parallel threads. Each thread uses a single-threaded BLAS, so the result is identical for any number of threads
  (unit test).
* **The test set is encoded only after the SVM is trained**, and the training vectors are freed first, so the two
  never sit in memory together.
