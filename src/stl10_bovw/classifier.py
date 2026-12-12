"""SVM classifiers for BoVW histograms (Lecture 11), C tuned by cross-validation.

An SVM chooses the separating hyperplane with the largest margin 2/||w||. The
soft-margin parameter C trades margin width against training errors: small C
gives a wide margin that tolerates mistakes, large C fits the training data
closely (and may overfit). The best C depends on the features, so it is chosen
by stratified k-fold cross-validation on the *training images only*
(``GridSearchCV``). The test set is touched exactly once, for the final score.
Any preprocessing (standardisation, feature maps) sits inside the sklearn
``Pipeline``, so it is re-fitted on each CV training split: nothing leaks from
the validation folds.

Ten classes are handled one-vs-rest: one binary SVM per class; the class with
the highest score wins.

Kernels (``classifier.kernel``):
    linear       LinearSVC on (optionally standardised) histograms - the default.
    chi2         exact exponential chi-square kernel exp(-gamma * chi2(x, y)),
                 a classic choice for histograms (Zhang et al. 2007), through
                 ``SVC(kernel="precomputed")``; gamma = 1 / mean training chi2.
    chi2_approx  ``AdditiveChi2Sampler`` explicit feature map + LinearSVC: close
                 to an additive chi-square kernel SVM at linear-SVM cost.

The linear kernel searches ``classifier.c_grid``. The chi-square kernels search
``classifier.c_grid_chi2``, because they see unstandardised histograms and need
much larger C. Measured on the quick subset: best C = 0.01 (chi2) and 0.1 (chi2_approx),
against 1e-4 to 1e-3 for linear.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .config import ClassifierConfig
from .utils import format_seconds, resolve_n_jobs

logger = logging.getLogger(__name__)


@dataclass
class FitResult:
    model: Any  # fitted model with .predict(X)
    best_C: float
    cv_scores: dict[str, float]  # C -> mean cross-validation accuracy
    cv_best_score: float
    fit_seconds: float


def make_linear_pipeline(cfg: ClassifierConfig, seed: int) -> Pipeline:
    """Pipeline for the ``linear`` and ``chi2_approx`` kernels."""
    steps: list[tuple[str, Any]] = []
    if cfg.kernel == "linear" and cfg.standardize:
        # Zero mean / unit variance per visual word: puts rare and frequent words on
        # the same scale, which helps LinearSVC converge and makes C easier to tune.
        steps.append(("scale", StandardScaler()))
    if cfg.kernel == "chi2_approx":
        steps.append(("chi2map", AdditiveChi2Sampler(sample_steps=2)))
    steps.append(("svm", LinearSVC(C=1.0, max_iter=cfg.max_iter, random_state=seed)))
    return Pipeline(steps)


def chi2_distances(X: np.ndarray, Y: np.ndarray, n_jobs: int = 1) -> np.ndarray:
    """chi2(x, y) = sum_i (x_i - y_i)^2 / (x_i + y_i) for every pair of rows."""
    return -pairwise_kernels(X, Y, metric="additive_chi2", n_jobs=n_jobs)


class Chi2PrecomputedSVM:
    """A fitted exact chi-square-kernel SVM (keeps the training histograms)."""

    def __init__(self, X_train: np.ndarray, gamma: float, clf: Any, n_jobs: int = 1):
        self.X_train = X_train
        self.gamma = gamma
        self.clf = clf
        self.n_jobs = n_jobs

    def _kernel(self, X: np.ndarray) -> np.ndarray:
        return np.exp(-self.gamma * chi2_distances(X, self.X_train, self.n_jobs))

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.clf.decision_function(self._kernel(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(self._kernel(X))


def train_classifier(X: np.ndarray, y: np.ndarray, cfg: ClassifierConfig, *, seed: int,
                     n_jobs: int = -1) -> FitResult:
    """Tune C by stratified CV on (X, y), then refit on all of (X, y)."""
    t0 = time.perf_counter()
    workers = resolve_n_jobs(n_jobs)
    c_grid = cfg.grid_for_kernel()  # c_grid (linear) or c_grid_chi2 (chi2 kernels): different C scales
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if cfg.kernel == "chi2":
            D = chi2_distances(X, X, n_jobs=workers)
            # gamma from the training data only (mean chi2 distance between training pairs)
            gamma = 1.0 / max(float(D[~np.eye(len(D), dtype=bool)].mean()), 1e-12)
            K = np.exp(-gamma * D)
            del D
            search = GridSearchCV(OneVsRestClassifier(SVC(kernel="precomputed")),
                                  {"estimator__C": c_grid}, cv=cv, scoring="accuracy",
                                  n_jobs=workers, refit=True)
            search.fit(K, y)
            model: Any = Chi2PrecomputedSVM(X, gamma, search.best_estimator_, workers)
            c_key = "estimator__C"
        else:
            search = GridSearchCV(make_linear_pipeline(cfg, seed), {"svm__C": c_grid}, cv=cv,
                                  scoring="accuracy", n_jobs=workers, refit=True)
            search.fit(X, y)
            model = search.best_estimator_
            c_key = "svm__C"
    best_C = float(search.best_params_[c_key])
    scores = {f"{p[c_key]:g}": float(s)
              for p, s in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])}
    elapsed = time.perf_counter() - t0
    logger.info("SVM (%s): best C=%g, CV accuracy %.4f [%s] (%s)", cfg.kernel, best_C, search.best_score_,
                ", ".join(f"C={c}: {s:.3f}" for c, s in scores.items()), format_seconds(elapsed))
    _check_grid_edge(best_C, float(search.best_score_), scores, c_grid)
    return FitResult(model, best_C, scores, float(search.best_score_), round(elapsed, 3))


def _check_grid_edge(best_C: float, best_score: float, scores: dict[str, float], c_grid: list[float],
                     min_gain: float = 0.005) -> None:
    """Warn if the best C sits at the end of the grid *and* CV accuracy is still rising there.

    If the score at the edge is within ``min_gain`` (0.5 points) of its neighbour, the curve has
    levelled off (typical for small vocabularies at large C) and a wider grid would change little.
    """
    grid = sorted(c_grid)
    if len(grid) < 2 or best_C not in (grid[0], grid[-1]):
        return
    neighbour = grid[1] if best_C == grid[0] else grid[-2]
    gain = best_score - scores[f"{neighbour:g}"]
    if gain > min_gain:
        logger.warning("Best C=%g is at the edge of classifier.c_grid %s and CV accuracy is still rising "
                       "(+%.1f points over C=%g): consider widening the grid.", best_C, c_grid, 100 * gain, neighbour)
    else:
        logger.info("Best C=%g is at the edge of the grid, but CV accuracy has levelled off (+%.1f points over "
                    "C=%g), so a wider grid would change little.", best_C, 100 * gain, neighbour)
