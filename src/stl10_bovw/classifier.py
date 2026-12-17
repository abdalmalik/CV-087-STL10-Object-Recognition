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

Mirror images and confidence scores (``augmentation``, ``classifier.calibrate``)
    With mirror images the C search runs its own cross-validation loop: an image and
    its mirror image always fall in the same fold (otherwise the SVM would be validated
    on the mirror twin of a training image, which flatters it). The loop also keeps
    every training image's *out-of-fold* scores, i.e. the scores from the fold in which
    that image was held out. A single softmax temperature T fitted to those scores turns
    SVM scores into calibrated probabilities: p = softmax(scores / T) (temperature
    scaling, Guo et al., ICML 2017). Only training images are used, never test images.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from sklearn.base import clone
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
    temperature: float | None = None  # softmax temperature (classifier.calibrate), fitted on CV scores
    cv_log_loss: float | None = None  # cross-validated log-loss with that temperature (training images)


def make_linear_pipeline(cfg: ClassifierConfig, seed: int) -> Pipeline:
    """Pipeline for the ``linear`` and ``chi2_approx`` kernels."""
    steps: list[tuple[str, Any]] = []
    if cfg.kernel == "linear" and cfg.standardize:
        # Zero mean / unit variance per visual word: puts rare and frequent words on
        # the same scale, which helps LinearSVC converge and makes C easier to tune.
        # center=False: unit variance only, so the (mostly zero) BoVW vectors stay sparse.
        steps.append(("scale", StandardScaler(with_mean=cfg.center)))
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


def decision_scores(model: Any, X: np.ndarray, X_mirror: np.ndarray | None = None) -> np.ndarray:
    """SVM scores, one column per class; with ``X_mirror`` the mean of the image's and its mirror image's."""
    scores = np.atleast_2d(model.decision_function(X)).astype(np.float64)
    if X_mirror is not None:
        scores = (scores + np.atleast_2d(model.decision_function(X_mirror))) / 2.0
    return scores


def predict_from_scores(model: Any, scores: np.ndarray) -> np.ndarray:
    """One-vs-rest: the class with the highest score (what ``model.predict`` does)."""
    classes = getattr(model, "classes_", None)
    best = np.asarray(scores).argmax(axis=1)
    return np.asarray(classes)[best] if classes is not None else best


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Class probabilities p_c = exp(s_c / T) / sum_j exp(s_j / T), row by row."""
    z = np.asarray(scores, dtype=np.float64) / float(temperature)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def log_loss_at(scores: np.ndarray, y_index: np.ndarray, temperature: float) -> float:
    """Mean negative log-probability of the true class (lower = better calibrated and more confident)."""
    z = np.asarray(scores, dtype=np.float64) / float(temperature)
    z -= z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(z)), y_index].mean())


def fit_temperature(scores: np.ndarray, y_index: np.ndarray) -> float:
    """The temperature T > 0 that minimises the log-loss of softmax(scores / T) (one number, no labels leak:
    the scores must be out-of-fold scores of training images)."""
    res = minimize_scalar(lambda log_t: log_loss_at(scores, y_index, np.exp(log_t)),
                          bounds=(np.log(1e-4), np.log(1e4)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(res.x))


def _compact(X: np.ndarray, estimator: Any) -> Any:
    """Training data in the form that needs the least memory: a sparse matrix when the scaler keeps zeros
    (no centering), so LinearSVC never holds a dense float64 copy of the mostly-zero BoVW vectors."""
    scaler = getattr(estimator, "named_steps", {}).get("scale")
    if scaler is not None and not scaler.with_mean and not sp.issparse(X):
        return sp.csr_matrix(X)
    return X


def _fit_fold(estimator: Any, X: np.ndarray, y: np.ndarray, X_mirror: np.ndarray | None, train: np.ndarray,
              val: np.ndarray, mirror_train: bool, mirror_test: bool) -> np.ndarray:
    """One CV fit (worker process): train on the fold's images (+ their mirror images), score the held-out ones."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        X_fit, y_fit = X[train], y[train]
        if mirror_train:
            X_fit, y_fit = np.concatenate([X_fit, X_mirror[train]]), np.concatenate([y_fit, y_fit])
        model = clone(estimator).fit(_compact(X_fit, estimator), y_fit)
        return decision_scores(model, X[val], X_mirror[val] if mirror_test else None)


def _train_with_mirrors(X: np.ndarray, y: np.ndarray, cfg: ClassifierConfig, *, seed: int, workers: int,
                        X_mirror: np.ndarray | None, mirror_train: bool, mirror_test: bool) -> FitResult:
    """C search with an image and its mirror image in the same fold; keeps the out-of-fold scores."""
    t0 = time.perf_counter()
    c_grid = cfg.grid_for_kernel()
    splits = list(StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y))
    jobs = [(C, train, val) for C in c_grid for train, val in splits]
    base = make_linear_pipeline(cfg, seed)
    fold_scores = Parallel(n_jobs=min(workers, len(jobs)))(
        delayed(_fit_fold)(clone(base).set_params(svm__C=C), X, y, X_mirror, train, val, mirror_train,
                           mirror_test) for C, train, val in jobs)
    classes = np.unique(y)
    y_index = np.searchsorted(classes, y)
    scores, oof = {}, {}
    for C in c_grid:
        out = np.zeros((len(y), len(classes)))
        accs = []
        for (Cj, _, val), s in zip(jobs, fold_scores):
            if Cj == C:
                out[val] = s
                accs.append(float(np.mean(s.argmax(axis=1) == y_index[val])))
        scores[f"{C:g}"], oof[C] = float(np.mean(accs)), out  # mean over folds, as GridSearchCV reports it
    best_C = max(c_grid, key=lambda C: scores[f"{C:g}"])  # the first of equal scores, like GridSearchCV
    temperature = fit_temperature(oof[best_C], y_index) if cfg.calibrate else None
    cv_log_loss = log_loss_at(oof[best_C], y_index, temperature) if temperature else None
    X_fit, y_fit = X, y
    if mirror_train:
        X_fit, y_fit = np.concatenate([X, X_mirror]), np.concatenate([y, y])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = clone(base).set_params(svm__C=best_C).fit(_compact(X_fit, base), y_fit)
    elapsed = time.perf_counter() - t0
    extra = (f", mirror images: train {'yes' if mirror_train else 'no'}, test {'yes' if mirror_test else 'no'}")
    if temperature:
        extra += f", temperature T={temperature:.4g} (CV log-loss {cv_log_loss:.3f})"
    logger.info("SVM (%s): best C=%g, CV accuracy %.4f [%s]%s (%s)", cfg.kernel, best_C, scores[f"{best_C:g}"],
                ", ".join(f"C={c}: {s:.3f}" for c, s in scores.items()), extra, format_seconds(elapsed))
    _check_grid_edge(best_C, scores[f"{best_C:g}"], scores, c_grid)
    return FitResult(model, best_C, scores, scores[f"{best_C:g}"], round(elapsed, 3), temperature, cv_log_loss)


def train_classifier(X: np.ndarray, y: np.ndarray, cfg: ClassifierConfig, *, seed: int, n_jobs: int = -1,
                     X_mirror: np.ndarray | None = None, mirror_train: bool = False,
                     mirror_test: bool = False) -> FitResult:
    """Tune C by stratified CV on (X, y), then refit on all of (X, y).

    ``X_mirror`` holds the BoVW vectors of the training images' mirror images (row i = mirror of image i).
    ``mirror_train`` adds them to the training data; ``mirror_test`` scores every held-out image by the mean
    of its own and its mirror image's scores, as the test images will be scored.
    """
    if mirror_train or mirror_test or cfg.calibrate:
        if (mirror_train or mirror_test) and X_mirror is None:
            raise ValueError("mirror_train / mirror_test need X_mirror")
        if cfg.kernel == "chi2":
            raise ValueError("mirror images and calibration need the linear or chi2_approx kernel")
        return _train_with_mirrors(X, y, cfg, seed=seed, workers=resolve_n_jobs(n_jobs), X_mirror=X_mirror,
                                   mirror_train=mirror_train, mirror_test=mirror_test)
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
