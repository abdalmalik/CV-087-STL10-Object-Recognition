"""The C search: edge-of-grid diagnostics and a tiny end-to-end fit."""

from __future__ import annotations

import logging

import numpy as np

from stl10_bovw.classifier import _check_grid_edge, train_classifier
from stl10_bovw.config import ClassifierConfig


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _edge_messages(calls) -> list[str]:
    """Levels of the edge messages, captured by a private handler (independent of propagation)."""
    log = logging.getLogger("stl10_bovw.classifier")
    handler, old_level = _ListHandler(), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        for args in calls:
            _check_grid_edge(*args)
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)
    return [r.levelname for r in handler.records if "edge" in r.getMessage()]


def test_grid_edge_warns_only_while_cv_accuracy_still_rises():
    grid = [0.01, 0.1, 1.0]
    levels = _edge_messages([
        (1.0, 0.40, {"0.01": 0.30, "0.1": 0.35, "1": 0.40}, grid),    # rising at the edge -> WARNING
        (1.0, 0.401, {"0.01": 0.30, "0.1": 0.40, "1": 0.401}, grid),  # levelled off -> INFO
        (0.1, 0.40, {"0.01": 0.30, "0.1": 0.40, "1": 0.35}, grid),    # interior optimum -> nothing
        (0.01, 0.40, {"0.01": 0.40, "0.1": 0.30, "1": 0.20}, grid),   # rising towards small C -> WARNING
    ])
    assert levels == ["WARNING", "INFO", "WARNING"]


def _histograms(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """L1-normalised 'BoVW histograms' of 3 classes with different word profiles."""
    rng = np.random.default_rng(seed)
    profiles = rng.dirichlet(np.ones(30) * 0.3, size=3)
    y = np.repeat(np.arange(3), 40)
    counts = np.stack([rng.multinomial(121, profiles[c]) for c in y]).astype(np.float32)
    return counts / counts.sum(axis=1, keepdims=True), y


def test_chi2_kernels_use_their_own_grid_and_classify():
    X, y = _histograms()
    for kernel in ("chi2", "chi2_approx"):
        cfg = ClassifierConfig(kernel=kernel, c_grid=[1e-6], c_grid_chi2=[0.1, 10.0], cv_folds=3)
        assert cfg.grid_for_kernel() == [0.1, 10.0]
        fit = train_classifier(X, y, cfg, seed=0, n_jobs=1)
        assert fit.best_C in (0.1, 10.0) and set(fit.cv_scores) == {"0.1", "10"}
        assert (fit.model.predict(X) == y).mean() > 0.9, kernel


def test_train_classifier_tunes_c_and_separates_easy_classes():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 20)) * 3
    y = np.repeat(np.arange(3), 40)
    X = (centers[y] + rng.normal(size=(len(y), 20))).astype(np.float32)
    cfg = ClassifierConfig(c_grid=[0.001, 0.1, 10.0], cv_folds=3)
    fit = train_classifier(X, y, cfg, seed=0, n_jobs=1)
    assert fit.best_C in cfg.c_grid
    assert set(fit.cv_scores) == {"0.001", "0.1", "10"}
    assert (fit.model.predict(X) == y).mean() > 0.95
