"""The improved model's classifier upgrades: mirror images in training and at test time, sparse scaling,
and calibrated class probabilities."""

from __future__ import annotations

import numpy as np
import pytest

from stl10_bovw.classifier import (decision_scores, fit_temperature, log_loss_at, predict_from_scores, softmax,
                                   train_classifier)
from stl10_bovw.config import ClassifierConfig


def _blobs(n_per_class=40, n_classes=4, dim=30, seed=0, spread=1.0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (n_classes, dim))
    y = np.repeat(np.arange(n_classes), n_per_class)
    X = np.abs(centres[y] + rng.normal(0, spread, (len(y), dim)))  # non-negative, like histograms
    return X.astype(np.float32), y


def test_softmax_and_temperature():
    s = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    p = softmax(s, 1.0)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(p[1], 1 / 3)
    np.testing.assert_allclose(softmax(s + 5.0, 0.5), softmax(s, 0.5))  # adding a constant changes nothing
    assert softmax(s, 0.1)[0, 0] > p[0, 0] > softmax(s, 10.0)[0, 0]  # low T: confident; high T: uniform
    assert log_loss_at(s, np.array([0, 1]), 1.0) == pytest.approx(-np.mean(np.log([p[0, 0], p[1, 1]])))


def test_fit_temperature_recovers_the_true_temperature():
    rng = np.random.default_rng(1)
    scores = rng.normal(0, 1, (6000, 10))
    true_t = 0.4
    p = softmax(scores, true_t)
    y = np.array([rng.choice(10, p=row) for row in p])  # labels drawn from the calibrated probabilities
    t = fit_temperature(scores, y)
    assert t == pytest.approx(true_t, rel=0.1)
    assert log_loss_at(scores, y, t) <= log_loss_at(scores, y, 1.0)


def test_mirror_averaging_and_class_order():
    X, y = _blobs()
    fit = train_classifier(X, y + 3, ClassifierConfig(c_grid=[0.1], cv_folds=3), seed=0, n_jobs=1)
    model = fit.model
    X_m = X[:, ::-1].copy()
    s = decision_scores(model, X, X_m)
    np.testing.assert_allclose(s, (model.decision_function(X) + model.decision_function(X_m)) / 2)
    np.testing.assert_array_equal(predict_from_scores(model, decision_scores(model, X)), model.predict(X))
    assert set(predict_from_scores(model, s)) <= {3, 4, 5, 6}  # class labels, not column numbers


def test_both_training_paths_agree_without_mirrors():
    """With calibration switched on, the C search runs in this project's own loop instead of GridSearchCV:
    same folds, same scores, same chosen C, same model."""
    X, y = _blobs(seed=2, spread=4.0)
    cfg = ClassifierConfig(c_grid=[0.001, 0.01, 0.1, 1.0], cv_folds=3)
    plain = train_classifier(X, y, cfg, seed=0, n_jobs=1)
    own = train_classifier(X, y, ClassifierConfig(c_grid=cfg.c_grid, cv_folds=3, calibrate=True), seed=0, n_jobs=1)
    assert own.best_C == plain.best_C
    for key, value in plain.cv_scores.items():
        assert own.cv_scores[key] == pytest.approx(value)
    np.testing.assert_allclose(own.model.decision_function(X), plain.model.decision_function(X))
    assert plain.temperature is None and 0 < own.temperature < 1e4 and own.cv_log_loss < np.log(4)


@pytest.mark.parametrize("center", [True, False])
def test_mirror_twins_stay_in_the_same_fold(center):
    """No leakage: if a validation image's mirror twin were in the training folds, an SVM that memorises its
    training images (more features than images, random labels) would score far above chance in CV."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (120, 400)).astype(np.float32)
    y = rng.integers(0, 4, 120)
    X_mirror = X.copy()  # exact twins: the worst case
    cfg = ClassifierConfig(c_grid=[10.0], cv_folds=4, center=center, max_iter=20000)
    fit = train_classifier(X, y, cfg, seed=0, n_jobs=1, X_mirror=X_mirror, mirror_train=True, mirror_test=True)
    assert fit.cv_best_score < 0.45  # chance is 0.25; leaked twins would give ~1.0
    assert fit.model.predict(X).tolist() == y.tolist()  # it does memorise what it was trained on


def test_mirror_training_runs_in_parallel_and_calibrates():
    X, y = _blobs(seed=4, spread=3.0)
    X_m = X + np.random.default_rng(5).normal(0, 0.1, X.shape).astype(np.float32)
    cfg = ClassifierConfig(c_grid=[0.01, 0.1], cv_folds=3, center=False, calibrate=True)
    fit = train_classifier(X, y, cfg, seed=0, n_jobs=2, X_mirror=X_m, mirror_train=True, mirror_test=True)
    assert set(fit.cv_scores) == {"0.01", "0.1"} and fit.best_C in (0.01, 0.1)
    assert fit.cv_best_score > 0.5 and fit.temperature > 0
    assert fit.model.named_steps["scale"].with_mean is False  # sparse-friendly scaling
