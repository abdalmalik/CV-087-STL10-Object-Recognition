"""McNemar's test, Holm's correction and the labelled-vs-unlabelled comparison (significance.py)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from stl10_bovw.pipeline import output_paths, run_bovw, run_name
from stl10_bovw.significance import compare_vocabulary_sources, holm_adjust, mcnemar_table_path, mcnemar_test

from conftest import tiny_config


def _paired(both_right: int, only_a: int, only_b: int, both_wrong: int):
    """True labels (all class 0) and predictions of A and B with the given agreement counts."""
    n = both_right + only_a + only_b + both_wrong
    y, a, b = np.zeros(n, int), np.ones(n, int), np.ones(n, int)  # 1 = a wrong answer
    a[:both_right + only_a] = 0
    b[:both_right] = 0
    b[both_right + only_a:both_right + only_a + only_b] = 0
    return y, a, b


def test_mcnemar_counts_and_exact_p_value():
    y, a, b = _paired(both_right=50, only_a=1, only_b=9, both_wrong=40)
    r = mcnemar_test(y, a, b)
    assert (r["both_right"], r["only_a_right"], r["only_b_right"], r["both_wrong"]) == (50, 1, 9, 40)
    # the accuracy difference is exactly (c - b) / n
    assert r["diff_images"] == 8 == round(r["n_test"] * (r["acc_b"] - r["acc_a"]))
    # exact two-sided p: a 1-9 split of 10 fair coin flips or worse = 2 * (1 + 10) / 2**10
    assert r["p_value"] == pytest.approx(22 / 1024)
    assert r["chi2"] == pytest.approx((abs(1 - 9) - 1) ** 2 / 10)
    # paired standard error of the difference: sqrt((b + c)/n - ((c - b)/n)^2) / sqrt(n)
    assert r["diff_se"] == pytest.approx(np.sqrt((10 / 100 - 0.08 ** 2) / 100))


def test_mcnemar_is_symmetric_and_handles_no_disagreement():
    y, a, b = _paired(30, 12, 20, 38)
    ab, ba = mcnemar_test(y, a, b), mcnemar_test(y, b, a)
    assert ab["p_value"] == pytest.approx(ba["p_value"]) and ab["diff_images"] == -ba["diff_images"] == 8
    same = mcnemar_test(y, a, a)
    assert (same["p_value"], same["chi2"], same["diff_images"]) == (1.0, 0.0, 0)


def test_mcnemar_only_counts_right_or_wrong():
    # Both runs wrong on the same images (with different wrong classes) is a tie, not a disagreement.
    y = np.array([0, 1, 2, 3])
    r = mcnemar_test(y, np.array([0, 2, 3, 3]), np.array([0, 3, 4, 3]))
    assert (r["only_a_right"], r["only_b_right"], r["both_wrong"], r["p_value"]) == (0, 0, 2, 1.0)


def test_mcnemar_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="equally long"):
        mcnemar_test(np.zeros(5), np.zeros(5), np.zeros(4))


def test_holm_adjust_known_values():
    # sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> kept at 0.06 (running max)
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm_adjust([0.5, 0.9]), [1.0, 1.0])  # capped at 1
    assert holm_adjust([]).size == 0


@pytest.fixture()
def cfg(synthetic_dataset, tmp_path):
    return tiny_config(synthetic_dataset["data_dir"], tmp_path / "results", tmp_path / "cache")


def test_runs_save_predictions_and_compare_end_to_end(cfg):
    acc = {}
    for source in ("unlabeled", "labeled"):
        c = copy.deepcopy(cfg)
        c.vocabulary.source = source
        acc[source] = run_bovw(c)["accuracy_mean"]
        pred = pd.read_csv(output_paths(c, run_name(c))["predictions"])
        assert list(pred.columns) == ["test_index", "true_label", "pred_full"] and len(pred) == 100
        assert (pred["pred_full"] == pred["true_label"]).mean() == pytest.approx(acc[source])
    df, missing = compare_vocabulary_sources(cfg)
    assert missing == [] and df["k"].tolist() == [cfg.vocabulary.k] and df["split"].tolist() == ["full"]
    row = df.iloc[0]
    assert row["diff_images"] == round(100 * (acc["labeled"] - acc["unlabeled"]))
    assert row["both_right"] + row["only_unlabeled_right"] + row["only_labeled_right"] + row["both_wrong"] == 100
    assert 0 <= row["p_value"] <= row["p_holm"] <= 1
    assert row["ci95_low_points"] <= row["diff_points"] <= row["ci95_high_points"]
    saved = pd.read_csv(mcnemar_table_path(cfg))
    assert saved["diff_images"].tolist() == df["diff_images"].tolist()


def test_missing_predictions_and_results_are_reported(cfg):
    with pytest.raises(FileNotFoundError, match="run_experiments"):
        compare_vocabulary_sources(cfg)  # nothing has been run yet
    run_bovw(cfg)  # unlabelled only
    df, missing = compare_vocabulary_sources(cfg, k_values=[cfg.vocabulary.k])
    labeled = copy.deepcopy(cfg)
    labeled.vocabulary.source = "labeled"
    assert df.empty and missing == [run_name(labeled)]
