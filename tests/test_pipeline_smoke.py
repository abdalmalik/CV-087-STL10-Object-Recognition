"""End-to-end smoke tests on the synthetic STL-10-format dataset."""

from __future__ import annotations

import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from stl10_bovw import data as D
from stl10_bovw.pipeline import (RESULTS_TABLE, feature_stores, output_paths, run_baseline, run_bovw,
                                 run_name, run_sweep)
from stl10_bovw.vocabulary import build_vocabulary, descriptors_per_image

from conftest import tiny_config


@pytest.fixture()
def cfg(synthetic_dataset, tmp_path):
    return tiny_config(synthetic_dataset["data_dir"], tmp_path / "results", tmp_path / "cache")


def test_fair_vocabularies_use_identical_budgets(cfg, synthetic_dataset):
    raw = synthetic_dataset["raw"]
    params, train_store, _, unl_store = feature_stores(cfg, raw, need_unlabeled=True)
    common = dict(k=12, vocab_cfg=cfg.vocabulary, use_rootsift=False, feature_key=params.cache_key(),
                  seed=cfg.seed, cache_dir=cfg.cache_dir)
    unl = build_vocabulary("unlabeled", unl_store, np.arange(len(unl_store)), **common)
    lab = build_vocabulary("labeled", train_store, np.arange(len(train_store)), **common)
    for vocab in (unl, lab):
        assert vocab.centers.shape == (12, 128)
        assert vocab.meta["n_descriptors"] == cfg.vocabulary.n_descriptors
    assert unl.meta["kmeans"] == lab.meta["kmeans"] and unl.meta["seed"] == lab.meta["seed"]
    assert unl.meta["source"] != lab.meta["source"]
    # cached: building again returns the saved vocabulary
    np.testing.assert_array_equal(build_vocabulary("labeled", train_store, np.arange(len(train_store)),
                                                   **common).centers, lab.centers)


def test_too_many_descriptors_is_a_clear_error():
    assert descriptors_per_image(100_000, 1_000, 121) == 100
    with pytest.raises(ValueError, match="n_descriptors"):
        descriptors_per_image(200_000, 1_000, 121)


def test_run_bovw_full_protocol(cfg):
    result = run_bovw(cfg)
    assert result["accuracy_mean"] > 0.4, "far above the 10% chance level on easy synthetic classes"
    assert result["n_splits"] == 1 and np.isnan(result["accuracy_std"])
    assert sum(map(sum, result["confusion_matrix"])) == 100
    paths = output_paths(cfg, run_name(cfg))
    for key in ("metrics", "cm_png", "cm_csv", "cm_norm_csv", "predictions", "model"):
        assert paths[key].exists(), key
    saved = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert saved["config"]["vocabulary"]["k"] == cfg.vocabulary.k
    assert "numpy" in saved["versions"] and saved["accuracy_std"] is None
    model = joblib.load(paths["model"])
    assert model["models"][0]["vocabulary"].shape == (cfg.vocabulary.k, 128)
    table = pd.read_csv(cfg.results_dir / "tables" / RESULTS_TABLE)
    assert table["run_name"].tolist() == [run_name(cfg)]
    # A single vocabulary size is no curve: the accuracy-vs-k figure needs at least two values of k.
    assert not (cfg.results_dir / "figures" / "accuracy_vs_k.png").exists()


def test_run_bovw_folds_with_labeled_vocabulary(cfg):
    cfg.data.protocol = "folds"
    cfg.data.folds = [0, 1]
    cfg.vocabulary.source = "labeled"
    result = run_bovw(cfg)
    assert result["n_splits"] == 2 and np.isfinite(result["accuracy_std"])
    keys = {m["vocabulary"]["cache_key"] for m in result["per_split"]}
    assert len(keys) == 2, "each fold builds its own labelled vocabulary"
    assert all(m["vocabulary"]["n_images"] == 100 for m in result["per_split"])


def test_run_baseline(cfg):
    cfg.baseline.tiny_size = 16  # 256-D pixels keep the test fast
    result = run_baseline(cfg)
    assert result["accuracy_mean"] > 0.1 and result["feature_dim"] == 256
    assert output_paths(cfg, "test_baseline_tiny_image_full")["metrics"].exists()
    cfg.baseline.features = "color_hist"
    assert run_baseline(cfg)["feature_dim"] == 512


def test_run_sweep_writes_table_and_plot(cfg):
    df = run_sweep(cfg, ["unlabeled", "labeled"], [8, 16])
    assert len(df) == 4 and set(df["source"]) == {"unlabeled", "labeled"}
    assert (cfg.results_dir / "figures" / "accuracy_vs_k.png").exists()
    # --skip-existing reuses the finished runs
    before = {p.name: p.stat().st_mtime_ns for p in (cfg.results_dir / "metrics").glob("*.json")}
    run_sweep(copy.deepcopy(cfg), ["unlabeled", "labeled"], [8, 16], skip_existing=True)
    after = {p.name: p.stat().st_mtime_ns for p in (cfg.results_dir / "metrics").glob("*.json")}
    assert before == after


def test_subsets_are_respected(cfg, synthetic_dataset):
    cfg.data.train_per_class = 5
    cfg.data.test_per_class = 3
    cfg.vocabulary.source = "labeled"
    cfg.vocabulary.n_descriptors = 1000
    cfg.classifier.cv_folds = 2
    result = run_bovw(cfg)
    assert result["per_split"][0]["n_train"] == 50 and result["per_split"][0]["n_test"] == 30
    assert D.load_labels(synthetic_dataset["raw"], "test").shape == (100,)
