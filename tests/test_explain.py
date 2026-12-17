"""Why did the model choose this class? The evidence must add up exactly to the SVM's score."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from stl10_bovw import data as D
from stl10_bovw.config import EncodingConfig
from stl10_bovw.demo import classify_images, load_trained_model
from stl10_bovw.encoding import WordVotes, bovw_vectors, nearest_words
from stl10_bovw.explain import (_bovw_shares, build_word_atlas, class_evidence, crop_patch, evidence_map,
                                linear_parts, word_importance)
from stl10_bovw.features import DenseSiftParams, grid_positions, prepare_descriptors
from stl10_bovw.pipeline import feature_stores, output_paths, run_bovw, run_name

from conftest import tiny_config


def v2_config(data_dir, root):
    """A small model with every upgrade of configs/improved_v2.yaml."""
    cfg = tiny_config(data_dir, root / "results", root / "cache")
    cfg.experiment_name = "v2"
    cfg.features.step, cfg.features.patch_sizes = 16, [16, 32]  # 61 patches, to stay fast
    enc = cfg.encoding
    enc.assignment, enc.soft_neighbors, enc.soft_beta, enc.pooling, enc.normalization = "soft", 3, 5.0, "max", "l2"
    enc.pyramid_levels, enc.color_bins = 2, 4
    cfg.classifier.center, cfg.classifier.calibrate, cfg.classifier.n_jobs = False, True, 1
    cfg.augmentation.mirror_train = cfg.augmentation.mirror_test = True
    cfg.validate()
    return cfg


@pytest.fixture(scope="module")
def trained_v2(synthetic_dataset, tmp_path_factory):
    cfg = v2_config(synthetic_dataset["data_dir"], tmp_path_factory.mktemp("explain_v2"))
    run_bovw(cfg)
    return cfg


@pytest.fixture(scope="module")
def trained_main(synthetic_dataset, tmp_path_factory):
    root = tmp_path_factory.mktemp("explain_main")
    cfg = tiny_config(synthetic_dataset["data_dir"], root / "results", root / "cache")
    run_bovw(cfg)
    return cfg


def _check_evidence(cfg, n_images=6):
    model = load_trained_model(output_paths(cfg, run_name(cfg))["model"])
    raw = D.raw_dir_for(cfg.data_dir)
    images = D.STL10Images(raw, "test").get(np.arange(n_images))
    result = classify_images(model, images)
    positions = grid_positions(model.params)
    for i in range(n_images):
        mirror = {}
        if model.mirror_test:
            mirror = dict(x_mirror=result.histograms_mirror[i], votes_mirror=result.votes_mirror.take(i))
        for c in range(len(model.class_names)):
            ev = class_evidence(model.classifier, c, result.histograms[i], result.votes.take(i), model.k,
                                model.encoding, positions, model.params.image_size, **mirror)
            # patches + colour + constant = the SVM's score, exactly (up to float rounding)
            assert ev.score == pytest.approx(float(result.scores[i, c]), rel=1e-4, abs=1e-6)
            assert ev.patch.sum() + ev.colour + ev.constant == pytest.approx(ev.score)
            assert ev.word.sum() == pytest.approx(ev.patch.sum(), rel=1e-6, abs=1e-9)  # the same evidence by word
            assert ev.patch.shape == (len(positions),) and ev.word.shape == (model.k,)
            pairs = ev.pair.sum() + (ev.pair_mirror.sum() if ev.pair_mirror is not None else 0.0)
            assert pairs == pytest.approx(ev.patch.sum(), rel=1e-6, abs=1e-9)
    return model, result


def test_evidence_adds_up_to_the_score_of_the_improved_model(trained_v2):
    model, result = _check_evidence(trained_v2)
    assert model.encoding.pooling == "max" and model.mirror_test and model.has_probabilities
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, rtol=1e-6)


def test_evidence_adds_up_to_the_score_of_the_main_model(trained_main):
    model, _ = _check_evidence(trained_main)
    assert model.encoding.assignment == "hard" and not model.mirror_test and not model.has_probabilities


@pytest.mark.parametrize("pooling,normalization", [("sum", "l1"), ("max", "l2"), ("sum", "none")])
def test_patch_shares_add_up_for_any_pooling(pooling, normalization):
    rng = np.random.default_rng(0)
    k, m = 9, 3
    positions = grid_positions(DenseSiftParams(step=16, patch_sizes=(16, 32)))
    P = len(positions)
    words = np.stack([rng.permutation(k)[:m] for _ in range(P)])[None]  # (1, P, m), distinct per patch
    weights = rng.dirichlet(np.ones(m), size=P).astype(np.float32)[None]
    weights[0, :5] = [1.0, 0.0, 0.0]  # some patches with a single vote, as with hard assignment
    votes = WordVotes(words, weights)
    enc = EncodingConfig(pooling=pooling, normalization=normalization, pyramid_levels=2)
    x = bovw_vectors(votes, k, enc, positions=positions, image_size=96)[0].astype(np.float64)
    a = rng.normal(size=x.shape)
    patch, word, pair = _bovw_shares(votes.take(0), x, a, k, enc, positions, 96)
    assert patch.sum() == pytest.approx(float(a @ x), rel=1e-5)
    assert word.sum() == pytest.approx(float(a @ x), rel=1e-5)
    np.testing.assert_allclose(pair.sum(axis=1), patch)
    for w in range(k):  # a word's share = the shares of the votes for it
        assert pair[votes.words[0] == w].sum() == pytest.approx(word[w], abs=1e-9)


def test_evidence_map_keeps_the_total():
    positions = grid_positions(DenseSiftParams(step=8, patch_sizes=(16, 32)))
    share = np.random.default_rng(1).normal(size=len(positions))
    emap = evidence_map(share, positions, 96)
    assert emap.shape == (96, 96)
    assert emap.sum() == pytest.approx(share.sum())  # every patch lies inside the image
    one = np.zeros(len(positions))
    one[0] = 1.0  # the first 16 px patch, centred at (8, 8): pixels 0..15
    emap = evidence_map(one, positions, 96)
    assert np.allclose(emap[:16, :16], 1 / 256) and np.allclose(emap[16:, :], 0) and np.allclose(emap[:, 16:], 0)


def test_word_atlas_shows_patches_of_each_word(trained_v2):
    payload = joblib.load(output_paths(trained_v2, run_name(trained_v2))["model"])
    entry = payload["models"][0]
    atlas, centers = entry["atlas"], np.asarray(entry["vocabulary"])
    k = len(centers)
    assert atlas.shape == (k, 6, 2) and atlas.dtype == np.int32
    _, train_store, _, _ = feature_stores(trained_v2, D.raw_dir_for(trained_v2.data_dir), need_unlabeled=False)
    n_found = 0
    for w in range(k):
        valid = atlas[w, :, 0] >= 0
        rows = atlas[w, valid, 0]
        assert len(set(rows.tolist())) == len(rows)  # one example per image
        assert np.all(atlas[w, ~valid] == -1) and not np.any(np.diff(valid.astype(int)) > 0)  # padding at the end
        for row, patch in atlas[w, valid]:
            desc = prepare_descriptors(train_store.get(np.array([row]))[:, patch], False)
            assert nearest_words(desc, centers, 1)[0][0, 0] == w  # the example really falls on word w
            n_found += 1
    assert n_found > 0


def test_build_word_atlas_by_hand(trained_v2):
    """Examples are sorted nearest first, and only the chosen training rows are used."""
    _, train_store, _, _ = feature_stores(trained_v2, D.raw_dir_for(trained_v2.data_dir), need_unlabeled=False)
    rng = np.random.default_rng(2)
    centers = prepare_descriptors(train_store.get(np.arange(4)), False)[rng.choice(4 * 61, 5, replace=False)]
    rows = np.arange(10, 30)
    atlas = build_word_atlas(train_store, rows, centers, use_rootsift=False, n_examples=4, n_images=20)
    used = atlas[..., 0][atlas[..., 0] >= 0]
    assert used.size and np.all(np.isin(used, rows))
    for w in range(len(centers)):
        d = [float(((prepare_descriptors(train_store.get(np.array([r]))[:, p], False) - centers[w]) ** 2).sum())
             for r, p in atlas[w] if r >= 0]
        assert d == sorted(d)


def test_crop_patch():
    image = np.arange(96 * 96 * 3, dtype=np.int64).reshape(96, 96, 3).astype(np.uint8)
    patch = crop_patch(image, np.array([8.0, 8.0, 16.0]), out_size=16)
    np.testing.assert_array_equal(patch, image[:16, :16])
    assert crop_patch(image, np.array([80.0, 87.5, 32.0])).shape == (32, 32, 3)  # clipped to the image


def test_only_linear_models_are_explained(trained_v2):
    model = load_trained_model(output_paths(trained_v2, run_name(trained_v2))["model"])
    A, b = linear_parts(model.classifier)
    assert A.shape == (10, model.classifier.named_steps["svm"].coef_.shape[1]) and b.shape == (10,)
    assert word_importance(model.classifier, model.k, model.encoding).shape == (10, model.k)
    from sklearn.kernel_approximation import AdditiveChi2Sampler
    from sklearn.svm import LinearSVC

    chi2 = Pipeline([("chi2map", AdditiveChi2Sampler()), ("svm", LinearSVC())])
    assert linear_parts(chi2) is None and word_importance(chi2, 4, EncodingConfig()) is None
