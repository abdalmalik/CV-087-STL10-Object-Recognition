"""The improved model's encoding upgrades: mirror images without new SIFT, soft votes, max pooling,
the fast nearest-word search, and why TF-IDF would change nothing."""

from __future__ import annotations

import numpy as np
import pytest

from stl10_bovw.config import ClassifierConfig, EncodingConfig
from stl10_bovw.classifier import make_linear_pipeline
from stl10_bovw.encoding import (WordVotes, bovw_vectors, nearest_words, pool_votes, pyramid_cells, pyramid_weights,
                                 soft_weights, vote_scale, word_histograms, word_votes)
from stl10_bovw.features import (DenseSiftParams, compute_dense_sift, grid_positions, make_keypoints,
                                 mirror_descriptors, mirror_positions)

from conftest import make_grating


def _natural_ish(rng: np.random.Generator, size: int = 96) -> np.ndarray:
    """Smooth random blobs plus a grating: gradients in every direction, nothing symmetric."""
    small = rng.uniform(0, 255, (12, 12, 3)).astype(np.float32)
    import cv2

    blobs = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    return np.clip(0.6 * blobs + 0.4 * make_grating(rng, rng.uniform(0, 180)), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Mirror images from the cached descriptors
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("patch_sizes", [(16,), (12, 16, 24, 32)])
def test_mirrored_descriptors_equal_the_sift_of_the_mirror_image(patch_sizes):
    """SIFT of a left-right mirrored patch is a fixed rearrangement of the patch's 128 numbers: the 4 x 4
    cells swap columns and every gradient direction is reflected. OpenCV's own SIFT of the mirror image
    agrees (up to rounding of a value by 1 in a few cases)."""
    import cv2

    params = DenseSiftParams(step=8, patch_sizes=patch_sizes)
    positions = grid_positions(params)
    sift = cv2.SIFT_create(sigma=params.sigma)
    rng = np.random.default_rng(3)
    exact, total = 0, 0
    for _ in range(4):
        image = _natural_ish(rng)
        desc = compute_dense_sift(image, params, sift, make_keypoints(positions))
        flipped = compute_dense_sift(np.ascontiguousarray(image[:, ::-1]), params, sift,
                                     make_keypoints(mirror_positions(positions, 96)))
        diff = np.abs(mirror_descriptors(desc).astype(np.int16) - flipped.astype(np.int16))
        assert diff.max() <= 1
        exact += int(np.sum(diff == 0))
        total += diff.size
    assert exact / total > 0.999
    # Without the rearrangement the descriptors would not match at all.
    assert np.mean(desc == flipped) < 0.5


def test_mirroring_twice_changes_nothing():
    desc = np.random.default_rng(0).integers(0, 256, (3, 7, 128), dtype=np.uint8)
    np.testing.assert_array_equal(mirror_descriptors(mirror_descriptors(desc)), desc)
    positions = grid_positions(DenseSiftParams(step=4, patch_sizes=(12, 32)))
    np.testing.assert_array_equal(mirror_positions(mirror_positions(positions, 96), 96), positions)
    # The mirrored grid lies inside the image, with the same patch sizes.
    m = mirror_positions(positions, 96)
    assert m[:, 0].min() >= positions[:, 0].min() - 1 and m[:, 0].max() <= 95
    np.testing.assert_array_equal(m[:, 2], positions[:, 2])


# --------------------------------------------------------------------------- #
# Nearest visual words
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("m", [1, 3, 50])
def test_nearest_words_equal_a_brute_force_search(m):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 100, (5000, 128)).astype(np.float32)
    C = rng.uniform(0, 100, (50, 128)).astype(np.float32)
    d2_true = ((X.astype(np.float64)[:, None, :] - C.astype(np.float64)[None]) ** 2).sum(-1)
    order = np.argsort(d2_true, axis=1, kind="stable")[:, :m]
    results = []
    for threads in (1, 4):
        idx, d2 = nearest_words(X, C, m, batch_size=700, n_threads=threads)
        assert idx.shape == d2.shape == (len(X), m)
        np.testing.assert_allclose(d2, np.take_along_axis(d2_true, idx, axis=1), rtol=1e-4)  # their distances
        np.testing.assert_allclose(d2, np.take_along_axis(d2_true, order, axis=1), rtol=1e-4)  # the m smallest
        assert np.all(np.diff(d2, axis=1) >= 0)  # nearest first
        assert np.mean(idx == order) > 0.99  # the same words, apart from near-ties that float32 may swap
        assert np.all(idx[:, 0] == order[:, 0])  # the nearest word is always found
        results.append(idx)
    np.testing.assert_array_equal(results[0], results[1])  # threads change nothing


# --------------------------------------------------------------------------- #
# Soft votes and max pooling
# --------------------------------------------------------------------------- #
def test_soft_weights():
    d2 = np.array([[10.0, 10.0, 30.0], [0.0, 50.0, 100.0]])
    w = soft_weights(d2, beta=1.0, scale=20.0)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(w[0, 0], w[0, 1])  # equally near: equal votes
    assert w[1, 0] > w[1, 1] > w[1, 2]  # nearer word, larger vote
    np.testing.assert_allclose(w[1], np.exp([0, -2.5, -5]) / np.exp([0, -2.5, -5]).sum(), rtol=1e-6)
    np.testing.assert_allclose(soft_weights(d2, beta=0.0, scale=1.0), 1 / 3)  # beta = 0: one third each
    assert soft_weights(d2, beta=1e4, scale=1.0)[1, 0] == pytest.approx(1.0)  # large beta: the nearest word only


def test_hard_votes_pool_to_exactly_the_plain_histogram():
    rng = np.random.default_rng(2)
    k, P = 12, 40
    words = rng.integers(0, k, (6, P))
    positions = rng.uniform(0, 96, (P, 3)).astype(np.float32)
    cells, weights = pyramid_cells(positions, 96, 2), pyramid_weights(2)
    plain = word_histograms(words, k, cells, weights)
    np.testing.assert_array_equal(pool_votes(WordVotes.hard(words), k, cells, weights, "sum"), plain)
    # The general weighted path (a second word with vote 0) gives the same histogram.
    padded = WordVotes(np.stack([words, (words + 1) % k], axis=-1),
                       np.stack([np.ones(words.shape), np.zeros(words.shape)], axis=-1).astype(np.float32))
    np.testing.assert_allclose(pool_votes(padded, k, cells, weights, "sum"), plain)
    # And the soft encoding's hard setting still goes through the brief's code path.
    enc = EncodingConfig(pyramid_levels=2)
    np.testing.assert_array_equal(bovw_vectors(words, k, enc, positions=positions, image_size=96),
                                  bovw_vectors(WordVotes.hard(words), k, enc, positions=positions, image_size=96))


def test_sum_and_max_pooling_by_hand():
    # One image, three patches: two vote for word 0 (0.7 and 0.4), one splits 0.6 / 0.4 over words 1 and 0.
    votes = WordVotes(np.array([[[0, 2], [0, 1], [1, 0]]]), np.array([[[0.7, 0.3], [0.4, 0.6], [0.6, 0.4]]]))
    np.testing.assert_allclose(pool_votes(votes, 3, pooling="sum"), [[1.5, 1.2, 0.3]])
    np.testing.assert_allclose(pool_votes(votes, 3, pooling="max"), [[0.7, 0.6, 0.3]])


def test_soft_votes_from_descriptors():
    rng = np.random.default_rng(4)
    centers = rng.uniform(0, 100, (20, 128)).astype(np.float32)
    desc = rng.uniform(0, 100, (3, 11, 128)).astype(np.float32)
    enc = EncodingConfig(assignment="soft", soft_neighbors=4, soft_beta=5.0)
    scale = vote_scale(None, centers)
    votes = word_votes(desc, centers, enc, use_rootsift=False, scale=scale)
    assert votes.words.shape == votes.weights.shape == (3, 11, 4)
    np.testing.assert_allclose(votes.weights.sum(-1), 1.0, rtol=1e-5)
    hard = word_votes(desc, centers, EncodingConfig(), use_rootsift=False, scale=1.0)
    np.testing.assert_array_equal(votes.nearest, hard.nearest)  # the first vote goes to the nearest word
    assert vote_scale({"wcss_per_descriptor": 123.0}, centers) == 123.0  # a real vocabulary's own scale


# --------------------------------------------------------------------------- #
# TF-IDF: a constant weight per visual word, which the SVM's standardisation removes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("center", [True, False])
def test_tfidf_weighting_gives_the_same_svm(center):
    rng = np.random.default_rng(5)
    n, k = 150, 25
    y = np.repeat(np.arange(3), n // 3)
    counts = rng.poisson(lam=1.0 + 2.0 * (np.arange(k)[None, :] % 3 == y[:, None]), size=(n, k)).astype(np.float64)
    counts[np.arange(k) % n, np.arange(k)] = 0  # every word is missing from at least one image: idf > 0
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    idf = np.log(n / np.maximum((counts > 0).sum(axis=0), 1))  # Sivic & Zisserman (2003)
    assert np.all(idf > 0)
    cfg = ClassifierConfig(center=center, max_iter=20000)
    plain = make_linear_pipeline(cfg, seed=0).set_params(svm__C=0.1).fit(tf, y)
    tfidf = make_linear_pipeline(cfg, seed=0).set_params(svm__C=0.1).fit(tf * idf, y)
    np.testing.assert_allclose(tfidf.decision_function(tf * idf), plain.decision_function(tf), atol=1e-5)


# --------------------------------------------------------------------------- #
# Vocabulary sampling reads only the patches it uses
# --------------------------------------------------------------------------- #
def test_reading_only_some_patches_gives_the_same_descriptors(tmp_path):
    from stl10_bovw.features import DescriptorStore

    rng = np.random.default_rng(6)
    data = rng.integers(0, 256, (7, 9, 128), dtype=np.uint8)  # 7 images, 9 patches each, in chunks of 4
    paths = []
    for c, start in enumerate(range(0, 7, 4)):
        paths.append(tmp_path / f"chunk_{c:05d}.npy")
        np.save(paths[-1], data[start:start + 4])
    store = DescriptorStore(paths, n_images=7, chunk_size=4, n_keypoints=9, dtype=np.uint8)
    rows = np.array([6, 0, 3, 5, 3])
    patches = np.argsort(rng.random((len(rows), 9)), axis=1)[:, :4]
    expected = np.take_along_axis(store.get(rows), patches[:, :, None], axis=1)
    np.testing.assert_array_equal(store.get_patches(rows, patches), expected)
    np.testing.assert_array_equal(expected, data[rows[:, None], patches])
    with pytest.raises(IndexError):
        store.get_patches(np.array([7]), patches[:1])
