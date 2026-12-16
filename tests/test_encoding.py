"""BoVW encoding: nearest-word assignment, L1 histograms, Hellinger, spatial pyramid, colour."""

from __future__ import annotations

import numpy as np

from stl10_bovw import encoding as E
from stl10_bovw.config import EncodingConfig
from stl10_bovw.features import DescriptorStore, DenseSiftParams, grid_positions
from stl10_bovw.utils import atomic_save_npy
from stl10_bovw.vocabulary import Vocabulary


def test_assign_words_matches_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 128)).astype(np.float32)
    C = rng.normal(size=(20, 128)).astype(np.float32)
    brute = np.argmin(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
    np.testing.assert_array_equal(E.assign_words(X, C, batch_size=64), brute)


def test_l1_histograms_count_words_and_sum_to_one():
    words = np.array([[0, 0, 1, 3], [2, 2, 2, 2]])
    counts = E.word_histograms(words, k=4)
    np.testing.assert_array_equal(counts, [[2, 1, 0, 1], [0, 0, 4, 0]])
    H = E.normalize_histograms(counts, "l1")
    np.testing.assert_allclose(H.sum(axis=1), 1.0)
    np.testing.assert_allclose(H[0], [0.5, 0.25, 0.0, 0.25])


def test_hellinger_is_sqrt_of_l1():
    counts = np.array([[4.0, 0.0, 12.0]])
    H = E.normalize_histograms(counts, "l1", hellinger=True)
    np.testing.assert_allclose(H, np.sqrt([[0.25, 0.0, 0.75]]))
    np.testing.assert_allclose(np.linalg.norm(H, axis=1), 1.0, rtol=1e-6)  # unit L2 norm


def test_spatial_pyramid_dimensions_and_consistency():
    params = DenseSiftParams()
    pos = grid_positions(params)
    k = 5
    rng = np.random.default_rng(1)
    words = rng.integers(0, k, size=(3, len(pos)))
    cells = E.pyramid_cells(pos, 96, levels=2)
    assert sorted(np.unique(cells[1]).tolist()) == [0, 1, 2, 3]
    w = E.pyramid_weights(2)
    assert w == [0.5, 0.5] and E.pyramid_weights(1) == [1.0] and E.pyramid_weights(3) == [0.25, 0.25, 0.5]
    H = E.word_histograms(words, k, cells, w)
    assert H.shape == (3, E.histogram_dim(k, 2)) == (3, 5 * k)
    level0 = H[:, :k] / w[0]
    level1 = H[:, k:].reshape(3, 4, k).sum(axis=1) / w[1]
    np.testing.assert_allclose(level0, level1)  # the 4 cells add up to the whole image
    np.testing.assert_allclose(level0.sum(axis=1), len(pos))


def test_encode_images_end_to_end(tmp_path):
    rng = np.random.default_rng(2)
    desc = rng.integers(0, 256, size=(7, 121, 128), dtype=np.uint8)
    atomic_save_npy(tmp_path / "chunk_00000.npy", desc[:4])
    atomic_save_npy(tmp_path / "chunk_00001.npy", desc[4:])
    store = DescriptorStore([tmp_path / "chunk_00000.npy", tmp_path / "chunk_00001.npy"], 7, 4, 121, np.uint8)
    centers = rng.integers(0, 256, size=(10, 128)).astype(np.float32)
    vocab = Vocabulary(centers, {"cache_key": "toy"})
    pos = grid_positions(DenseSiftParams())
    H = E.encode_images(store, np.array([6, 0, 3]), vocab, EncodingConfig(batch_images=2),
                        positions=pos, image_size=96, use_rootsift=False)
    assert H.shape == (3, 10)
    np.testing.assert_allclose(H.sum(axis=1), 1.0, rtol=1e-6)
    expected = np.bincount(E.assign_words(desc[6].astype(np.float32), centers), minlength=10) / 121
    np.testing.assert_allclose(H[0], expected, rtol=1e-6)


def test_colour_histogram_is_appended_only_when_switched_on():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (3, 96, 96, 3), dtype=np.uint8)
    bovw = rng.random((3, 10)).astype(np.float32)
    assert E.append_color(bovw, images, EncodingConfig()) is bovw  # off by default, as in the brief
    enc = EncodingConfig(color_bins=4)
    X = E.append_color(bovw, images, enc)
    assert X.shape == (3, E.feature_dim(10, enc)) == (3, 10 + 4**3) and X.dtype == np.float32
    np.testing.assert_array_equal(X[:, :10], bovw)  # the BoVW part is untouched
    np.testing.assert_allclose(X[:, 10:].sum(axis=1), 1.0, rtol=1e-6)  # the colour part is L1-normalised
    red = np.zeros((1, 96, 96, 3), dtype=np.uint8)
    red[..., 0] = 255  # pure red: every pixel in the bin (R, G, B) = (3, 0, 0) of 4 x 4 x 4
    colour = E.append_color(np.zeros((1, 0), dtype=np.float32), red, enc)[0]
    assert colour[(3 * 4 + 0) * 4 + 0] == 1.0 and colour.sum() == 1.0
