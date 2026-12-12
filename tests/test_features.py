"""Dense SIFT: grid, patch support, uint8 storage, RootSIFT, caching, parallelism."""

from __future__ import annotations

import cv2
import numpy as np

from stl10_bovw import features as F


def noise_image(seed: int, size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, (size, size), dtype=np.uint8), (0, 0), 1.0)


def test_grid_has_121_patches_inside_the_image():
    params = F.DenseSiftParams(step=8, patch_sizes=(16,))
    pos = F.grid_positions(params)
    assert pos.shape == (121, 3) and params.n_keypoints == 121
    assert pos[:, 0].min() == 8 and pos[:, 0].max() == 88  # patch fits: 88 + 8 = 96
    assert set(np.unique(pos[:, 1])) == set(range(8, 89, 8))
    multi = F.DenseSiftParams(step=8, patch_sizes=(16, 32))
    assert multi.n_keypoints == 121 + 81  # 32 px patches: centres 16..80 -> 9 x 9


def test_descriptors_shape_and_lossless_uint8():
    params = F.DenseSiftParams()
    d = F.compute_dense_sift(noise_image(0), params)
    assert d.shape == (121, 128) and d.dtype == np.float32
    assert d.min() >= 0 and d.max() <= 255 and np.array_equal(d, np.rint(d))
    assert F.probe_descriptor_dtype(params) == np.uint8
    norms = np.linalg.norm(d, axis=1)
    assert np.all(norms > 400) and np.all(norms < 530)  # unit vector x 512 (Lecture 5 normalisation)


def _descriptor_at_centre(img: np.ndarray, kp_size: float) -> np.ndarray:
    sift = cv2.SIFT_create()
    _, d = sift.compute(img, [cv2.KeyPoint(64.0, 64.0, kp_size, 0.0)])
    return d[0]


def test_patch_size_means_descriptor_support():
    """A 16 px patch must only depend on pixels near the keypoint.

    Support = 16 px window + interpolation margin (2 px) + gradient (1 px) +
    SIFT's base blur (~6 px): pixels farther than ~20 px from the centre must not
    matter. With the naive KeyPoint(size=16) the window would be 96 px wide.
    """
    base = noise_image(1, size=128)
    other = noise_image(2, size=128)
    outside = base.copy()
    mask = np.ones_like(base, dtype=bool)
    mask[64 - 20:64 + 20, 64 - 20:64 + 20] = False
    outside[mask] = other[mask]  # change everything farther than 20 px from the centre
    inside = base.copy()
    inside[60:68, 60:68] = other[60:68, 60:68]  # change the centre

    size = 16 / F.SIFT_WINDOW_FACTOR
    d0 = _descriptor_at_centre(base, size)
    np.testing.assert_array_equal(d0, _descriptor_at_centre(outside, size))
    assert np.abs(d0 - _descriptor_at_centre(inside, size)).sum() > 0
    # the trap the conversion avoids: size=16 describes a 96 px window
    assert np.abs(_descriptor_at_centre(base, 16.0) - _descriptor_at_centre(outside, 16.0)).sum() > 0


def test_rootsift_rows_have_unit_l2_norm():
    d = F.compute_dense_sift(noise_image(3), F.DenseSiftParams()).astype(np.uint8)
    r = F.rootsift(d)
    assert r.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(F.prepare_descriptors(d[None], use_rootsift=True), r)


def test_cache_key_changes_with_parameters():
    a = F.DenseSiftParams()
    assert a.cache_key() == F.DenseSiftParams().cache_key()
    assert a.cache_key() != F.DenseSiftParams(step=4).cache_key()
    assert a.cache_key() != F.DenseSiftParams(patch_sizes=(16, 24)).cache_key()
    assert a.cache_key() != F.DenseSiftParams(sigma=1.0).cache_key()


def test_cached_dense_sift_roundtrip_and_reuse(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (30, 96, 96, 3), dtype=np.uint8)
    src = F.ArrayImages(images)
    params = F.DenseSiftParams()
    order = rng.permutation(30)
    store = F.cached_dense_sift(src, order, 20, params, tmp_path, "toy", chunk_size=8, n_jobs=1)
    assert len(store) == 20 and store.dtype == np.uint8
    rows = np.array([0, 9, 19, 3])
    got = store.get(rows)
    for r, desc in zip(rows, got):
        np.testing.assert_array_equal(desc, F.compute_dense_sift(images[order[r]], params).astype(np.uint8))

    # Second call must load from disk without extracting anything.
    def boom(*args, **kwargs):
        raise AssertionError("features were recomputed instead of loaded from the cache")

    monkeypatch.setattr(F, "_extract_batch", boom)
    again = F.cached_dense_sift(src, order, 16, params, tmp_path, "toy", chunk_size=8, n_jobs=1)
    np.testing.assert_array_equal(again.get(np.arange(16)), store.get(np.arange(16)))


def test_parallel_extraction_matches_serial(tmp_path):
    rng = np.random.default_rng(1)
    src = F.ArrayImages(rng.integers(0, 256, (12, 96, 96, 3), dtype=np.uint8))
    params = F.DenseSiftParams()
    order = np.arange(12)
    serial = F.cached_dense_sift(src, order, 12, params, tmp_path / "a", "x", chunk_size=6, n_jobs=1)
    parallel = F.cached_dense_sift(src, order, 12, params, tmp_path / "b", "x", chunk_size=6, n_jobs=2)
    np.testing.assert_array_equal(serial.get(order), parallel.get(order))


def test_baseline_features():
    rng = np.random.default_rng(2)
    images = rng.integers(0, 256, (5, 96, 96, 3), dtype=np.uint8)
    tiny = F.tiny_image_features(images, size=32)
    assert tiny.shape == (5, 1024) and tiny.min() >= 0 and tiny.max() <= 1
    hist = F.color_histogram_features(images, bins=8)
    assert hist.shape == (5, 512)
    np.testing.assert_allclose(hist.sum(axis=1), 1.0, rtol=1e-6)
