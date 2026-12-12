"""Shared test fixtures: a tiny synthetic dataset in the exact STL-10 binary format.

The 10 synthetic classes are oriented sinusoidal gratings (0, 18, ..., 162
degrees) with random frequency, phase, tint and noise. Upright dense SIFT
captures gradient orientation, so a working pipeline separates them far above
the 10% chance level, while a broken one (wrong transpose, label offset,
histogram bug) does not. Everything runs in a few seconds, no download needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

try:  # use the source tree if the package was not installed with `pip install -e .`
    import stl10_bovw  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stl10_bovw.config import Config  # noqa: E402

CLASS_NAMES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
SIZE = 96


def make_grating(rng: np.random.Generator, angle_deg: float, size: int = SIZE) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    theta = np.deg2rad(angle_deg)
    freq = rng.uniform(0.07, 0.13)  # cycles per pixel
    phase = rng.uniform(0, 2 * np.pi)
    wave = np.sin(2 * np.pi * freq * (xx * np.cos(theta) + yy * np.sin(theta)) + phase)
    gray = 128 + 70 * wave + rng.normal(0, 12, (size, size))
    tint = rng.uniform(0.7, 1.0, 3)
    return np.clip(gray[..., None] * tint, 0, 255).astype(np.uint8)


def make_split(rng: np.random.Generator, per_class: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(10), per_class)
    rng.shuffle(labels)
    images = np.stack([make_grating(rng, 18.0 * c) for c in labels])
    return images, labels


def write_images(path: Path, images: np.ndarray) -> None:
    """Write (n, y, x, 3) images in STL-10 order: per channel, column-major."""
    with open(path, "wb") as fh:
        for img in images:
            for c in range(3):
                fh.write(np.ascontiguousarray(img[:, :, c]).ravel(order="F").tobytes())


def write_stl10_dataset(data_dir: Path, *, train_per_class: int = 20, test_per_class: int = 10,
                        n_unlabeled: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    raw = data_dir / "raw" / "stl10_binary"
    raw.mkdir(parents=True, exist_ok=True)
    x_train, y_train = make_split(rng, train_per_class)
    x_test, y_test = make_split(rng, test_per_class)
    x_unl, _ = make_split(rng, max(1, n_unlabeled // 10))
    write_images(raw / "train_X.bin", x_train)
    write_images(raw / "test_X.bin", x_test)
    write_images(raw / "unlabeled_X.bin", x_unl)
    (y_train + 1).astype(np.uint8).tofile(raw / "train_y.bin")  # 1..10 on disk
    (y_test + 1).astype(np.uint8).tofile(raw / "test_y.bin")
    (raw / "class_names.txt").write_text("\n".join(CLASS_NAMES) + "\n")
    # 10 stratified folds of half the training set each (they overlap, like STL-10's)
    folds = []
    for _ in range(10):
        fold = np.concatenate([rng.choice(np.flatnonzero(y_train == c), train_per_class // 2, replace=False)
                               for c in range(10)])
        folds.append(np.sort(fold))
    (raw / "fold_indices.txt").write_text("\n".join(" ".join(map(str, f)) for f in folds) + "\n")
    return {"raw": raw, "x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test,
            "x_unl": x_unl, "folds": folds}


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> dict:
    data_dir = tmp_path_factory.mktemp("stl10_synthetic")
    info = write_stl10_dataset(data_dir)
    info["data_dir"] = data_dir
    return info


def tiny_config(data_dir: Path, results_dir: Path, cache_dir: Path | None = None) -> Config:
    """A fast configuration for the synthetic dataset."""
    cfg = Config()
    cfg.experiment_name = "test"
    cfg.seed = 0
    cfg.n_jobs = 1
    cfg.paths.data_dir = str(data_dir)
    cfg.paths.results_dir = str(results_dir)
    cfg.paths.cache_dir = str(cache_dir or (results_dir / "cache"))
    cfg.vocabulary.k = 16
    cfg.vocabulary.k_sweep = [8, 16]
    cfg.vocabulary.n_descriptors = 2000
    cfg.vocabulary.n_unlabeled_images = 200
    cfg.vocabulary.kmeans.batch_size = 1024
    cfg.vocabulary.kmeans.n_init = 1
    cfg.vocabulary.kmeans.max_iter = 50
    cfg.classifier.c_grid = [0.01, 0.1, 1.0]
    cfg.classifier.cv_folds = 3
    cfg.validate()
    return cfg
