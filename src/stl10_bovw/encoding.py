"""Bag-of-visual-words encoding (Lecture 12).

Every dense-SIFT descriptor of an image is replaced by the index of its
nearest visual word (hard assignment, Euclidean distance); the image becomes
the k-bin histogram of those indices. This turns a *set* of local descriptors
into one fixed-length vector that an SVM can use.

Why L1 normalisation (the default)?
    It turns counts into word *frequencies* that sum to 1, so images described
    by a different number of patches (other image sizes, extra scales) remain
    comparable. With a fixed dense grid it simply divides by 121, but it keeps
    the representation correct in general and matches the brief.

Optional, off by default:
    * Hellinger / power normalisation: element-wise sqrt of the L1 histogram.
      A linear SVM on sqrt(h) behaves like a Hellinger-kernel SVM and damps
      very frequent words (e.g. flat sky patches).
    * Spatial pyramid (Lazebnik et al. 2006): histograms of the whole image
      plus 2x2 (and 4x4) sub-regions, concatenated with the standard weights,
      adding coarse layout information.
    * Colour histogram (``encoding.color_bins``): each image's global RGB
      histogram appended after the BoVW part. SIFT sees only the grayscale
      image (L5), so without it colour (grass, sky, fur) is lost.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics import pairwise_distances_argmin
from tqdm.auto import tqdm

from .config import EncodingConfig
from .features import DescriptorStore, color_histogram_features, prepare_descriptors
from .vocabulary import Vocabulary

logger = logging.getLogger(__name__)


def assign_words(X: np.ndarray, centers: np.ndarray, batch_size: int = 65_536) -> np.ndarray:
    """Index of the nearest visual word for every descriptor (in batches)."""
    out = np.empty(len(X), dtype=np.int32)
    for start in range(0, len(X), batch_size):
        out[start:start + batch_size] = pairwise_distances_argmin(X[start:start + batch_size], centers)
    return out


def pyramid_weights(levels: int) -> list[float]:
    """Lazebnik et al. (2006) level weights; levels=1 -> [1.0] (plain BoVW)."""
    top = levels - 1
    if top == 0:
        return [1.0]
    return [1.0 / 2**top] + [1.0 / 2 ** (top - level + 1) for level in range(1, levels)]


def pyramid_cells(positions: np.ndarray, image_size: int, levels: int) -> list[np.ndarray]:
    """Cell index of every keypoint at each pyramid level (level l has 2^l x 2^l cells)."""
    cells = []
    for level in range(levels):
        n = 2**level
        cx = np.minimum((positions[:, 0] * n / image_size).astype(np.int64), n - 1)
        cy = np.minimum((positions[:, 1] * n / image_size).astype(np.int64), n - 1)
        cells.append(cy * n + cx)
    return cells


def histogram_dim(k: int, levels: int) -> int:
    return k * sum(4**level for level in range(levels))


def feature_dim(k: int, enc_cfg: EncodingConfig) -> int:
    """Length of the vector the SVM sees: the BoVW part plus the optional colour histogram."""
    return histogram_dim(k, enc_cfg.pyramid_levels) + (enc_cfg.color_bins**3 if enc_cfg.color_bins else 0)


def append_color(vectors: np.ndarray, images: np.ndarray, enc_cfg: EncodingConfig) -> np.ndarray:
    """The full SVM input: BoVW vectors, then each image's global colour histogram if switched on.

    ``images`` are the RGB images the rows of ``vectors`` belong to, in the same order. Training,
    evaluation and the live demo all call this, so the colour part is computed the same way everywhere.
    """
    if not enc_cfg.color_bins:
        return vectors
    colour = color_histogram_features(np.asarray(images), enc_cfg.color_bins)  # L1: sums to 1 per image
    return np.hstack([vectors, colour]).astype(np.float32, copy=False)


def word_histograms(words: np.ndarray, k: int, cells: list[np.ndarray] | None = None,
                    weights: list[float] | None = None) -> np.ndarray:
    """(n_images, n_keypoints) word indices -> (n_images, dim) weighted counts."""
    n_img, n_kp = words.shape
    if not cells:
        cells, weights = [np.zeros(n_kp, dtype=np.int64)], [1.0]
    blocks = []
    for level, (cell, w) in enumerate(zip(cells, weights)):
        n_cells = 4**level  # level l of the pyramid has 2^l x 2^l cells
        n_bins = n_cells * k
        codes = cell[None, :] * k + words  # bin index inside this level
        offsets = (np.arange(n_img, dtype=np.int64) * n_bins)[:, None]
        counts = np.bincount((codes + offsets).ravel(), minlength=n_img * n_bins)
        blocks.append(w * counts.reshape(n_img, n_bins).astype(np.float32))
    return np.concatenate(blocks, axis=1)


def normalize_histograms(H: np.ndarray, method: str = "l1", hellinger: bool = False) -> np.ndarray:
    H = H.astype(np.float32, copy=True)
    if method == "l1":
        H /= np.maximum(H.sum(axis=1, keepdims=True), 1e-12)
    elif method == "l2":
        H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    elif method != "none":
        raise ValueError(f"unknown normalisation {method!r}")
    if hellinger:
        np.sqrt(H, out=H)
    return H


def words_for_descriptors(descriptors: np.ndarray, centers: np.ndarray, use_rootsift: bool) -> np.ndarray:
    """(n_images, n_keypoints, 128) descriptors -> (n_images, n_keypoints) visual-word indices.

    Every patch is replaced by its nearest visual word (hard assignment, L12).
    """
    n_images, n_keypoints = descriptors.shape[:2]
    X = prepare_descriptors(descriptors, use_rootsift)
    return assign_words(X, centers).reshape(n_images, n_keypoints)


def bovw_vectors(words: np.ndarray, k: int, enc_cfg: EncodingConfig, *, positions: np.ndarray,
                 image_size: int) -> np.ndarray:
    """(n_images, n_keypoints) word indices -> the BoVW vectors the SVM sees (float32).

    Training, evaluation and the live demo all call this, so an image is encoded
    the same way everywhere. Each row is normalised on its own, so encoding
    images in batches gives exactly the same vectors as encoding them together.
    """
    levels = enc_cfg.pyramid_levels
    cells = pyramid_cells(positions, image_size, levels) if levels > 1 else None
    weights = pyramid_weights(levels) if levels > 1 else None
    counts = word_histograms(words, k, cells, weights)
    return normalize_histograms(counts, enc_cfg.normalization, enc_cfg.hellinger)


def encode_images(
    store: DescriptorStore,
    rows: np.ndarray,
    vocabulary: Vocabulary,
    enc_cfg: EncodingConfig,
    *,
    positions: np.ndarray,
    image_size: int,
    use_rootsift: bool,
    desc: str = "BoVW encoding",
) -> np.ndarray:
    """BoVW vectors (float32) for the images ``rows`` of a descriptor store."""
    rows = np.asarray(rows, dtype=np.int64)
    k = vocabulary.k
    H = np.empty((len(rows), histogram_dim(k, enc_cfg.pyramid_levels)), dtype=np.float32)
    batch = enc_cfg.batch_images
    with tqdm(total=len(rows), unit="img", desc=f"{desc} (k={k})", mininterval=0.5) as bar:
        for start in range(0, len(rows), batch):
            batch_rows = rows[start:start + batch]
            words = words_for_descriptors(store.get(batch_rows), vocabulary.centers, use_rootsift)
            H[start:start + len(batch_rows)] = bovw_vectors(words, k, enc_cfg, positions=positions,
                                                             image_size=image_size)
            bar.update(len(batch_rows))
    return H
