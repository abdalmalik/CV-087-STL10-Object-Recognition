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
    * Soft assignment (``encoding.assignment: soft``): a patch that lies between
      two visual words is a poor fit for either, yet hard assignment gives all
      its vote to one of them. Soft assignment ("localised soft assignment",
      Liu, Wang & Liu, ICCV 2011; van Gemert et al. 2010) splits the vote over
      the patch's m nearest words with weights exp(-beta * (d_j^2 - d_1^2) / s),
      d_j = distance to the j-th nearest word, s = the vocabulary's mean squared
      distance from a descriptor to its nearest word (the k-means WCSS per
      descriptor, L12). The weights of a patch sum to 1, like one hard vote.
    * Max pooling (``encoding.pooling: max``): instead of adding up the votes
      for a word in a region (a histogram), keep the strongest single vote: "is
      this word clearly present here?" (Boureau, Ponce & LeCun, ICML 2010).

Why there is no TF-IDF option
    TF-IDF multiplies each visual word's value by a constant idf_j =
    log(N / n_j), which is positive unless the word occurs in every image. The
    linear SVM's ``StandardScaler`` divides every feature by its standard
    deviation over the training images, which cancels any positive constant
    factor per feature, so TF-IDF would give exactly the same SVM
    (``tests/test_encoding_upgrades.py`` checks this, with and without
    centring). The pyramid's level weights (1/2 and 1/2 for two levels) mostly
    cancel the same way; they keep an effect through the per-image
    normalisation with three levels, and for the chi-square kernels, which see
    unstandardised histograms.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from .config import EncodingConfig
from .features import (DescriptorStore, color_histogram_features, mirror_descriptors, mirror_positions,
                       prepare_descriptors)
from .vocabulary import Vocabulary

logger = logging.getLogger(__name__)


def assign_words(X: np.ndarray, centers: np.ndarray, batch_size: int = 65_536) -> np.ndarray:
    """Index of the nearest visual word for every descriptor (in batches)."""
    out = np.empty(len(X), dtype=np.int32)
    for start in range(0, len(X), batch_size):
        out[start:start + batch_size] = pairwise_distances_argmin(X[start:start + batch_size], centers)
    return out


def nearest_words(X: np.ndarray, centers: np.ndarray, m: int, batch_size: int = 2048,
                  n_threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The ``m`` nearest visual words of every descriptor, nearest first: (indices, squared distances).

    Squared distances come from ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, so one matrix product per batch
    does the work. Batches run in parallel threads (NumPy releases the GIL for the product and for
    ``argpartition``), each with a single-threaded BLAS, so the speed does not depend on OMP_NUM_THREADS.
    Memory: each thread holds a (batch_size, k) block of distances and its argpartition, ~50 MB for k = 2000.
    """
    X = np.asarray(X, dtype=np.float32)
    C = np.ascontiguousarray(centers, dtype=np.float32)
    k = len(C)
    m = min(int(m), k)
    c2 = np.einsum("ij,ij->i", C, C)
    idx = np.empty((len(X), m), dtype=np.int32)
    d2 = np.empty((len(X), m), dtype=np.float32)

    def work(start: int) -> None:
        x = X[start:start + batch_size]
        D = x @ C.T  # (b, k): x.c
        D *= -2.0
        D += c2  # ||c||^2 - 2 x.c  (||x||^2 is the same for every word, added below)
        part = np.argpartition(D, m - 1, axis=1)[:, :m] if m < k else np.tile(np.arange(k), (len(x), 1))
        vals = np.take_along_axis(D, part, axis=1)
        order = np.argsort(vals, axis=1, kind="stable")
        idx[start:start + len(x)] = np.take_along_axis(part, order, axis=1)
        x2 = np.einsum("ij,ij->i", x, x)
        d2[start:start + len(x)] = np.maximum(np.take_along_axis(vals, order, axis=1) + x2[:, None], 0.0)

    starts = range(0, len(X), batch_size)
    threads = min(n_threads or min(12, os.cpu_count() or 1), len(starts))
    # Single-threaded BLAS in every case: each batch is then computed with the same arithmetic whatever
    # the number of threads, so the votes do not depend on the machine's thread settings.
    with threadpool_limits(limits=1, user_api="blas"):
        if threads <= 1:
            for s in starts:
                work(s)
        else:
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(work, starts))
    return idx, d2


@dataclass
class WordVotes:
    """How the patches of a batch of images vote for visual words (L12).

    Hard assignment: every patch gives one vote (weight 1) to its nearest word, so m = 1.
    Soft assignment: every patch splits its vote over its m nearest words (weights sum to 1).
    """

    words: np.ndarray  # (n_images, n_patches, m) word indices, nearest first
    weights: np.ndarray  # (n_images, n_patches, m) vote weights

    @property
    def nearest(self) -> np.ndarray:
        """(n_images, n_patches): the nearest word of every patch (the hard-assignment word)."""
        return self.words[..., 0]

    @classmethod
    def hard(cls, words: np.ndarray) -> "WordVotes":
        words = np.asarray(words)
        return cls(words[..., None], np.ones(words.shape + (1,), dtype=np.float32))

    def take(self, rows) -> "WordVotes":
        return WordVotes(self.words[rows], self.weights[rows])


def vote_scale(meta: dict | None, centers: np.ndarray) -> float:
    """The distance scale s of the soft weights: the mean squared distance from a descriptor to its nearest
    visual word on the k-means sample (WCSS per descriptor, saved with every vocabulary).

    Dividing by s makes ``soft_beta`` independent of the descriptor's units (SIFT values 0..255, RootSIFT
    0..1). A hand-made vocabulary without that number (unit tests) uses half the mean squared distance
    between each word and its nearest other word, a fixed property of the vocabulary as well.
    """
    if meta and meta.get("wcss_per_descriptor"):
        return float(meta["wcss_per_descriptor"])
    C = np.asarray(centers, dtype=np.float64)
    d2 = ((C[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    return max(float(d2.min(axis=1).mean()) / 2.0, 1e-12)


def soft_weights(d2: np.ndarray, beta: float, scale: float) -> np.ndarray:
    """Vote weights from the squared distances to the m nearest words (nearest first); each row sums to 1."""
    rel = (d2 - d2[..., :1]) * (float(beta) / float(scale))  # >= 0; 0 for the nearest word
    w = np.exp(-rel).astype(np.float32)
    w /= w.sum(axis=-1, keepdims=True)
    return w


def word_votes(descriptors: np.ndarray, centers: np.ndarray, enc_cfg: EncodingConfig, use_rootsift: bool,
               scale: float) -> WordVotes:
    """(n_images, n_patches, 128) descriptors -> each patch's vote(s) for visual words."""
    n_images, n_patches = descriptors.shape[:2]
    if enc_cfg.assignment == "hard":  # the brief's method: exactly the nearest word (unchanged code path)
        return WordVotes.hard(words_for_descriptors(descriptors, centers, use_rootsift))
    X = prepare_descriptors(descriptors, use_rootsift)
    idx, d2 = nearest_words(X, centers, enc_cfg.soft_neighbors)
    m = idx.shape[1]
    return WordVotes(idx.reshape(n_images, n_patches, m),
                     soft_weights(d2, enc_cfg.soft_beta, scale).reshape(n_images, n_patches, m))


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


def pool_votes(votes: WordVotes, k: int, cells: list[np.ndarray] | None = None,
               weights: list[float] | None = None, pooling: str = "sum") -> np.ndarray:
    """Pool the patches' votes into one vector per image: per pyramid cell and visual word, the sum of the
    votes (``sum``: a histogram) or the strongest single vote (``max``). Returns (n_images, dim) float32."""
    n_img, n_kp, m = votes.words.shape
    if pooling == "sum" and m == 1 and np.all(votes.weights == 1):
        return word_histograms(votes.nearest, k, cells, weights)  # hard votes: exactly the plain histogram
    if not cells:
        cells, weights = [np.zeros(n_kp, dtype=np.int64)], [1.0]
    w = votes.weights.reshape(-1)
    blocks = []
    for level, (cell, level_weight) in enumerate(zip(cells, weights)):
        n_bins = 4**level * k  # level l of the pyramid has 2^l x 2^l cells
        codes = (cell[None, :, None] * k + votes.words).reshape(n_img, -1)  # bin inside this level
        flat = ((np.arange(n_img, dtype=np.int64) * n_bins)[:, None] + codes).reshape(-1)
        if pooling == "sum":
            block = np.bincount(flat, weights=w, minlength=n_img * n_bins).astype(np.float32)
        else:
            block = np.zeros(n_img * n_bins, dtype=np.float32)
            np.maximum.at(block, flat, w)
        blocks.append(level_weight * block.reshape(n_img, n_bins))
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


def bovw_vectors(words: np.ndarray | WordVotes, k: int, enc_cfg: EncodingConfig, *, positions: np.ndarray,
                 image_size: int) -> np.ndarray:
    """Word votes -> the BoVW vectors the SVM sees (float32).

    ``words`` is either (n_images, n_keypoints) nearest-word indices (hard assignment) or the
    ``WordVotes`` of soft assignment. Training, evaluation and the live demo all call this, so an image is
    encoded the same way everywhere. Each row is normalised on its own, so encoding images in batches gives
    exactly the same vectors as encoding them together.
    """
    votes = words if isinstance(words, WordVotes) else WordVotes.hard(words)
    levels = enc_cfg.pyramid_levels
    cells = pyramid_cells(positions, image_size, levels) if levels > 1 else None
    weights = pyramid_weights(levels) if levels > 1 else None
    pooled = pool_votes(votes, k, cells, weights, enc_cfg.pooling)
    return normalize_histograms(pooled, enc_cfg.normalization, enc_cfg.hellinger)


def encode_images(
    store: DescriptorStore,
    rows: np.ndarray,
    vocabulary: Vocabulary,
    enc_cfg: EncodingConfig,
    *,
    positions: np.ndarray,
    image_size: int,
    use_rootsift: bool,
    mirror: bool = False,
    desc: str = "BoVW encoding",
) -> np.ndarray:
    """BoVW vectors (float32) for the images ``rows`` of a descriptor store.

    ``mirror=True`` encodes the left-right mirror image of every image instead, from the same cached
    descriptors (``features.mirror_descriptors``): no SIFT is recomputed and no extra disk is used.
    """
    rows = np.asarray(rows, dtype=np.int64)
    k = vocabulary.k
    scale = vote_scale(vocabulary.meta, vocabulary.centers) if enc_cfg.assignment == "soft" else 1.0
    if mirror:
        positions = mirror_positions(positions, image_size)
    H = np.empty((len(rows), histogram_dim(k, enc_cfg.pyramid_levels)), dtype=np.float32)
    batch = enc_cfg.batch_images
    with tqdm(total=len(rows), unit="img", desc=f"{desc} (k={k})", mininterval=0.5) as bar:
        for start in range(0, len(rows), batch):
            batch_rows = rows[start:start + batch]
            descriptors = store.get(batch_rows)
            if mirror:
                descriptors = mirror_descriptors(descriptors)
            votes = word_votes(descriptors, vocabulary.centers, enc_cfg, use_rootsift, scale)
            H[start:start + len(batch_rows)] = bovw_vectors(votes, k, enc_cfg, positions=positions,
                                                             image_size=image_size)
            bar.update(len(batch_rows))
    return H
