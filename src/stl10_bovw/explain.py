"""Why did the model choose this class? Exact evidence from a linear SVM, and what each visual word looks like.

1. Evidence per patch (``class_evidence``)
    A linear SVM's score for class c is s_c = w_c . z + b_c, where z is the SVM input after the
    scaler (L11). Undoing the scaler gives s_c = a_c . x + b'_c with a_c = w_c / sigma and
    b'_c = b_c - a_c . mu, x = the BoVW vector (+ the colour histogram). Every value x_f of the BoVW
    vector was built from the votes of some patches (L12): a sum of votes (histogram) or the strongest
    single vote (max pooling). Splitting each term a_cf * x_f among the patches that made x_f - in
    proportion to their votes, or all of it to the strongest one - gives every patch a share of the
    score, and the shares add up *exactly* to s_c (minus the colour part and the constant b'_c). No
    approximation is involved; ``tests/test_explain.py`` checks the sum.
    With mirror averaging, the mirror image's patches are the same pieces of the picture, so a patch's
    evidence is the mean of its two shares.

2. The evidence map (``evidence_map``)
    Spreading each patch's share evenly over the pixels it covers turns the shares into an image: red
    where the picture speaks for the class, blue where it speaks against it.

3. The visual vocabulary atlas (``build_word_atlas``)
    A visual word is a k-means centre (L12): an average SIFT descriptor that no real patch has exactly.
    To *see* a word, the atlas keeps, for every word, the training-image patches whose descriptors lie
    closest to it (one per image, so the examples differ).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import EncodingConfig
from .encoding import WordVotes, nearest_words, pyramid_cells, pyramid_weights
from .features import DescriptorStore, mirror_positions, prepare_descriptors


# --------------------------------------------------------------------------- #
# The linear SVM as s = A x + b
# --------------------------------------------------------------------------- #
def linear_parts(classifier: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """(A, b) with scores = x @ A.T + b for a [StandardScaler] + LinearSVC pipeline; None for other models."""
    steps = getattr(classifier, "named_steps", None)
    if not steps or "svm" not in steps or set(steps) - {"scale", "svm"}:
        return None  # e.g. the chi-square kernels: the score is not linear in the BoVW vector
    svm = steps["svm"]
    W = np.atleast_2d(np.asarray(svm.coef_, dtype=np.float64))
    b = np.atleast_1d(np.asarray(svm.intercept_, dtype=np.float64)).copy()
    scaler = steps.get("scale")
    if scaler is not None:
        scale = np.asarray(scaler.scale_ if scaler.scale_ is not None else np.ones(W.shape[1]), dtype=np.float64)
        W = W / scale
        if scaler.mean_ is not None and scaler.with_mean:
            b = b - W @ np.asarray(scaler.mean_, dtype=np.float64)
    return W, b


# --------------------------------------------------------------------------- #
# Evidence per patch
# --------------------------------------------------------------------------- #
@dataclass
class Evidence:
    """How one image's score for one class is made up. ``patch.sum() + colour + constant == score``."""

    class_index: int
    score: float
    patch: np.ndarray  # (n_patches,) share of the score of every patch
    colour: float  # share of the colour histogram (0 without one)
    constant: float  # b'_c: the part that does not depend on the image
    word: np.ndarray  # (k,) share of every visual word (all its patches and pyramid cells together)
    pair: np.ndarray | None = None  # (n_patches, m) share of each patch's vote for each of its words
    pair_mirror: np.ndarray | None = None  # the same for the mirror image (models with mirror averaging)


def _bovw_shares(votes: WordVotes, x_bovw: np.ndarray, a_bovw: np.ndarray, k: int, enc_cfg: EncodingConfig,
                 positions: np.ndarray, image_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sum_f a_f * x_f over the patches (and the words) that produced each x_f. One image.

    Returns the share of every patch (P,), of every word (k,) and of every vote (P, m).
    """
    words, weights = votes.words, votes.weights.astype(np.float64)  # (P, m)
    n_patches, m = words.shape
    levels = enc_cfg.pyramid_levels
    cells = pyramid_cells(positions, image_size, levels) if levels > 1 else [np.zeros(n_patches, np.int64)]
    level_weights = pyramid_weights(levels) if levels > 1 else [1.0]
    term = a_bovw * x_bovw  # (D,) each feature's part of the score
    pair_share = np.zeros((n_patches, m))
    word_share = np.zeros(k)
    offset = 0
    for level, (cell, lw) in enumerate(zip(cells, level_weights)):
        bins = offset + cell[:, None] * k + words  # (P, m) feature index of every vote
        votes_f = lw * weights
        if enc_cfg.pooling == "sum":
            total = np.zeros(len(term))
            np.add.at(total, bins.ravel(), votes_f.ravel())
            share = np.divide(votes_f, total[bins], out=np.zeros_like(votes_f), where=total[bins] > 0)
        else:  # max pooling: the strongest vote made the value; ties share it equally
            best = np.zeros(len(term))
            np.maximum.at(best, bins.ravel(), votes_f.ravel())
            is_best = np.isclose(votes_f, best[bins], rtol=1e-6, atol=0.0) & (votes_f > 0)
            n_best = np.zeros(len(term))
            np.add.at(n_best, bins.ravel(), is_best.ravel().astype(np.float64))
            share = np.divide(is_best, n_best[bins], out=np.zeros_like(votes_f), where=n_best[bins] > 0)
        parts = term[bins] * share  # (P, m)
        pair_share += parts
        np.add.at(word_share, words.ravel(), parts.ravel())
        offset += 4**level * k
    return pair_share.sum(axis=1), word_share, pair_share


def class_evidence(classifier: Any, class_index: int, x: np.ndarray, votes: WordVotes, k: int,
                   enc_cfg: EncodingConfig, positions: np.ndarray, image_size: int,
                   x_mirror: np.ndarray | None = None, votes_mirror: WordVotes | None = None) -> Evidence | None:
    """Exact split of one image's score for ``class_index`` into patches, words, colour and a constant.

    ``x`` is the image's SVM input and ``votes`` its patches' votes (one image: (n_patches, m)). With mirror
    averaging, pass the mirror image's ``x_mirror`` and ``votes_mirror`` too. None if the SVM is not linear.
    """
    parts = linear_parts(classifier)
    if parts is None:
        return None
    A, b = parts
    a = A[class_index]
    dim = len(a) - (enc_cfg.color_bins**3 if enc_cfg.color_bins else 0)  # the BoVW part comes first

    def one(x_img: np.ndarray, v: WordVotes, pos: np.ndarray):
        x_img = np.asarray(x_img, dtype=np.float64)
        patch, word, pair = _bovw_shares(v, x_img[:dim], a[:dim], k, enc_cfg, pos, image_size)
        return patch, word, pair, float(a[dim:] @ x_img[dim:])

    patch, word, pair, colour = one(x, votes, positions)
    pair_m = None
    if x_mirror is not None and votes_mirror is not None:
        # Patch i of the mirror image is patch i of the image seen in a mirror: the same piece of the picture.
        patch_m, word_m, pair_m, colour_m = one(x_mirror, votes_mirror, mirror_positions(positions, image_size))
        patch, word, colour = (patch + patch_m) / 2, (word + word_m) / 2, (colour + colour_m) / 2
        pair, pair_m = pair / 2, pair_m / 2
    score = float(patch.sum() + colour + b[class_index])
    return Evidence(class_index, score, patch, colour, float(b[class_index]), word, pair, pair_m)


def evidence_map(patch_share: np.ndarray, positions: np.ndarray, image_size: int) -> np.ndarray:
    """(image_size, image_size) map: every patch's share spread evenly over the pixels it covers.

    The map adds up to the patches' total share, so red and blue areas can be compared directly.
    """
    acc = np.zeros((image_size + 1, image_size + 1))
    for (x, y, p), value in zip(positions, patch_share):
        half = p / 2.0
        x0, x1 = int(round(x - half + 0.5)), int(round(x + half + 0.5))  # pixel centres x - p/2 + 0.5 ... + p/2 - 0.5
        y0, y1 = int(round(y - half + 0.5)), int(round(y + half + 0.5))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, image_size), min(y1, image_size)
        area = max((x1 - x0) * (y1 - y0), 1)
        v = value / area
        acc[y0, x0] += v
        acc[y0, x1] -= v
        acc[y1, x0] -= v
        acc[y1, x1] += v
    return acc.cumsum(axis=0).cumsum(axis=1)[:image_size, :image_size]


# --------------------------------------------------------------------------- #
# What the visual words look like
# --------------------------------------------------------------------------- #
def build_word_atlas(store: DescriptorStore, rows: np.ndarray, centers: np.ndarray, *, use_rootsift: bool,
                     n_examples: int = 6, n_images: int = 1000, seed: int = 0) -> np.ndarray:
    """For every visual word, up to ``n_examples`` training patches closest to it, one per image.

    Returns (k, n_examples, 2) int32: (store row, patch index), -1 where a word has fewer examples. For the
    training-set store, the store row is the training image's index. Uses ``n_images`` randomly chosen
    rows of ``rows`` (training images only).
    """
    rows = np.asarray(rows, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(rows, size=min(n_images, len(rows)), replace=False))
    k = len(centers)
    words_all, d2_all, image_all, patch_all = [], [], [], []
    batch = 200
    for start in range(0, len(chosen), batch):
        img = chosen[start:start + batch]
        desc = store.get(img)  # (b, P, 128)
        X = prepare_descriptors(desc, use_rootsift)
        idx, d2 = nearest_words(X, centers, 1)
        P = desc.shape[1]
        words_all.append(idx[:, 0])
        d2_all.append(d2[:, 0])
        image_all.append(np.repeat(img, P))
        patch_all.append(np.tile(np.arange(P), len(img)))
    words = np.concatenate(words_all)
    d2 = np.concatenate(d2_all)
    images = np.concatenate(image_all)
    patches = np.concatenate(patch_all)
    order = np.lexsort((d2, words))  # by word, then nearest first
    words, images, patches = words[order], images[order], patches[order]
    atlas = np.full((k, n_examples, 2), -1, dtype=np.int32)
    starts = np.searchsorted(words, np.arange(k + 1))
    for w in range(k):
        seen: set[int] = set()
        filled = 0
        for j in range(starts[w], starts[w + 1]):
            if images[j] in seen:
                continue
            seen.add(int(images[j]))
            atlas[w, filled] = (images[j], patches[j])
            filled += 1
            if filled == n_examples:
                break
    return atlas


def crop_patch(image: np.ndarray, position: np.ndarray, out_size: int = 32) -> np.ndarray:
    """The square patch a descriptor describes, enlarged to ``out_size`` px for display."""
    import cv2

    x, y, p = (float(v) for v in position)
    half = p / 2.0
    x0, y0 = int(round(x - half + 0.5)), int(round(y - half + 0.5))
    size = int(round(p))
    h, w = image.shape[:2]
    x0, y0 = min(max(x0, 0), w - size), min(max(y0, 0), h - size)
    patch = np.ascontiguousarray(image[y0:y0 + size, x0:x0 + size])
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_NEAREST)


def word_importance(classifier: Any, k: int, enc_cfg: EncodingConfig) -> np.ndarray | None:
    """(n_classes, k): how strongly each visual word votes for each class, summed over pyramid cells.

    Uses the SVM weights on the *scaled* features (comparable across words), so a large value means
    "where this word appears, the class score rises". None if the SVM is not linear.
    """
    steps = getattr(classifier, "named_steps", None)
    if not steps or "svm" not in steps or set(steps) - {"scale", "svm"}:
        return None
    W = np.atleast_2d(np.asarray(steps["svm"].coef_, dtype=np.float64))
    n_cells = sum(4**level for level in range(enc_cfg.pyramid_levels))
    return W[:, :n_cells * k].reshape(len(W), n_cells, k).sum(axis=1)
