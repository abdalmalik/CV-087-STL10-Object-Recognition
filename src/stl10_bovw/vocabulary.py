"""Visual vocabulary = k-means cluster centres of SIFT descriptors (Lecture 12).

Each centre is a *visual word*: a prototype appearance of a 16 x 16 patch
(a corner, a stripe, a blob of fur texture, ...). k-means (Lloyd's algorithm:
assign every descriptor to its nearest centre, move every centre to the mean of
its descriptors, repeat) minimises the within-cluster sum of squares (WCSS).
We use ``MiniBatchKMeans``, which performs the same assign/update steps on
random mini-batches - necessary to cluster 10^5-10^6 128-D vectors on a laptop
- with k-means++ seeding to avoid the poor local minima discussed in L12.
k-means needs no labels, which is exactly why the *unlabelled* STL-10 images
can be used to learn the vocabulary (the problem posed by the brief).

Fair comparison (brief, method step 3)
--------------------------------------
Both vocabularies go through :func:`build_vocabulary`, the only function that
builds one. It always

1. draws **exactly** ``vocabulary.n_descriptors`` descriptors with
   :func:`sample_descriptors` (spread evenly over the source images), and
2. clusters them with the **same** ``MiniBatchKMeans`` settings and seed.

The number of descriptors and the k-means settings are therefore identical
by construction; the only difference is where the descriptors come from
(unlabelled images vs the labelled training images).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans

from .config import VocabularyConfig
from .features import DESCRIPTOR_DIM, DescriptorStore, prepare_descriptors
from .utils import array_hash, atomic_save_npy, format_bytes, format_seconds, load_json, now_iso, save_json, stable_hash

logger = logging.getLogger(__name__)


@dataclass
class Vocabulary:
    centers: np.ndarray  # (k, 128) float32: one row per visual word
    meta: dict

    @property
    def k(self) -> int:
        return int(self.centers.shape[0])

    def save(self, stem: Path) -> None:
        atomic_save_npy(Path(f"{stem}.npy"), self.centers)
        save_json(self.meta, Path(f"{stem}.json"))

    @classmethod
    def load(cls, stem: Path) -> "Vocabulary":
        return cls(np.load(f"{stem}.npy"), load_json(Path(f"{stem}.json")))


def descriptors_per_image(n_descriptors: int, n_images: int, n_keypoints: int) -> int:
    """How many patches to take from each image to reach ``n_descriptors``."""
    per = math.ceil(n_descriptors / n_images)
    if per > n_keypoints:
        raise ValueError(
            f"vocabulary.n_descriptors={n_descriptors:,} needs {per} descriptors from each of "
            f"{n_images:,} images, but an image only has {n_keypoints}. Lower "
            f"vocabulary.n_descriptors to at most {n_images * n_keypoints:,} (for BOTH sources, "
            "to keep the comparison fair) or use more images."
        )
    return per


def sample_descriptors(store: DescriptorStore, image_rows: np.ndarray, n_descriptors: int,
                       rng: np.random.Generator, use_rootsift: bool, batch_images: int = 2000) -> np.ndarray:
    """Exactly ``n_descriptors`` descriptors (float32), spread evenly over images.

    ``per`` distinct random patches are taken from every image, then a random
    subset of the small surplus is dropped. Spreading the budget over many
    images (rather than taking all patches of a few) gives a vocabulary that
    covers the variety of the source.
    """
    image_rows = np.asarray(image_rows, dtype=np.int64)
    per = descriptors_per_image(n_descriptors, len(image_rows), store.n_keypoints)
    parts = []
    for start in range(0, len(image_rows), batch_images):
        rows = image_rows[start:start + batch_images]
        pick = np.argsort(rng.random((len(rows), store.n_keypoints)), axis=1)[:, :per]
        # Read only the picked patches (same random draws as reading whole images, so the same sample).
        parts.append(store.get_patches(rows, pick).reshape(-1, DESCRIPTOR_DIM))
    sample = np.concatenate(parts)
    if len(sample) > n_descriptors:
        keep = np.sort(rng.choice(len(sample), size=n_descriptors, replace=False))
        sample = sample[keep]
    X = prepare_descriptors(sample, use_rootsift)
    if X.shape != (n_descriptors, DESCRIPTOR_DIM):  # guaranteed property, checked anyway
        raise AssertionError(f"expected {n_descriptors} descriptors, got {X.shape}")
    return X


def fit_kmeans(X: np.ndarray, k: int, vocab_cfg: VocabularyConfig, seed: int) -> tuple[np.ndarray, dict]:
    """MiniBatchKMeans (k-means++ init, fixed seed) -> (centres, diagnostics)."""
    km = vocab_cfg.kmeans
    model = MiniBatchKMeans(
        n_clusters=k, init="k-means++", n_init=km.n_init, batch_size=km.batch_size,
        max_iter=km.max_iter, max_no_improvement=km.max_no_improvement,
        reassignment_ratio=km.reassignment_ratio, random_state=seed, compute_labels=True,
    )
    model.fit(X)
    counts = np.bincount(model.labels_, minlength=k)
    info = {
        "wcss": float(model.inertia_),  # within-cluster sum of squares on the sample (L12)
        "wcss_per_descriptor": float(model.inertia_) / len(X),
        "n_iter": int(model.n_iter_),
        "n_steps": int(model.n_steps_),
        "empty_words": int((counts == 0).sum()),
        "min_word_count": int(counts.min()),
        "max_word_count": int(counts.max()),
    }
    return model.cluster_centers_.astype(np.float32), info


def build_vocabulary(
    source: str,
    store: DescriptorStore,
    image_rows: np.ndarray,
    *,
    k: int,
    vocab_cfg: VocabularyConfig,
    use_rootsift: bool,
    feature_key: str,
    seed: int,
    cache_dir: Path | None,
    extra_meta: dict | None = None,
) -> Vocabulary:
    """Build (or load from cache) a k-word vocabulary from ``source`` images.

    This is the single code path for BOTH vocabulary sources; see the module
    docstring for why that makes the labelled/unlabelled comparison fair.
    """
    image_rows = np.asarray(image_rows, dtype=np.int64)
    n_desc = vocab_cfg.n_descriptors
    per = descriptors_per_image(n_desc, len(image_rows), store.n_keypoints)
    key = stable_hash({
        "v": 1, "source": source, "k": k, "n_descriptors": n_desc, "kmeans": asdict(vocab_cfg.kmeans),
        "seed": seed, "rootsift": use_rootsift, "feature_key": feature_key,
        "image_rows": array_hash(image_rows), "sklearn": sklearn.__version__,
    })
    stem = Path(cache_dir) / "vocabularies" / f"{source}_k{k}_{key}" if cache_dir else None
    if stem is not None and Path(f"{stem}.npy").exists() and Path(f"{stem}.json").exists():
        vocab = Vocabulary.load(stem)
        logger.info("Vocabulary (%s, k=%d) loaded from cache: %s", source, k, stem.name)
        return vocab

    logger.info("Building %s vocabulary: k=%d from %s descriptors (%d per image x %s images); "
                "k-means sample needs ~%s RAM", source, k, f"{n_desc:,}", per, f"{len(image_rows):,}",
                format_bytes(n_desc * DESCRIPTOR_DIM * 4))
    t0 = time.perf_counter()
    # Same sampling stream for every source/k: changing k never changes the sample.
    rng = np.random.default_rng([seed, 2024])
    X = sample_descriptors(store, image_rows, n_desc, rng, use_rootsift)
    t_sample = time.perf_counter() - t0
    centers, info = fit_kmeans(X, k, vocab_cfg, seed)
    t_total = time.perf_counter() - t0
    logger.info("k-means (k=%d) finished in %s: %d passes over the sample (%d mini-batches), "
                "WCSS/descriptor = %.1f, empty words = %d",
                k, format_seconds(t_total - t_sample), info["n_iter"], info["n_steps"],
                info["wcss_per_descriptor"], info["empty_words"])
    meta = {
        "source": source, "k": k, "n_descriptors": n_desc, "n_images": int(len(image_rows)),
        "descriptors_per_image": per, "kmeans": asdict(vocab_cfg.kmeans), "seed": seed,
        "rootsift": use_rootsift, "feature_key": feature_key, "cache_key": key,
        "image_rows_hash": array_hash(image_rows), "seconds_sampling": round(t_sample, 3),
        "seconds_total": round(t_total, 3), "created": now_iso(), **info, **(extra_meta or {}),
    }
    vocab = Vocabulary(centers, meta)
    if stem is not None:
        vocab.save(stem)
    return vocab
