"""Dense SIFT descriptors on a regular grid (Lecture 5), cached on disk.

Why a *dense grid* instead of the SIFT detector?
    The DoG detector (L5.1-5.2) keeps only blob-like, high-contrast points, so a
    96 x 96 STL-10 image gives few keypoints and many object parts are never
    described. For *recognition* every region of the image should vote, so we
    describe patches at fixed positions every ``step`` pixels ("dense SIFT",
    Fei-Fei & Perona 2005; Lazebnik et al. 2006). The descriptor itself is the
    L5.4 descriptor: 4 x 4 cells x 8 orientation bins = 128 values, L2-normalised,
    clipped at 0.2 and renormalised (OpenCV does all of this for us).
    Orientation assignment (L5.3) is skipped: every patch uses angle 0
    ("upright" SIFT). Object categories have a canonical orientation, and
    rotation invariance would make e.g. horizontal and vertical edges identical.

Patch size vs OpenCV ``KeyPoint.size``:
    OpenCV's descriptor window is d * 3 * (size / 2) = 6 * size pixels wide
    (d = 4 cells, SIFT_DESCR_SCL_FCTR = 3, scale = size / 2). To describe a
    16 x 16 patch the keypoint size must therefore be 16 / 6 = 2.67. The common
    shortcut ``KeyPoint(x, y, 16)`` would describe a 96 px window - the whole
    STL-10 image - at every "local" position. ``tests/test_features.py`` checks
    that pixels outside the intended patch do not change the descriptor.

Storage:
    OpenCV returns float32 values that are already whole numbers in 0..255 (the
    last step multiplies the unit vector by 512 and saturates to uchar), so they
    are stored losslessly as uint8: 121 x 128 bytes = 15.5 KB per image.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from .config import FeatureConfig
from .utils import (array_hash, atomic_save_npy, format_bytes, format_seconds, load_json,
                    resolve_n_jobs, save_json, stable_hash)

logger = logging.getLogger(__name__)

DESCRIPTOR_DIM = 128
SIFT_WINDOW_FACTOR = 6.0  # OpenCV descriptor window width = 6 * KeyPoint.size
_IMAGES_PER_TASK = 100  # images per joblib task (load balancing)


# --------------------------------------------------------------------------- #
# Image sources (anything with __len__ and .get(indices) -> (n, H, W, 3) uint8)
# --------------------------------------------------------------------------- #
class ImageSource(Protocol):
    def __len__(self) -> int: ...

    def get(self, indices: np.ndarray) -> np.ndarray: ...


class ArrayImages:
    """In-memory images (used by tests and the baseline)."""

    def __init__(self, images: np.ndarray):
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def get(self, indices: np.ndarray) -> np.ndarray:
        return self.images[np.asarray(indices)]


# --------------------------------------------------------------------------- #
# Dense grid
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DenseSiftParams:
    step: int = 8
    patch_sizes: tuple[int, ...] = (16,)
    sigma: float = 1.6
    image_size: int = 96

    @classmethod
    def from_config(cls, cfg: FeatureConfig, image_size: int = 96) -> "DenseSiftParams":
        return cls(step=cfg.step, patch_sizes=tuple(cfg.patch_sizes), sigma=cfg.sigma, image_size=image_size)

    def cache_key(self) -> str:
        """Hash of everything that changes the descriptors (and the OpenCV
        version), so changing any parameter automatically uses a new cache."""
        return stable_hash({"method": "dense_sift_v1", **asdict(self), "opencv": cv2.__version__})

    @property
    def n_keypoints(self) -> int:
        return len(grid_positions(self))


def grid_positions(params: DenseSiftParams) -> np.ndarray:
    """(n_keypoints, 3) array of (x, y, patch_size) for the dense grid.

    Centres run from ``patch/2`` to ``image_size - patch/2`` so every patch lies
    inside the image: for 96 px images, step 8 and 16 px patches that is
    x, y in {8, 16, ..., 88} -> 11 x 11 = 121 patches. Order: patch size, then
    row (y), then column (x).
    """
    rows = []
    for patch in params.patch_sizes:
        half = patch / 2.0
        coords = np.arange(half, params.image_size - half + 1e-6, params.step)
        if coords.size == 0:
            raise ValueError(f"patch size {patch} does not fit in a {params.image_size}px image")
        ys, xs = np.meshgrid(coords, coords, indexing="ij")
        rows.append(np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, float(patch))], axis=1))
    return np.concatenate(rows).astype(np.float32)


def make_keypoints(positions: np.ndarray) -> list[cv2.KeyPoint]:
    # angle=0: upright descriptors (OpenCV's default angle=-1 would rotate them by 1 degree)
    return [cv2.KeyPoint(float(x), float(y), float(p) / SIFT_WINDOW_FACTOR, 0.0) for x, y, p in positions]


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)  # STL-10 channels are R, G, B


def compute_dense_sift(image: np.ndarray, params: DenseSiftParams, sift: cv2.SIFT | None = None,
                       keypoints: list[cv2.KeyPoint] | None = None) -> np.ndarray:
    """Dense SIFT of one image -> (n_keypoints, 128) float32."""
    sift = sift or cv2.SIFT_create(sigma=params.sigma)
    keypoints = keypoints or make_keypoints(grid_positions(params))
    returned, desc = sift.compute(_to_gray(image), keypoints)
    if desc is None or len(returned) != len(keypoints):
        raise RuntimeError("OpenCV dropped dense keypoints; check the grid/patch parameters")
    return desc


def probe_descriptor_dtype(params: DenseSiftParams) -> np.dtype:
    """uint8 if OpenCV's descriptors are whole numbers in 0..255 (lossless), else float32."""
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (params.image_size, params.image_size), dtype=np.uint8),
                           (0, 0), 1.0)
    d = compute_dense_sift(img, params)
    if d.min() >= 0 and d.max() <= 255 and np.array_equal(d, np.rint(d)):
        return np.dtype(np.uint8)
    logger.warning("SIFT values are not integers in 0..255; caching as float32 (4x larger)")
    return np.dtype(np.float32)


def _extract_batch(source: ImageSource, indices: np.ndarray, params: DenseSiftParams,
                   out_dtype: np.dtype) -> np.ndarray:
    """Worker: dense SIFT for a batch of images -> (n, n_keypoints, 128)."""
    cv2.setNumThreads(1)  # we parallelise over images (joblib), not inside OpenCV
    images = source.get(indices)
    sift = cv2.SIFT_create(sigma=params.sigma)
    keypoints = make_keypoints(grid_positions(params))
    out = np.empty((len(images), len(keypoints), DESCRIPTOR_DIM), dtype=out_dtype)
    for i, image in enumerate(images):
        desc = compute_dense_sift(image, params, sift, keypoints)
        if out_dtype == np.uint8 and (desc.min() < 0 or desc.max() > 255 or not np.array_equal(desc, np.rint(desc))):
            raise RuntimeError("descriptor outside 0..255: delete the feature cache and use float32")
        out[i] = desc
    return out


# --------------------------------------------------------------------------- #
# Mirror images for free: a fixed permutation of the 128 SIFT values
# --------------------------------------------------------------------------- #
def _mirror_permutation() -> np.ndarray:
    """Index array p such that ``desc[..., p]`` is the SIFT descriptor of the left-right mirrored patch.

    A SIFT descriptor (L5) is 4 x 4 cells x 8 gradient-orientation bins, stored cell row by cell row
    (OpenCV: value ``(row * 4 + col) * 8 + bin``, bin b centred on 45 * b degrees). Mirroring a patch
    left-right moves cell column ``col`` to ``3 - col`` and turns a gradient direction theta into
    180 - theta, i.e. bin b into bin (4 - b) mod 8. The interpolation between neighbouring cells and bins
    is symmetric, and the final normalisation does not depend on the order of the values, so the mirrored
    patch's descriptor is exactly this rearrangement. ``tests/test_features.py`` checks it against OpenCV
    run on mirrored images (99.99% of values identical, the rest off by one).
    """
    row, col, b = np.meshgrid(np.arange(4), np.arange(4), np.arange(8), indexing="ij")
    return ((row * 4 + (3 - col)) * 8 + (4 - b) % 8).ravel()


MIRROR_PERMUTATION = _mirror_permutation()


def mirror_descriptors(desc: np.ndarray) -> np.ndarray:
    """Descriptors of the mirror image: same patches seen in a mirror, no SIFT recomputed (any leading shape)."""
    return desc[..., MIRROR_PERMUTATION]


def mirror_positions(positions: np.ndarray, image_size: int) -> np.ndarray:
    """Where each patch lies in the mirror image: x -> (image_size - 1) - x (pixel centres are 0..95)."""
    out = np.array(positions, dtype=np.float32, copy=True)
    out[:, 0] = (image_size - 1) - out[:, 0]
    return out


def rootsift(desc: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """RootSIFT: L1-normalise then square-root (Arandjelovic & Zisserman 2012).

    Euclidean distance between RootSIFT vectors equals the Hellinger distance
    between the original histograms, which suits histogram-like descriptors.
    """
    d = desc.astype(np.float32, copy=True)
    d /= d.sum(axis=-1, keepdims=True) + eps
    return np.sqrt(d, out=d)


def prepare_descriptors(desc: np.ndarray, use_rootsift: bool) -> np.ndarray:
    """Cached descriptors -> float32 vectors for k-means / word assignment.

    Vocabulary building and encoding both call this, so they always see the
    same representation.
    """
    flat = desc.reshape(-1, DESCRIPTOR_DIM)
    return rootsift(flat) if use_rootsift else flat.astype(np.float32)


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #
class DescriptorStore:
    """Read-only view of cached descriptors for an ordered list of images.

    The data stays on disk in ``chunk_XXXXX.npy`` files (memory-mapped), so even
    100k unlabelled images (1.5 GB of descriptors) never need to fit in RAM.
    Row ``r`` of the store is image ``order[r]`` of the underlying split.
    """

    def __init__(self, chunk_paths: list[Path], n_images: int, chunk_size: int,
                 n_keypoints: int, dtype: np.dtype):
        self.chunk_paths = chunk_paths
        self.n_images = n_images
        self.chunk_size = chunk_size
        self.n_keypoints = n_keypoints
        self.dtype = np.dtype(dtype)

    def __len__(self) -> int:
        return self.n_images

    def get(self, rows: np.ndarray | slice) -> np.ndarray:
        """Descriptors of the given rows -> (len(rows), n_keypoints, 128)."""
        rows = np.arange(self.n_images)[rows] if isinstance(rows, slice) else np.asarray(rows, dtype=np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= self.n_images):
            raise IndexError("row index outside the descriptor store")
        out = np.empty((len(rows), self.n_keypoints, DESCRIPTOR_DIM), dtype=self.dtype)
        chunk_ids = rows // self.chunk_size
        within = rows % self.chunk_size
        for c in np.unique(chunk_ids):
            mask = chunk_ids == c
            arr = np.load(self.chunk_paths[c], mmap_mode="r")
            out[mask] = arr[within[mask]]
            del arr  # release the file handle (Windows keeps open files locked)
        return out

    def get_patches(self, rows: np.ndarray, patches: np.ndarray) -> np.ndarray:
        """Only some patches of some images: ``patches[i]`` of image ``rows[i]`` -> (len(rows), q, 128).

        The chunk files are memory-mapped, so only the disk pages holding those descriptors are read.
        Vocabulary building takes 5 of the 1,575 patches of each image; reading whole images would
        read 300 times more data than it uses.
        """
        rows = np.asarray(rows, dtype=np.int64)
        patches = np.asarray(patches, dtype=np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= self.n_images):
            raise IndexError("row index outside the descriptor store")
        out = np.empty((len(rows), patches.shape[1], DESCRIPTOR_DIM), dtype=self.dtype)
        chunk_ids = rows // self.chunk_size
        within = rows % self.chunk_size
        for c in np.unique(chunk_ids):
            mask = chunk_ids == c
            arr = np.load(self.chunk_paths[c], mmap_mode="r")
            out[mask] = arr[within[mask][:, None], patches[mask]]
            del arr
        return out


def cached_dense_sift(
    source: ImageSource,
    order: np.ndarray,
    n_images: int,
    params: DenseSiftParams,
    cache_dir: Path,
    stream: str,
    *,
    chunk_size: int = 1000,
    n_jobs: int = -1,
) -> DescriptorStore:
    """Descriptors for images ``order[:n_images]``, computing missing chunks.

    Chunk ``c`` always holds images ``order[c*chunk_size:(c+1)*chunk_size]``, so
    asking later for more images reuses every chunk computed before. Chunks are
    written atomically: an interrupted run just recomputes the unfinished ones.
    """
    order = np.asarray(order, dtype=np.int64)
    if not 0 < n_images <= len(order):
        raise ValueError(f"n_images must be in 1..{len(order)}")
    key = params.cache_key()
    stream_dir = Path(cache_dir) / "features" / key / f"{stream}_cs{chunk_size}"
    stream_dir.mkdir(parents=True, exist_ok=True)

    meta_path = stream_dir / "meta.json"
    meta = {"params": asdict(params), "cache_key": key, "stream": stream, "chunk_size": chunk_size,
            "order_len": len(order), "order_hash": array_hash(order), "opencv": cv2.__version__}
    if meta_path.exists():
        old = load_json(meta_path)
        if old.get("order_hash") != meta["order_hash"]:
            raise RuntimeError(f"Feature cache {stream_dir} was built for a different image order; "
                               "delete that folder or change the seed.")
        dtype = np.dtype(old["dtype"])
    else:
        dtype = probe_descriptor_dtype(params)
        save_json({**meta, "dtype": dtype.name}, meta_path)

    n_kp = params.n_keypoints
    n_chunks = math.ceil(n_images / chunk_size)
    paths = [stream_dir / f"chunk_{c:05d}.npy" for c in range(n_chunks)]
    missing = [c for c in range(n_chunks) if not paths[c].exists()]

    if missing:
        chunk_rows = {c: order[c * chunk_size: min((c + 1) * chunk_size, len(order))] for c in missing}
        total = sum(len(v) for v in chunk_rows.values())
        workers = resolve_n_jobs(n_jobs)
        n_desc = total * n_kp
        logger.info("Dense SIFT for %s %s images: %s descriptors (%d per image), cache %s in %s",
                    f"{total:,}", stream, f"{n_desc:,}", n_kp,
                    format_bytes(n_desc * DESCRIPTOR_DIM * dtype.itemsize), stream_dir)
        tasks: list[tuple[int, np.ndarray]] = []
        for c, rows in chunk_rows.items():
            n_sub = max(1, math.ceil(len(rows) / _IMAGES_PER_TASK))
            tasks += [(c, sub) for sub in np.array_split(rows, n_sub)]
        # Rough duration estimate from a tiny in-process timing probe.
        probe_idx = chunk_rows[missing[0]][:8]
        t0 = time.perf_counter()
        _extract_batch(source, probe_idx, params, dtype)
        per_img = (time.perf_counter() - t0) / max(1, len(probe_idx))
        parallel = min(workers, len(tasks))
        logger.info("Estimated extraction time: ~%s (%.1f ms/image, %d worker(s))",
                    format_seconds(total * per_img / parallel * 1.2 + (2.0 if parallel > 1 else 0.0)),
                    per_img * 1000, workers)
        results = Parallel(n_jobs=workers, return_as="generator")(
            delayed(_extract_batch)(source, sub, params, dtype) for _, sub in tasks)
        pending: dict[int, list[np.ndarray]] = {}
        with tqdm(total=total, unit="img", desc=f"dense SIFT ({stream})", mininterval=0.5) as bar:
            for (c, sub), arr in zip(tasks, results):
                pending.setdefault(c, []).append(arr)
                bar.update(len(sub))
                if sum(len(a) for a in pending[c]) == len(chunk_rows[c]):
                    atomic_save_npy(paths[c], np.concatenate(pending.pop(c)))
    else:
        logger.info("Dense SIFT for %s %s images loaded from cache (%s)", f"{n_images:,}", stream, stream_dir)
    return DescriptorStore(paths, n_images, chunk_size, n_kp, dtype)


# --------------------------------------------------------------------------- #
# Baseline features (Step 2)
# --------------------------------------------------------------------------- #
def tiny_image_features(images: np.ndarray, size: int = 32) -> np.ndarray:
    """Grayscale image shrunk to size x size, flattened, scaled to [0, 1].

    The simplest end-to-end representation: raw pixels, no local features.
    """
    out = np.empty((len(images), size * size), dtype=np.float32)
    for i, img in enumerate(images):
        small = cv2.resize(_to_gray(img), (size, size), interpolation=cv2.INTER_AREA)
        out[i] = small.ravel() / 255.0
    return out


def color_histogram_features(images: np.ndarray, bins: int = 8) -> np.ndarray:
    """Joint RGB histogram with bins^3 cells, L1-normalised (global colour only)."""
    q = (images.astype(np.int32) * bins) // 256  # (n, H, W, 3) -> bin index per channel
    codes = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]
    codes = codes.reshape(len(images), -1)
    n_bins = bins**3
    offsets = (np.arange(len(images)) * n_bins)[:, None]
    hist = np.bincount((codes + offsets).ravel(), minlength=len(images) * n_bins)
    hist = hist.reshape(len(images), n_bins).astype(np.float32)
    return hist / hist.sum(axis=1, keepdims=True)
