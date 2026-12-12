"""STL-10 (binary version): download, integrity checks and loading.

Files after ``scripts/download_data.py`` (inside ``<data_dir>/raw/stl10_binary``):

=================  ==========================================================
train_X.bin        5,000 labelled images, 500 per class
train_y.bin        their labels, 1..10 on disk (converted to 0..9 here)
test_X.bin         8,000 labelled test images, 800 per class
test_y.bin         their labels
unlabeled_X.bin    100,000 unlabelled images (also contains other classes)
class_names.txt    airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck
fold_indices.txt   10 lines x 1,000 indices into the training set (0-based)
=================  ==========================================================

Every image is 96 x 96 x 3 uint8, stored channel by channel and **column-major**
inside each channel (the format was written from MATLAB). Reading the bytes in
C order therefore gives axes (image, channel, x, y); ``transpose(0, 3, 2, 1)``
turns that into the usual (image, row y, column x, channel) RGB layout.
Getting this wrong silently rotates/mirrors every image, so it is unit-tested
(``tests/test_data.py``) and checked visually with ``scripts/explore_data.py``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import requests
from tqdm.auto import tqdm

from .utils import format_bytes

logger = logging.getLogger(__name__)

STL10_URL = "https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"
ARCHIVE_NAME = "stl10_binary.tar.gz"
ARCHIVE_BYTES = 2_640_397_119
# Same checksum as torchvision's STL10 loader uses for this archive.
ARCHIVE_MD5 = "91f7769df0f17e558f3565bffb0c7dfb"
FOLDER_NAME = "stl10_binary"

IMAGE_SIZE = 96
N_CHANNELS = 3
IMAGE_BYTES = IMAGE_SIZE * IMAGE_SIZE * N_CHANNELS  # 27,648
N_CLASSES = 10
N_FOLDS = 10
SPLITS = ("train", "test", "unlabeled")
OFFICIAL_SIZES = {"train": 5_000, "test": 8_000, "unlabeled": 100_000}
OFFICIAL_FOLD_SIZE = 1_000

EXPECTED_FILES: dict[str, int | None] = {
    "train_X.bin": OFFICIAL_SIZES["train"] * IMAGE_BYTES,
    "train_y.bin": OFFICIAL_SIZES["train"],
    "test_X.bin": OFFICIAL_SIZES["test"] * IMAGE_BYTES,
    "test_y.bin": OFFICIAL_SIZES["test"],
    "unlabeled_X.bin": OFFICIAL_SIZES["unlabeled"] * IMAGE_BYTES,
    "class_names.txt": None,
    "fold_indices.txt": None,
}
EXTRACTED_BYTES = sum(v for v in EXPECTED_FILES.values() if v)


class DatasetError(RuntimeError):
    """Missing, incomplete or corrupt dataset files."""


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def raw_root(data_dir: Path) -> Path:
    return Path(data_dir) / "raw"


def raw_dir_for(data_dir: Path) -> Path:
    """Folder holding the extracted ``*.bin`` files."""
    return raw_root(data_dir) / FOLDER_NAME


def archive_path_for(data_dir: Path) -> Path:
    return raw_root(data_dir) / ARCHIVE_NAME


def ensure_dataset(data_dir: Path) -> Path:
    """Return the raw folder, or fail early with an actionable message."""
    raw = raw_dir_for(data_dir)
    missing = [name for name in EXPECTED_FILES if not (raw / name).exists()]
    if missing:
        raise DatasetError(
            f"STL-10 not found (missing {', '.join(missing)} in '{raw}').\n"
            "Run `python scripts/download_data.py` first, or point STL10_DATA_DIR / --data-dir "
            "to the folder that contains raw\\stl10_binary."
        )
    return raw


# --------------------------------------------------------------------------- #
# Download, checksum, extraction
# --------------------------------------------------------------------------- #
def download_file(
    url: str,
    dest: Path,
    expected_bytes: int | None = None,
    *,
    max_retries: int = 5,
    timeout: float = 60.0,
    chunk_bytes: int = 1 << 20,
) -> Path:
    """Stream ``url`` to ``dest`` with a progress bar.

    The data first goes to ``dest.part``. If a run is interrupted (or the
    connection drops) the next call resumes from where it stopped using an
    HTTP Range request, so a 2.6 GB download never has to restart from zero.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        logger.info("Archive already downloaded: %s", dest)
        return dest
    part = dest.with_name(dest.name + ".part")
    headers_base = {"User-Agent": "stl10-bovw-downloader/0.1"}

    for attempt in range(1, max_retries + 1):
        resume_from = part.stat().st_size if part.exists() else 0
        if expected_bytes is not None and resume_from == expected_bytes:
            break
        headers = dict(headers_base)
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"
            logger.info("Resuming download at %s", format_bytes(resume_from))
        try:
            with requests.get(url, stream=True, headers=headers, timeout=timeout) as r:
                if resume_from and r.status_code == 206:
                    mode = "ab"
                elif r.status_code == 200:
                    mode, resume_from = "wb", 0  # server ignored the Range header
                else:
                    r.raise_for_status()
                    raise DatasetError(f"Unexpected HTTP status {r.status_code} for {url}")
                total = expected_bytes or (resume_from + int(r.headers.get("Content-Length", 0))) or None
                with open(part, mode) as fh, tqdm(
                    total=total, initial=resume_from, unit="B", unit_scale=True,
                    unit_divisor=1024, desc=dest.name, mininterval=1.0,
                ) as bar:
                    for chunk in r.iter_content(chunk_size=chunk_bytes):
                        if chunk:
                            fh.write(chunk)
                            bar.update(len(chunk))
            break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
            if attempt == max_retries:
                raise DatasetError(
                    f"Download failed after {max_retries} attempts ({exc}). "
                    "Re-run the script to resume from the partial file."
                ) from exc
            wait = 5 * attempt
            logger.warning("Connection problem (%s); retrying in %ds (attempt %d/%d)",
                           exc.__class__.__name__, wait, attempt + 1, max_retries)
            time.sleep(wait)

    size = part.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise DatasetError(
            f"Incomplete download: {size:,} of {expected_bytes:,} bytes. Re-run to resume."
        )
    os.replace(part, dest)
    return dest


def file_md5(path: Path, chunk_bytes: int = 8 << 20) -> str:
    """MD5 of a (large) file, with a progress bar."""
    path = Path(path)
    h = hashlib.md5()
    with open(path, "rb") as fh, tqdm(total=path.stat().st_size, unit="B", unit_scale=True,
                                      unit_divisor=1024, desc=f"md5 {path.name}", mininterval=1.0) as bar:
        while chunk := fh.read(chunk_bytes):
            h.update(chunk)
            bar.update(len(chunk))
    return h.hexdigest()


def safe_extract(archive: Path, data_dir: Path) -> Path:
    """Extract only the expected STL-10 files from the archive.

    Members are checked against a whitelist (no absolute paths, no ``..``,
    no links), extraction goes to a temporary folder and is renamed into
    place only when complete, so an interrupted extraction never looks valid.
    """
    root = raw_root(data_dir)
    final_dir = raw_dir_for(data_dir)
    staging = root / "_extracting"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    allowed = {f"{FOLDER_NAME}/{name}" for name in EXPECTED_FILES}
    extracted: set[str] = set()

    total = Path(archive).stat().st_size
    with open(archive, "rb") as raw_fh, tqdm.wrapattr(
        raw_fh, "read", total=total, desc="extracting", unit="B", unit_scale=True, unit_divisor=1024,
        mininterval=1.0,
    ) as tracked:
        # "r|gz" streams through the archive once (no second pass to list members).
        with tarfile.open(fileobj=tracked, mode="r|gz") as tar:
            for member in tar:
                name = member.name.replace("\\", "/").lstrip("./")
                if member.isdir() and name.rstrip("/") == FOLDER_NAME:
                    continue
                if name not in allowed or not member.isfile():
                    logger.warning("Skipping unexpected archive member: %s", member.name)
                    continue
                tar.extract(member, staging, filter="data")
                extracted.add(name)

    missing = allowed - extracted
    if missing:
        raise DatasetError(f"Archive is missing expected files: {sorted(missing)}")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(staging / FOLDER_NAME, final_dir)
    shutil.rmtree(staging, ignore_errors=True)
    return final_dir


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_class_names(raw_dir: Path) -> list[str]:
    names = [ln.strip() for ln in (Path(raw_dir) / "class_names.txt").read_text().splitlines() if ln.strip()]
    if len(names) != N_CLASSES:
        raise DatasetError(f"class_names.txt should list {N_CLASSES} classes, found {len(names)}")
    return names


def load_labels(raw_dir: Path, split: str) -> np.ndarray:
    """Labels as int64 in 0..9 (the files store 1..10)."""
    if split not in ("train", "test"):
        raise ValueError(f"Only 'train' and 'test' have labels, not {split!r}")
    raw = np.fromfile(Path(raw_dir) / f"{split}_y.bin", dtype=np.uint8)
    if raw.size == 0 or raw.min() < 1 or raw.max() > N_CLASSES:
        raise DatasetError(f"{split}_y.bin: labels must be in 1..{N_CLASSES}")
    return raw.astype(np.int64) - 1


def load_folds(raw_dir: Path, n_train: int | None = None) -> list[np.ndarray]:
    """The 10 predefined training folds (0-based indices into the train split)."""
    lines = [ln for ln in (Path(raw_dir) / "fold_indices.txt").read_text().splitlines() if ln.strip()]
    if len(lines) != N_FOLDS:
        raise DatasetError(f"fold_indices.txt should have {N_FOLDS} lines, found {len(lines)}")
    folds = [np.array(ln.split(), dtype=np.int64) for ln in lines]
    for i, fold in enumerate(folds):
        if len(np.unique(fold)) != len(fold):
            raise DatasetError(f"fold {i} contains duplicate indices")
        if fold.min() < 0 or (n_train is not None and fold.max() >= n_train):
            raise DatasetError(f"fold {i} has indices outside the training set")
    return folds


def raw_to_hwc(raw: np.ndarray) -> np.ndarray:
    """(n, channel, x, y) bytes as stored on disk -> (n, y, x, channel) RGB."""
    return np.ascontiguousarray(raw.transpose(0, 3, 2, 1))


class STL10Images:
    """Lazy, memory-mapped access to the images of one split.

    Nothing is read until images are requested, so the 2.8 GB unlabelled file
    is never loaded into RAM at once. The object is cheap to pickle (the
    memmap is reopened in each worker process), which joblib needs.
    """

    def __init__(self, raw_dir: Path, split: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.split = split
        self.path = Path(raw_dir) / f"{split}_X.bin"
        if not self.path.exists():
            raise DatasetError(f"Missing {self.path}. Run `python scripts/download_data.py` first.")
        n_bytes = self.path.stat().st_size
        if n_bytes == 0 or n_bytes % IMAGE_BYTES:
            raise DatasetError(f"{self.path.name}: size {n_bytes:,} is not a multiple of {IMAGE_BYTES}")
        self.n_images = n_bytes // IMAGE_BYTES
        self._mm: np.memmap | None = None

    def __len__(self) -> int:
        return self.n_images

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_mm"] = None
        return state

    def _memmap(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r",
                                 shape=(self.n_images, N_CHANNELS, IMAGE_SIZE, IMAGE_SIZE))
        return self._mm

    def get(self, indices: np.ndarray | list[int] | slice) -> np.ndarray:
        """Images as (n, 96, 96, 3) uint8 RGB arrays (row = y, column = x)."""
        mm = self._memmap()
        if isinstance(indices, slice):
            return raw_to_hwc(np.asarray(mm[indices]))
        idx = np.asarray(indices, dtype=np.int64)
        order = np.argsort(idx, kind="stable")  # read the file sequentially
        raw_sorted = mm[idx[order]]
        raw = np.empty_like(raw_sorted)
        raw[order] = raw_sorted
        return raw_to_hwc(raw)


def stratified_subset(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Sorted indices of ``per_class`` random images of every class."""
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        if per_class > len(members):
            raise ValueError(f"class {c} has only {len(members)} images, {per_class} requested")
        chosen.append(rng.choice(members, size=per_class, replace=False))
    return np.sort(np.concatenate(chosen))


def unlabeled_order(n_total: int, seed: int) -> np.ndarray:
    """Fixed random order of the unlabelled images.

    Using "the first N images of one seeded permutation" means a larger N
    reuses every feature already cached for a smaller N.
    """
    return np.random.default_rng(seed).permutation(n_total)


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def verify_dataset(raw_dir: Path, official: bool = True) -> dict:
    """Check presence, sizes and internal consistency; return a summary.

    ``official=True`` also demands the exact published byte sizes (used after
    downloading); ``official=False`` only checks consistency (used by the
    unit tests, which write small synthetic datasets in the same format).
    """
    raw_dir = Path(raw_dir)
    problems = []
    for name, size in EXPECTED_FILES.items():
        p = raw_dir / name
        if not p.exists():
            problems.append(f"missing {name}")
        elif official and size is not None and p.stat().st_size != size:
            problems.append(f"{name} has {p.stat().st_size:,} bytes, expected {size:,}")
    if problems:
        raise DatasetError("Dataset check failed: " + "; ".join(problems))

    class_names = load_class_names(raw_dir)
    summary: dict = {"raw_dir": str(raw_dir), "class_names": class_names, "splits": {}}
    for split in ("train", "test"):
        n = len(STL10Images(raw_dir, split))
        labels = load_labels(raw_dir, split)
        if len(labels) != n:
            raise DatasetError(f"{split}: {n} images but {len(labels)} labels")
        counts = np.bincount(labels, minlength=N_CLASSES)
        summary["splits"][split] = {"n_images": n, "class_counts": dict(zip(class_names, counts.tolist()))}
    summary["splits"]["unlabeled"] = {"n_images": len(STL10Images(raw_dir, "unlabeled"))}
    folds = load_folds(raw_dir, n_train=summary["splits"]["train"]["n_images"])
    summary["fold_sizes"] = [len(f) for f in folds]
    if official:
        for split, n in OFFICIAL_SIZES.items():
            if summary["splits"][split]["n_images"] != n:
                raise DatasetError(f"{split}: expected {n} images")
        if any(s != OFFICIAL_FOLD_SIZE for s in summary["fold_sizes"]):
            raise DatasetError("every fold should contain 1,000 indices")
    return summary
