"""Shared helpers: logging, seeding, timing, hashing, JSON and file utilities."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from tqdm.auto import tqdm

LOGGER_NAME = "stl10_bovw"
logger = logging.getLogger(__name__)


def _find_project_root() -> Path:
    """Return the repository root (the folder holding pyproject.toml).

    Relative paths in the YAML configs (``data``, ``results``) are resolved
    against this folder, so scripts behave the same from any working directory.
    """
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
class _TqdmLoggingHandler(logging.StreamHandler):
    """Log through ``tqdm.write`` so log lines do not break progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=self.stream)
            self.flush()
        except Exception:  # pragma: no cover - logging must never crash a run
            self.handleError(record)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure the package logger (console + optional UTF-8 log file)."""
    # Windows consoles/pipes may use a legacy code page; never crash on a symbol.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="backslashreplace")
            except (ValueError, OSError):  # pragma: no cover
                pass

    pkg_logger = logging.getLogger(LOGGER_NAME)
    pkg_logger.setLevel(level.upper())
    pkg_logger.handlers.clear()
    pkg_logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    console = _TqdmLoggingHandler(sys.stderr)
    console.setFormatter(fmt)
    pkg_logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        pkg_logger.addHandler(fh)
    return pkg_logger


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int) -> None:
    """Seed Python's and NumPy's global RNGs.

    Every random step in this package *also* receives an explicit seed
    (``np.random.default_rng(seed)`` / sklearn ``random_state``), so results
    do not depend on global state; this is a safety net.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))


def library_versions() -> dict[str, str]:
    """Versions of Python and the key libraries, saved with every run."""
    import cv2
    import joblib
    import matplotlib
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "opencv": cv2.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
        "pandas": pandas.__version__,
    }


def peak_memory_mb() -> float | None:
    """Peak RAM (resident set) of *this* process in MB; worker processes not included."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / 2**20, 1)
            return None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / 2**20 if sys.platform == "darwin" else peak / 1024, 1)
    except Exception:  # pragma: no cover - diagnostics only
        return None


def resolve_n_jobs(n_jobs: int) -> int:
    """Turn joblib-style ``n_jobs`` (-1 = all cores) into a positive count."""
    cpus = os.cpu_count() or 1
    if n_jobs is None or n_jobs == 0:
        return 1
    if n_jobs < 0:
        return max(1, cpus + 1 + n_jobs)
    return min(n_jobs, cpus)


# --------------------------------------------------------------------------- #
# Timing and formatting
# --------------------------------------------------------------------------- #
def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def format_bytes(n_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"  # pragma: no cover


@contextmanager
def timed(label: str, store: dict[str, float] | None = None, key: str | None = None) -> Iterator[None]:
    """Log how long a block takes; optionally record it in ``store[key]``."""
    start = time.perf_counter()
    logger.info("%s ...", label)
    yield
    elapsed = time.perf_counter() - start
    logger.info("%s: done in %s", label, format_seconds(elapsed))
    if store is not None:
        store[key or label] = round(elapsed, 3)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Hashing (cache keys)
# --------------------------------------------------------------------------- #
def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return None if math.isnan(value) else value
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def stable_hash(obj: Any, length: int = 12) -> str:
    """Deterministic short hash of a JSON-serialisable object (sorted keys)."""
    payload = json.dumps(obj, sort_keys=True, default=_json_default, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


def array_hash(array: np.ndarray, length: int = 12) -> str:
    """Short hash of an array's dtype, shape and contents."""
    h = hashlib.sha1()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()[:length]


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def _sanitize_nan(obj: Any) -> Any:
    """Replace float NaN by None so the JSON stays standard-compliant."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nan(v) for v in obj]
    return obj


def save_json(obj: Any, path: Path) -> Path:
    """Write JSON atomically (temp file + rename) with numpy-aware encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_nan(obj), indent=2, default=_json_default, allow_nan=False)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_save_npy(path: Path, array: np.ndarray) -> Path:
    """Save an .npy file atomically so an interrupted run never leaves a
    half-written cache file that would later be mistaken for a complete one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)
    return path


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
