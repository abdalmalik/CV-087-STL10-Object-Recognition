"""Experiment configuration: YAML file -> validated dataclasses (+ CLI overrides).

Precedence, highest first:
    1. command-line flags (``--k 200``, ``--data-dir D:\\stl10``, ``--set key=value``)
    2. environment variables ``STL10_DATA_DIR`` / ``STL10_CACHE_DIR``
    3. the YAML file (``configs/default.yaml`` or ``configs/quick.yaml``)
    4. the dataclass defaults below

The complete, resolved configuration is saved next to every result
(``results/metrics/<run>.json``), so any run can be reproduced exactly.
"""

from __future__ import annotations

import argparse
import os
import types
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from .utils import PROJECT_ROOT

ENV_DATA_DIR = "STL10_DATA_DIR"
ENV_CACHE_DIR = "STL10_CACHE_DIR"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

PROTOCOLS = ("full", "folds")
VOCAB_SOURCES = ("unlabeled", "labeled")
NORMALIZATIONS = ("l1", "l2", "none")
KERNELS = ("linear", "chi2", "chi2_approx")
BASELINE_FEATURES = ("tiny_image", "color_hist")
ASSIGNMENTS = ("hard", "soft")
POOLINGS = ("sum", "max")


class ConfigError(ValueError):
    """Raised for an invalid or inconsistent configuration."""


# --------------------------------------------------------------------------- #
# Configuration sections
# --------------------------------------------------------------------------- #
@dataclass
class PathsConfig:
    data_dir: str = "data"  # STL-10 lives in <data_dir>/raw/stl10_binary
    cache_dir: str | None = None  # None -> <data_dir>/cache
    results_dir: str = "results"


@dataclass
class DataConfig:
    protocol: str = "full"  # full: 5,000 train / 8,000 test; folds: official 10 x 1,000
    folds: list[int] | None = None  # folds protocol only; None = all ten
    train_per_class: int | None = None  # stratified subset (smoke tests only)
    test_per_class: int | None = None


@dataclass
class FeatureConfig:
    step: int = 8  # grid spacing in pixels
    patch_sizes: list[int] = field(default_factory=lambda: [16])  # descriptor support in px
    sigma: float = 1.6  # SIFT base smoothing (OpenCV default)
    rootsift: bool = False  # optional RootSIFT mapping (off by default)
    chunk_size: int = 1000  # images per cache file / work unit


@dataclass
class KMeansConfig:
    batch_size: int = 4096
    max_iter: int = 100
    n_init: int = 3
    max_no_improvement: int = 50
    reassignment_ratio: float = 0.01


@dataclass
class VocabularyConfig:
    source: str = "unlabeled"  # unlabeled (main method) | labeled (comparison)
    k: int = 500  # number of visual words (V in Lecture 12)
    k_sweep: list[int] = field(default_factory=lambda: [50, 100, 200, 500, 1000, 2000])
    n_descriptors: int = 100_000  # identical for both sources (fair comparison)
    n_unlabeled_images: int = 20_000  # how many unlabelled images to sample from
    kmeans: KMeansConfig = field(default_factory=KMeansConfig)


@dataclass
class EncodingConfig:
    normalization: str = "l1"  # l1 (default, as in the brief) | l2 | none
    hellinger: bool = False  # optional power/Hellinger mapping
    pyramid_levels: int = 1  # 1 = plain BoVW; 2 = + 2x2 spatial pyramid
    # 0 = off (as in the brief). 8 = append each image's global 8x8x8 RGB colour histogram (512 values):
    # SIFT only sees the grayscale image (L5), so colour (grass, sky, fur) is otherwise lost.
    color_bins: int = 0
    batch_images: int = 1000  # images per encoding batch (memory control)
    # hard = each patch votes for its nearest word (L12, the brief). soft = it splits its vote over its
    # soft_neighbors nearest words, weight exp(-soft_beta * (d_j^2 - d_1^2) / s) (see encoding.py).
    assignment: str = "hard"
    soft_neighbors: int = 5
    soft_beta: float = 10.0
    pooling: str = "sum"  # sum = histogram of votes (the brief) | max = strongest vote per word and region


@dataclass
class ClassifierConfig:
    kernel: str = "linear"  # linear | chi2 (exact, precomputed) | chi2_approx
    standardize: bool = True  # StandardScaler inside the pipeline (linear only)
    # Subtract each feature's mean before scaling (true, as before). false = only divide by the standard
    # deviation: BoVW vectors stay sparse (most words are absent from an image), so each SVM fit needs
    # several times less memory and time; measured CV accuracy was the same or better.
    center: bool = True
    c_grid: list[float] = field(default_factory=lambda: [0.000001, 0.00001, 0.0001, 0.001, 0.01])  # linear
    # chi2 kernels work on the raw (L1) histograms, not standardised ones, so C lives on another scale
    c_grid_chi2: list[float] = field(default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0])
    cv_folds: int = 5  # stratified CV on the training data only
    # Parallel SVM fits; None = the global n_jobs. Each fit holds its own copies of the features (about
    # 1 GB at 10,000 features and 4,000 images), so large feature vectors need fewer of them.
    n_jobs: int | None = None
    # Confidence scores: fit one softmax "temperature" T on the cross-validated SVM scores of the training
    # images (never the test images), so that softmax(scores / T) are calibrated class probabilities.
    calibrate: bool = False

    def grid_for_kernel(self) -> list[float]:
        """The C values searched for the configured kernel."""
        return self.c_grid if self.kernel == "linear" else self.c_grid_chi2
    max_iter: int = 5000


@dataclass
class AugmentationConfig:
    """Mirror images, computed from the cached descriptors (``features.mirror_descriptors``): no new SIFT."""

    mirror_train: bool = False  # also train on the left-right mirror image of every training image
    mirror_test: bool = False  # score = mean of the SVM scores of the image and of its mirror image


@dataclass
class BaselineConfig:
    features: str = "tiny_image"  # tiny_image | color_hist
    tiny_size: int = 32
    hist_bins: int = 8


@dataclass
class Config:
    experiment_name: str = "default"
    seed: int = 42
    n_jobs: int = -1
    log_level: str = "INFO"
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    vocabulary: VocabularyConfig = field(default_factory=VocabularyConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)

    # ------------------------------------------------------------------ paths
    @property
    def data_dir(self) -> Path:
        return resolve_path(self.paths.data_dir)

    @property
    def cache_dir(self) -> Path:
        if self.paths.cache_dir:
            return resolve_path(self.paths.cache_dir)
        return self.data_dir / "cache"

    @property
    def results_dir(self) -> Path:
        return resolve_path(self.paths.results_dir)

    # ------------------------------------------------------------- utilities
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["resolved_paths"] = {
            "data_dir": str(self.data_dir),
            "cache_dir": str(self.cache_dir),
            "results_dir": str(self.results_dir),
        }
        return d

    def validate(self) -> None:
        errors: list[str] = []

        def check(ok: bool, msg: str) -> None:
            if not ok:
                errors.append(msg)

        check(self.seed >= 0, "seed must be >= 0")
        check(self.n_jobs != 0, "n_jobs must be -1 (all cores) or a positive number")
        check(self.log_level.upper() in ("DEBUG", "INFO", "WARNING", "ERROR"), "log_level invalid")
        d = self.data
        check(d.protocol in PROTOCOLS, f"data.protocol must be one of {PROTOCOLS}")
        if d.folds is not None:
            check(len(d.folds) > 0, "data.folds must be null or a non-empty list")
            check(all(0 <= f <= 9 for f in d.folds), "data.folds entries must be in 0..9")
            check(len(set(d.folds)) == len(d.folds), "data.folds has duplicates")
        for name in ("train_per_class", "test_per_class"):
            v = getattr(d, name)
            check(v is None or v > 0, f"data.{name} must be null or > 0")
        f = self.features
        check(f.step > 0, "features.step must be > 0")
        check(len(f.patch_sizes) > 0 and all(p >= 4 for p in f.patch_sizes),
              "features.patch_sizes must be a non-empty list of sizes >= 4 px")
        check(len(set(f.patch_sizes)) == len(f.patch_sizes), "features.patch_sizes has duplicates")
        check(f.sigma > 0, "features.sigma must be > 0")
        check(f.chunk_size > 0, "features.chunk_size must be > 0")
        v = self.vocabulary
        check(v.source in VOCAB_SOURCES, f"vocabulary.source must be one of {VOCAB_SOURCES}")
        check(v.k >= 2, "vocabulary.k must be >= 2")
        check(len(v.k_sweep) > 0 and all(k >= 2 for k in v.k_sweep), "vocabulary.k_sweep invalid")
        check(v.n_descriptors >= max([v.k, *v.k_sweep]),
              "vocabulary.n_descriptors must be >= the largest vocabulary size")
        check(v.n_unlabeled_images > 0, "vocabulary.n_unlabeled_images must be > 0")
        km = v.kmeans
        check(km.batch_size > 0 and km.max_iter > 0 and km.n_init > 0, "vocabulary.kmeans values must be > 0")
        e = self.encoding
        check(e.normalization in NORMALIZATIONS, f"encoding.normalization must be one of {NORMALIZATIONS}")
        check(e.pyramid_levels in (1, 2, 3), "encoding.pyramid_levels must be 1, 2 or 3")
        check(e.batch_images > 0, "encoding.batch_images must be > 0")
        check(e.color_bins == 0 or 2 <= e.color_bins <= 16, "encoding.color_bins must be 0 (off) or 2..16")
        check(e.assignment in ASSIGNMENTS, f"encoding.assignment must be one of {ASSIGNMENTS}")
        check(e.soft_neighbors >= 1, "encoding.soft_neighbors must be >= 1")
        check(e.soft_beta > 0, "encoding.soft_beta must be > 0")
        check(e.pooling in POOLINGS, f"encoding.pooling must be one of {POOLINGS}")
        c = self.classifier
        a = self.augmentation
        if a.mirror_train or a.mirror_test or c.calibrate:
            check(c.kernel != "chi2", "augmentation.mirror_* and classifier.calibrate need the linear or "
                                      "chi2_approx kernel (the exact chi2 kernel keeps its own CV search)")
        check(c.kernel in KERNELS, f"classifier.kernel must be one of {KERNELS}")
        check(len(c.c_grid) > 0 and all(x > 0 for x in c.c_grid), "classifier.c_grid must hold values > 0")
        check(len(c.c_grid_chi2) > 0 and all(x > 0 for x in c.c_grid_chi2),
              "classifier.c_grid_chi2 must hold values > 0")
        check(c.cv_folds >= 2, "classifier.cv_folds must be >= 2")
        check(c.max_iter > 0, "classifier.max_iter must be > 0")
        check(c.n_jobs is None or c.n_jobs == -1 or c.n_jobs > 0,
              "classifier.n_jobs must be null (use n_jobs), -1 (all cores) or a positive number")
        b = self.baseline
        check(b.features in BASELINE_FEATURES, f"baseline.features must be one of {BASELINE_FEATURES}")
        check(b.tiny_size >= 4 and b.hist_bins >= 2, "baseline sizes invalid")
        if errors:
            raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))


# --------------------------------------------------------------------------- #
# Building a Config from nested dicts (with type checking)
# --------------------------------------------------------------------------- #
def resolve_path(p: str | Path) -> Path:
    """Expand ``~`` and ``%VARS%``; resolve relative paths against the repo root."""
    path = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _coerce(value: Any, tp: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        return _coerce(value, non_none[0], where)
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        (item_tp,) = args
        return [_coerce(v, item_tp, f"{where}[{i}]") for i, v in enumerate(value)]
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected true/false, got {value!r}")
    if tp is int:
        if isinstance(value, bool):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                as_float = float(value)  # YAML reads "1e5" as a string
            except ValueError:
                pass
            else:
                if as_float.is_integer():
                    return int(as_float)
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if tp is float:
        if isinstance(value, bool):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)  # YAML reads "1e-4" as a string
            except ValueError:
                pass
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{where}: expected a string, got {value!r}")
    return value


def _from_dict(cls: type, data: Any, where: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"'{where or 'root'}': expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    valid = [f.name for f in fields(cls)]
    unknown = sorted(set(data) - set(valid))
    if unknown:
        raise ConfigError(
            f"Unknown key(s) {unknown} in section '{where or 'root'}'. Valid keys: {valid}"
        )
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        tp = hints[f.name]
        sub_where = f"{where}.{f.name}" if where else f.name
        if is_dataclass(tp):
            kwargs[f.name] = _from_dict(tp, data[f.name], sub_where)
        else:
            kwargs[f.name] = _coerce(data[f.name], tp, sub_where)
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build and validate a Config from a (possibly partial) nested dict."""
    data = dict(data)
    data.pop("resolved_paths", None)  # present in saved run configs
    cfg = _from_dict(Config, data, "")
    cfg.validate()
    return cfg


def _set_nested(raw: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.strip().split(".")
    node = raw
    for part in parts[:-1]:
        if node.get(part) is None:
            node[part] = {}
        if not isinstance(node[part], dict):
            raise ConfigError(f"Cannot set '{dotted_key}': '{part}' is not a section")
        node = node[part]
    node[parts[-1]] = value


def parse_set_override(item: str) -> tuple[str, Any]:
    """Parse ``key.path=value``; the value is read as YAML (numbers, lists, bools)."""
    if "=" not in item:
        raise ConfigError(f"--set expects KEY=VALUE, got {item!r}")
    key, value_str = item.split("=", 1)
    try:
        value = yaml.safe_load(value_str)
    except yaml.YAMLError:
        value = value_str
    return key.strip(), value


def load_config(
    path: str | Path | None = None,
    overrides: list[tuple[str, Any]] | None = None,
    *,
    use_env: bool = True,
) -> Config:
    """Load a YAML config, apply env-var and explicit overrides, validate."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    if use_env:
        if os.environ.get(ENV_DATA_DIR):
            _set_nested(raw, "paths.data_dir", os.environ[ENV_DATA_DIR])
        if os.environ.get(ENV_CACHE_DIR):
            _set_nested(raw, "paths.cache_dir", os.environ[ENV_CACHE_DIR])
    for key, value in overrides or []:
        _set_nested(raw, key, value)
    return config_from_dict(raw)


# --------------------------------------------------------------------------- #
# Command-line helpers shared by all scripts
# --------------------------------------------------------------------------- #
def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="YAML config file (default: configs/default.yaml)")
    parser.add_argument("--data-dir", default=None,
                        help=f"dataset folder; overrides ${ENV_DATA_DIR} and the config")
    parser.add_argument("--n-jobs", type=int, default=None,
                        help="parallel workers (-1 = all cores; lower it to save RAM)")
    parser.add_argument("--seed", type=int, default=None, help="global random seed")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config value, e.g. --set vocabulary.n_descriptors=50000 "
                             "(repeatable)")
    parser.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def config_from_args(args: argparse.Namespace, extra: dict[str, Any] | None = None) -> Config:
    """Build the Config for a script from its parsed arguments.

    ``extra`` maps dotted config keys to values coming from script-specific
    flags (e.g. ``{"vocabulary.k": args.k}``); ``None`` values are ignored.
    """
    overrides: list[tuple[str, Any]] = [parse_set_override(s) for s in args.overrides]
    direct = {
        "paths.data_dir": args.data_dir,
        "n_jobs": args.n_jobs,
        "seed": args.seed,
        "log_level": args.log_level,
        **(extra or {}),
    }
    overrides += [(k, v) for k, v in direct.items() if v is not None]
    return load_config(args.config, overrides)
