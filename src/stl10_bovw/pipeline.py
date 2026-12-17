"""End-to-end runs: dense SIFT -> vocabulary -> BoVW -> SVM -> evaluation.

Shared by ``scripts/train.py``, ``scripts/run_experiments.py``,
``scripts/run_baseline.py`` and ``tests/test_pipeline_smoke.py`` so that every
entry point runs exactly the same code.

Protocols (``data.protocol``):
    full   train on all 5,000 labelled training images, test on the 8,000 test images.
    folds  official STL-10 protocol: for each predefined fold, train on its 1,000
           images and test on all 8,000 test images; report mean +/- std.

Which images build the *labelled* vocabulary? Exactly the labelled images the
SVM is trained on (all 5,000 for ``full``, the fold's 1,000 for ``folds``), so
it never sees labelled images that would be unavailable in that setting. The
unlabelled vocabulary is the same for every fold. Test images are never used
for vocabulary building or for choosing C.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import data as D
from .classifier import decision_scores, predict_from_scores, softmax, train_classifier
from .config import Config, config_from_dict
from .encoding import append_color, encode_images
from .evaluation import (aggregate_metrics, compute_metrics, save_confusion_csv, save_predictions_csv,
                         save_scores_csv)
from .explain import build_word_atlas, linear_parts
from .features import (DescriptorStore, DenseSiftParams, cached_dense_sift, color_histogram_features,
                       grid_positions, tiny_image_features)
from .plotting import plot_accuracy_vs_k, plot_confusion_matrix
from .utils import (format_seconds, library_versions, load_json, now_iso, peak_memory_mb, save_json,
                    set_global_seed, timed)
from .vocabulary import build_vocabulary

logger = logging.getLogger(__name__)

RESULTS_TABLE = "vocab_size_results.csv"
BASELINE_TABLE = "baseline_results.csv"


# --------------------------------------------------------------------------- #
# Protocol / splits
# --------------------------------------------------------------------------- #
@dataclass
class ProtocolData:
    raw_dir: Path
    class_names: list[str]
    y_train: np.ndarray  # labels of the whole train split (0..9)
    y_test: np.ndarray
    splits: list[tuple[str, np.ndarray]]  # (name, training-image indices)
    test_idx: np.ndarray  # test-image indices used for evaluation


def prepare_protocol(cfg: Config) -> ProtocolData:
    raw_dir = D.ensure_dataset(cfg.data_dir)
    class_names = D.load_class_names(raw_dir)
    y_train = D.load_labels(raw_dir, "train")
    y_test = D.load_labels(raw_dir, "test")
    subset = cfg.data.train_per_class is not None
    train_pool = (D.stratified_subset(y_train, cfg.data.train_per_class, cfg.seed) if subset
                  else np.arange(len(y_train)))
    test_idx = (D.stratified_subset(y_test, cfg.data.test_per_class, cfg.seed + 1)
                if cfg.data.test_per_class is not None else np.arange(len(y_test)))
    if cfg.data.protocol == "full":
        splits = [("full", train_pool)]
    else:
        folds = D.load_folds(raw_dir, n_train=len(y_train))
        chosen = cfg.data.folds if cfg.data.folds is not None else list(range(len(folds)))
        splits = [(f"fold{i}", np.intersect1d(folds[i], train_pool) if subset else np.sort(folds[i]))
                  for i in chosen]
    return ProtocolData(raw_dir, class_names, y_train, y_test, splits, test_idx)


def run_name(cfg: Config) -> str:
    v = cfg.vocabulary
    return f"{cfg.experiment_name}_{v.source}_k{v.k}_{cfg.data.protocol}_{cfg.classifier.kernel}"


def baseline_run_name(cfg: Config) -> str:
    return f"{cfg.experiment_name}_baseline_{cfg.baseline.features}_{cfg.data.protocol}"


def output_paths(cfg: Config, name: str) -> dict[str, Path]:
    r = cfg.results_dir
    return {
        "metrics": r / "metrics" / f"{name}.json",
        "cm_png": r / "figures" / f"confusion_matrix_{name}.png",
        "cm_csv": r / "tables" / f"confusion_matrix_{name}.csv",
        "cm_norm_csv": r / "tables" / f"confusion_matrix_{name}_normalized.csv",
        "predictions": r / "predictions" / f"{name}.csv",
        "scores": r / "scores" / f"{name}.csv",
        "model": r / "models" / f"{name}.joblib",
        "log": r / "logs" / f"{name}.log",
    }


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def feature_stores(cfg: Config, raw_dir: Path, need_unlabeled: bool
                   ) -> tuple[DenseSiftParams, DescriptorStore, DescriptorStore, DescriptorStore | None]:
    """Dense-SIFT stores for train, test (and unlabelled), computed once and cached."""
    params = DenseSiftParams.from_config(cfg.features, image_size=D.IMAGE_SIZE)
    common = dict(chunk_size=cfg.features.chunk_size, n_jobs=cfg.n_jobs)
    train_src = D.STL10Images(raw_dir, "train")
    test_src = D.STL10Images(raw_dir, "test")
    train_store = cached_dense_sift(train_src, np.arange(len(train_src)), len(train_src), params,
                                    cfg.cache_dir, "train", **common)
    test_store = cached_dense_sift(test_src, np.arange(len(test_src)), len(test_src), params,
                                   cfg.cache_dir, "test", **common)
    unl_store = None
    if need_unlabeled:
        unl_src = D.STL10Images(raw_dir, "unlabeled")
        n = cfg.vocabulary.n_unlabeled_images
        if n > len(unl_src):
            raise ValueError(f"vocabulary.n_unlabeled_images={n:,} but only {len(unl_src):,} exist")
        order = D.unlabeled_order(len(unl_src), cfg.seed)
        unl_store = cached_dense_sift(unl_src, order, n, params, cfg.cache_dir, f"unlabeled_seed{cfg.seed}",
                                      **common)
    return params, train_store, test_store, unl_store


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def upsert_csv_row(path: Path, row: dict, key: str = "run_name") -> pd.DataFrame:
    """Insert or replace (by ``key``) one row of a results CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[old[key] != row[key]] if key in old.columns else old
        df = new if old.empty else pd.concat([old, new], ignore_index=True)
    else:
        df = new
    df.to_csv(path, index=False)
    return df


def _results_row(result: dict) -> dict:
    per = result["per_split"]
    best_cs = [m["best_C"] for m in per]
    vocab = [m.get("vocabulary", {}) for m in per]
    std = result.get("accuracy_std")
    std = float("nan") if std is None else float(std)  # saved JSON stores NaN as null
    row = {
        "run_name": result["run_name"],
        "experiment": result["experiment"],
        "source": result["source"],
        "k": result.get("k"),
        "protocol": result["protocol"],
        "kernel": result.get("kernel"),
        "n_descriptors": result.get("n_descriptors"),
        "n_vocab_images": int(np.mean([v["n_images"] for v in vocab])) if vocab and vocab[0] else None,
        "n_splits": result["n_splits"],
        "accuracy_mean": round(result["accuracy_mean"], 5),
        "accuracy_std": round(std, 5) if np.isfinite(std) else float("nan"),
        "accuracy_se": round(result["accuracy_se"], 5),
        "macro_f1_mean": round(result["macro_f1_mean"], 5),
        "best_C": ";".join(f"{c:g}" for c in best_cs),
        "wcss_per_descriptor": (round(float(np.mean([v["wcss_per_descriptor"] for v in vocab])), 2)
                                if vocab and vocab[0] else None),
        "runtime_s": result["runtime_s"],
        "timestamp": result["timestamp"],
    }
    return row


def _save_outputs(cfg: Config, result: dict, payload: dict, paths: dict[str, Path], title: str,
                  pdata: ProtocolData, predictions: dict[str, np.ndarray],
                  split_scores: dict[str, tuple[np.ndarray, np.ndarray | None]] | None = None) -> None:
    save_json(result, paths["metrics"])
    cm = np.array(result["confusion_matrix"])
    names = result["class_names"]
    save_confusion_csv(cm, names, paths["cm_csv"])
    save_confusion_csv(cm, names, paths["cm_norm_csv"], normalized=True)
    plot_confusion_matrix(cm, names, paths["cm_png"], title=title)
    save_predictions_csv(pdata.test_idx, pdata.y_test[pdata.test_idx], predictions, paths["predictions"])
    if split_scores and len(split_scores) == 1:  # one split: per-image scores (top-k, calibration, error analysis)
        scores, probabilities = next(iter(split_scores.values()))
        save_scores_csv(pdata.test_idx, pdata.y_test[pdata.test_idx], scores, probabilities, names, paths["scores"])
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, paths["model"], compress=3)
    logger.info("Saved: %s, %s, %s, %s", paths["metrics"], paths["cm_png"], paths["predictions"], paths["model"])


def _accuracy_text(result: dict) -> str:
    acc = 100 * result["accuracy_mean"]
    if result["n_splits"] > 1:
        return f"{acc:.2f}% +/- {100 * result['accuracy_std']:.2f} (mean +/- SD over {result['n_splits']} folds)"
    return f"{acc:.2f}% (+/- {100 * result['accuracy_se']:.2f} binomial SE)"


# --------------------------------------------------------------------------- #
# Main method: dense SIFT + BoVW + SVM
# --------------------------------------------------------------------------- #
def svm_jobs(cfg: Config) -> int:
    """Parallel SVM fits: classifier.n_jobs if set (large feature vectors need fewer), else n_jobs."""
    return cfg.classifier.n_jobs if cfg.classifier.n_jobs is not None else cfg.n_jobs


def with_color(cfg: Config, raw_dir: Path, split: str, rows: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Append each image's colour histogram to its BoVW vector when encoding.color_bins > 0.

    A mirror image has exactly the same colour histogram, so the same call serves the mirror images' vectors.
    """
    if not cfg.encoding.color_bins:
        return X
    source = D.STL10Images(raw_dir, split)
    batch = cfg.encoding.batch_images
    return np.concatenate([append_color(X[s:s + batch], source.get(rows[s:s + batch]), cfg.encoding)
                           for s in range(0, len(rows), batch)])


def encode_split(cfg: Config, raw_dir: Path, split: str, store: DescriptorStore, rows: np.ndarray, vocab,
                 enc_args: dict, *, mirror: bool, desc: str) -> tuple[np.ndarray, np.ndarray | None]:
    """SVM input of the images ``rows`` (BoVW + colour), and of their mirror images when ``mirror``."""
    X = with_color(cfg, raw_dir, split, rows, encode_images(store, rows, vocab, cfg.encoding, desc=desc, **enc_args))
    X_mirror = None
    if mirror:
        X_mirror = with_color(cfg, raw_dir, split, rows, encode_images(store, rows, vocab, cfg.encoding, mirror=True,
                                                                        desc=f"{desc}, mirrored", **enc_args))
    return X, X_mirror


def run_bovw(cfg: Config, *, save: bool = True) -> dict:
    """One complete run of the main method for ``cfg`` (one source, one k)."""
    set_global_seed(cfg.seed)
    name = run_name(cfg)
    paths = output_paths(cfg, name)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    v = cfg.vocabulary
    logger.info("=== Run %s ===", name)
    pdata = prepare_protocol(cfg)

    with timed("Dense SIFT features (cached after the first run)", timings, "features"):
        params, train_store, test_store, unl_store = feature_stores(cfg, pdata.raw_dir, v.source == "unlabeled")
    positions = grid_positions(params)
    vocab_args = dict(k=v.k, vocab_cfg=v, use_rootsift=cfg.features.rootsift,
                      feature_key=params.cache_key(), seed=cfg.seed, cache_dir=cfg.cache_dir)
    enc_args = dict(positions=positions, image_size=params.image_size, use_rootsift=cfg.features.rootsift)

    shared_vocab = None
    if v.source == "unlabeled":
        with timed("Unlabelled vocabulary", timings, "vocabulary"):
            shared_vocab = build_vocabulary("unlabeled", unl_store, np.arange(len(unl_store)), **vocab_args)

    aug = cfg.augmentation
    test_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    per_split, models = [], []
    predictions: dict[str, np.ndarray] = {}  # split -> predicted class of every test image
    split_scores: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}  # split -> (SVM scores, probabilities)
    for split_name, train_idx in pdata.splits:
        t_split = time.perf_counter()
        logger.info("--- %s: %d training images, %d test images ---", split_name, len(train_idx), len(pdata.test_idx))
        vocab = shared_vocab
        if vocab is None:
            vocab = build_vocabulary("labeled", train_store, train_idx, extra_meta={"split": split_name},
                                     **vocab_args)
        X_train, X_train_mirror = encode_split(cfg, pdata.raw_dir, "train", train_store, train_idx, vocab, enc_args,
                                               mirror=aug.mirror_train or aug.mirror_test,
                                               desc=f"encode train ({split_name})")
        fit = train_classifier(X_train, pdata.y_train[train_idx], cfg.classifier, seed=cfg.seed, n_jobs=svm_jobs(cfg),
                               X_mirror=X_train_mirror, mirror_train=aug.mirror_train, mirror_test=aug.mirror_test)
        del X_train, X_train_mirror  # free them before the (larger) test set is encoded
        vkey = vocab.meta["cache_key"]
        if vkey not in test_cache:  # the test set is encoded only now, after training, and only once per vocabulary
            test_cache.clear()  # per-fold labelled vocabularies: keep only the current one
            test_cache[vkey] = encode_split(cfg, pdata.raw_dir, "test", test_store, pdata.test_idx, vocab, enc_args,
                                            mirror=aug.mirror_test, desc="encode test")
        X_test, X_test_mirror = test_cache[vkey]
        scores = decision_scores(fit.model, X_test, X_test_mirror)  # mirror_test: mean with the mirror image's
        y_pred = predict_from_scores(fit.model, scores)
        probabilities = softmax(scores, fit.temperature) if fit.temperature else None
        predictions[split_name] = y_pred
        split_scores[split_name] = (scores, probabilities)
        m = compute_metrics(pdata.y_test[pdata.test_idx], y_pred, pdata.class_names, scores=scores,
                            probabilities=probabilities)
        m.update({
            "split": split_name, "n_train": int(len(train_idx)), "best_C": fit.best_C,
            "cv_accuracy": fit.cv_best_score, "cv_scores": fit.cv_scores, "fit_seconds": fit.fit_seconds,
            "temperature": fit.temperature, "cv_log_loss": fit.cv_log_loss,
            "seconds": round(time.perf_counter() - t_split, 2),
            "vocabulary": {key: vocab.meta[key] for key in (
                "source", "k", "n_descriptors", "n_images", "descriptors_per_image", "wcss",
                "wcss_per_descriptor", "n_iter", "empty_words", "cache_key")},
        })
        logger.info("%s: test accuracy %.2f%% (+/- %.2f SE), macro-F1 %.3f, best C=%g",
                    split_name, 100 * m["accuracy"], 100 * m["accuracy_se"], m["macro_f1"], fit.best_C)
        per_split.append(m)
        atlas = None
        if save and linear_parts(fit.model) is not None:  # for the demo: what each visual word looks like
            atlas = build_word_atlas(train_store, train_idx, vocab.centers, use_rootsift=cfg.features.rootsift,
                                     n_images=min(1000, len(train_idx)), seed=cfg.seed)
        models.append({"split": split_name, "vocabulary": vocab.centers, "vocabulary_meta": vocab.meta,
                       "classifier": fit.model, "temperature": fit.temperature, "atlas": atlas})

    result = {
        "run_name": name, "experiment": cfg.experiment_name, "method": "dense_sift_bovw_svm",
        "source": v.source, "k": v.k, "protocol": cfg.data.protocol, "kernel": cfg.classifier.kernel,
        "n_descriptors": v.n_descriptors, "class_names": pdata.class_names,
        **aggregate_metrics(per_split, pdata.class_names),
        "per_split": per_split, "timings_s": timings,
        "runtime_s": round(time.perf_counter() - t_start, 1), "peak_ram_main_mb": peak_memory_mb(),
        "timestamp": now_iso(), "config": cfg.to_dict(), "versions": library_versions(),
    }
    logger.info("=== %s: accuracy %s, total %s, peak RAM (main process) %s MB ===", name, _accuracy_text(result),
                format_seconds(result["runtime_s"]), result["peak_ram_main_mb"])
    if save:
        payload = {"models": models, "config": cfg.to_dict(), "class_names": pdata.class_names,
                   "feature_params": params, "note": "load with joblib.load(); see stl10_bovw.pipeline"}
        _save_outputs(cfg, result, payload, paths, title=f"{name}\naccuracy {_accuracy_text(result)}",
                      pdata=pdata, predictions=predictions, split_scores=split_scores)
        upsert_csv_row(cfg.results_dir / "tables" / RESULTS_TABLE, _results_row(result))
        refresh_accuracy_plot(cfg)
    return result


# --------------------------------------------------------------------------- #
# Baseline (Step 2)
# --------------------------------------------------------------------------- #
def _baseline_features(cfg: Config, source: D.STL10Images, indices: np.ndarray, batch: int = 1000) -> np.ndarray:
    """Baseline features in batches, so only ~1,000 raw images are in RAM at a time."""
    blocks = []
    for start in range(0, len(indices), batch):
        images = source.get(indices[start:start + batch])
        if cfg.baseline.features == "tiny_image":
            blocks.append(tiny_image_features(images, cfg.baseline.tiny_size))
        else:
            blocks.append(color_histogram_features(images, cfg.baseline.hist_bins))
    return np.concatenate(blocks)


def run_baseline(cfg: Config, *, save: bool = True) -> dict:
    """Simple end-to-end baseline: raw tiny images (or colour histograms) + linear SVM."""
    set_global_seed(cfg.seed)
    name = baseline_run_name(cfg)
    paths = output_paths(cfg, name)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    logger.info("=== Baseline %s ===", name)
    pdata = prepare_protocol(cfg)
    train_src, test_src = D.STL10Images(pdata.raw_dir, "train"), D.STL10Images(pdata.raw_dir, "test")
    needed = np.unique(np.concatenate([idx for _, idx in pdata.splits]))
    with timed(f"Baseline features ({cfg.baseline.features})", timings, "features"):
        feats = _baseline_features(cfg, train_src, needed)
        F_train = np.zeros((len(train_src), feats.shape[1]), dtype=np.float32)
        F_train[needed] = feats
        F_test = _baseline_features(cfg, test_src, pdata.test_idx)
    clf_cfg = copy.deepcopy(cfg.classifier)
    clf_cfg.kernel, clf_cfg.standardize = "linear", True  # the baseline is always a linear SVM

    per_split, models = [], []
    predictions: dict[str, np.ndarray] = {}
    for split_name, train_idx in pdata.splits:
        fit = train_classifier(F_train[train_idx], pdata.y_train[train_idx], clf_cfg, seed=cfg.seed,
                               n_jobs=svm_jobs(cfg))
        predictions[split_name] = fit.model.predict(F_test)
        m = compute_metrics(pdata.y_test[pdata.test_idx], predictions[split_name], pdata.class_names)
        m.update({"split": split_name, "n_train": int(len(train_idx)), "best_C": fit.best_C,
                  "cv_accuracy": fit.cv_best_score, "cv_scores": fit.cv_scores, "fit_seconds": fit.fit_seconds})
        logger.info("%s: baseline test accuracy %.2f%%", split_name, 100 * m["accuracy"])
        per_split.append(m)
        models.append({"split": split_name, "classifier": fit.model})

    result = {
        "run_name": name, "experiment": cfg.experiment_name, "method": f"baseline_{cfg.baseline.features}",
        "source": "baseline", "k": None, "protocol": cfg.data.protocol, "kernel": "linear",
        "feature_dim": int(F_test.shape[1]), "class_names": pdata.class_names,
        **aggregate_metrics(per_split, pdata.class_names),
        "per_split": per_split, "timings_s": timings,
        "runtime_s": round(time.perf_counter() - t_start, 1), "peak_ram_main_mb": peak_memory_mb(),
        "timestamp": now_iso(), "config": cfg.to_dict(), "versions": library_versions(),
    }
    logger.info("=== %s: accuracy %s, total %s, peak RAM (main process) %s MB ===", name, _accuracy_text(result),
                format_seconds(result["runtime_s"]), result["peak_ram_main_mb"])
    if save:
        payload = {"models": models, "config": cfg.to_dict(), "class_names": pdata.class_names}
        _save_outputs(cfg, result, payload, paths, title=f"{name}\naccuracy {_accuracy_text(result)}",
                      pdata=pdata, predictions=predictions)
        row = _results_row(result)
        row["feature_dim"] = result["feature_dim"]
        upsert_csv_row(cfg.results_dir / "tables" / BASELINE_TABLE, row)
    return result


# --------------------------------------------------------------------------- #
# Experiments (Step 4): k sweep x vocabulary source
# --------------------------------------------------------------------------- #
def _config_signature(config_dict: dict) -> dict:
    """Config fields that change results (drop paths, n_jobs and logging).

    A config saved by an older version lacks the options added since (soft assignment, mirror images, ...);
    filling them with their defaults first lets an old run still count as "already done".
    """
    try:
        d = config_from_dict(copy.deepcopy(config_dict)).to_dict()
    except Exception:  # noqa: BLE001 - not a valid config: compare as it is
        d = copy.deepcopy(config_dict)
    for key in ("n_jobs", "log_level", "paths", "resolved_paths"):
        d.pop(key, None)
    return d


def variant_suffix(cfg: Config) -> str:
    """File-name suffix for sweep-level outputs: empty for the default (full protocol, linear SVM)."""
    variant = (cfg.data.protocol, cfg.classifier.kernel)
    return "" if variant == ("full", "linear") else f"_{variant[0]}_{variant[1]}"


def accuracy_plot_path(cfg: Config) -> Path:
    return cfg.results_dir / "figures" / f"accuracy_vs_k{variant_suffix(cfg)}.png"


def refresh_accuracy_plot(cfg: Config) -> Path | None:
    """Redraw accuracy-vs-k from every matching row of the results table."""
    table = cfg.results_dir / "tables" / RESULTS_TABLE
    if not table.exists():
        return None
    df = pd.read_csv(table)
    sel = df[(df["experiment"] == cfg.experiment_name) & (df["protocol"] == cfg.data.protocol)
             & (df["kernel"] == cfg.classifier.kernel)]
    if sel["k"].nunique() < 2:  # an "effect of vocabulary size" needs at least two sizes
        return None
    baseline = None
    bpath = output_paths(cfg, baseline_run_name(cfg))["metrics"]
    if bpath.exists():
        baseline = (f"Baseline ({cfg.baseline.features.replace('_', ' ')})", float(load_json(bpath)["accuracy_mean"]))
    title = (f"Effect of vocabulary size ({cfg.experiment_name}, {cfg.data.protocol} protocol, "
             f"{cfg.classifier.kernel} SVM)")
    return plot_accuracy_vs_k(sel, accuracy_plot_path(cfg), title=title, baseline=baseline)


def run_sweep(cfg: Config, sources: list[str], k_values: list[int], *, skip_existing: bool = False) -> pd.DataFrame:
    """Run every (source, k) combination; returns the matching results rows."""
    combos = list(product(sources, k_values))
    t0 = time.perf_counter()
    n_done = 0
    for i, (source, k) in enumerate(combos, 1):
        run_cfg = copy.deepcopy(cfg)
        run_cfg.vocabulary.source, run_cfg.vocabulary.k = source, k
        run_cfg.validate()
        name = run_name(run_cfg)
        mpath = output_paths(run_cfg, name)["metrics"]
        if skip_existing and mpath.exists():
            old = load_json(mpath)
            if _config_signature(old.get("config", {})) == _config_signature(run_cfg.to_dict()):
                logger.info("[%d/%d] %s: already done, skipping (--skip-existing)", i, len(combos), name)
                upsert_csv_row(run_cfg.results_dir / "tables" / RESULTS_TABLE, _results_row(old))
                continue
        elapsed = time.perf_counter() - t0
        eta = ""
        if n_done:  # rough: larger k values take longer than the average so far
            eta = f", rough time left {format_seconds(elapsed / n_done * (len(combos) - i + 1))}"
        logger.info("[%d/%d] %s (elapsed %s%s)", i, len(combos), name, format_seconds(elapsed), eta)
        run_bovw(run_cfg)
        n_done += 1
    refresh_accuracy_plot(cfg)
    df = pd.read_csv(cfg.results_dir / "tables" / RESULTS_TABLE)
    names = {run_name(_with(cfg, s, k)) for s, k in combos}
    return df[df["run_name"].isin(names)].sort_values(["source", "k"]).reset_index(drop=True)


def _with(cfg: Config, source: str, k: int) -> Config:
    c = copy.deepcopy(cfg)
    c.vocabulary.source, c.vocabulary.k = source, k
    return c
