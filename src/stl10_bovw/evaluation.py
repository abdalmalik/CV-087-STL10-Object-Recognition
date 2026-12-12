"""Evaluation metrics: accuracy, per-class accuracy, macro-F1, confusion matrix."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    """Metrics for one train/test split.

    ``accuracy_se`` is the binomial standard error sqrt(p(1-p)/n) of the test
    accuracy: with 8,000 test images it is about 0.5 percentage points, so
    smaller differences between two vocabularies are within noise.
    """
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    acc = float(accuracy_score(y_true, y_pred))
    support = cm.sum(axis=1)
    per_class = np.divide(cm.diagonal(), support, out=np.zeros(n_classes), where=support > 0)
    return {
        "accuracy": acc,
        "accuracy_se": math.sqrt(acc * (1 - acc) / len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=np.arange(n_classes),
                                   zero_division=0)),
        "per_class_accuracy": {name: float(v) for name, v in zip(class_names, per_class)},
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y_true)),
    }


def aggregate_metrics(per_split: list[dict], class_names: list[str]) -> dict:
    """Combine split results: mean +/- std over folds, summed confusion matrix.

    For the ``full`` protocol there is one split, so the std is undefined (NaN);
    use ``accuracy_se`` as the uncertainty instead.
    """
    accs = np.array([m["accuracy"] for m in per_split])
    f1s = np.array([m["macro_f1"] for m in per_split])
    multi = len(per_split) > 1
    cm = np.sum([np.array(m["confusion_matrix"]) for m in per_split], axis=0)
    per_class = {c: float(np.mean([m["per_class_accuracy"][c] for m in per_split])) for c in class_names}
    return {
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if multi else float("nan"),
        "accuracy_se": float(np.mean([m["accuracy_se"] for m in per_split])),
        "macro_f1_mean": float(f1s.mean()),
        "macro_f1_std": float(f1s.std(ddof=1)) if multi else float("nan"),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        "n_splits": len(per_split),
    }


def normalize_confusion(cm: np.ndarray) -> np.ndarray:
    """Row-normalised confusion matrix: row i = how class i was classified."""
    cm = np.asarray(cm, dtype=np.float64)
    rows = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)


def save_confusion_csv(cm: np.ndarray, class_names: list[str], path: Path, normalized: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = normalize_confusion(cm).round(4) if normalized else np.asarray(cm, dtype=np.int64)
    df = pd.DataFrame(data, index=[f"true_{c}" for c in class_names], columns=[f"pred_{c}" for c in class_names])
    df.to_csv(path)
    return path


def save_predictions_csv(test_idx: np.ndarray, y_true: np.ndarray, predictions: dict[str, np.ndarray],
                         path: Path) -> Path:
    """Per-image test predictions: one row per test image, one ``pred_<split>`` column per split.

    Labels are class indices 0..9 (names in the run's metrics JSON). Why keep them? Accuracies
    and confusion matrices are summaries; comparing two runs *image by image* (McNemar's test,
    ``significance.py``) needs to know which images each run got right.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"test_index": np.asarray(test_idx, dtype=np.int64),
                       "true_label": np.asarray(y_true, dtype=np.int64)})
    for split_name, y_pred in predictions.items():
        df[f"pred_{split_name}"] = np.asarray(y_pred, dtype=np.int64)
    df.to_csv(path, index=False)
    return path
