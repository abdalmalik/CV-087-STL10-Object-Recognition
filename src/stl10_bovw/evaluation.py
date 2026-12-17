"""Evaluation metrics: accuracy, precision, recall, F1, top-k accuracy, calibration, confusion matrix.

Definitions for one class c (L11 slides call them per-class rates):
    precision_c = TP / (TP + FP): of the images predicted as c, the share that really are c
    recall_c    = TP / (TP + FN): of the images of class c, the share found (= per-class accuracy)
    F1_c        = 2 * precision * recall / (precision + recall)
Macro averages weight every class equally. STL-10's test set has exactly 800 images per class,
so macro recall equals accuracy and weighted averages equal macro ones.

With class scores, two more questions can be answered:
    top-k accuracy  is the true class among the k highest scores? (how close the misses are)
    calibration     when the model says "70% sure", is it right about 70% of the time?
                    Expected calibration error (ECE): the confidence of the predicted class is
                    put in 10 bins; ECE = sum_b (n_b / n) * |accuracy_b - mean confidence_b|.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def top_k_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Share of images whose true class is among the k highest scores (ties count against the model)."""
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    true_score = scores[np.arange(len(y_true)), y_true]
    rank = (scores > true_score[:, None]).sum(axis=1) + 1  # 1 = the highest score
    return float(np.mean(rank <= k))


def calibration_bins(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table: per confidence bin, the number of images, mean confidence and accuracy."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == np.asarray(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = which == b
        rows.append({"bin_low": edges[b], "bin_high": edges[b + 1], "n": int(sel.sum()),
                     "mean_confidence": float(confidence[sel].mean()) if sel.any() else float("nan"),
                     "accuracy": float(correct[sel].mean()) if sel.any() else float("nan")})
    return pd.DataFrame(rows)


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    table = calibration_bins(y_true, probabilities, n_bins)
    used = table[table["n"] > 0]
    return float((used["n"] / used["n"].sum() * (used["accuracy"] - used["mean_confidence"]).abs()).sum())


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
                    scores: np.ndarray | None = None, probabilities: np.ndarray | None = None) -> dict:
    """Metrics for one train/test split.

    ``accuracy_se`` is the binomial standard error sqrt(p(1-p)/n) of the test
    accuracy: with 8,000 test images it is about 0.5 percentage points, so
    smaller differences between two vocabularies are within noise.
    ``scores`` (SVM scores) add top-2/top-3 accuracy; ``probabilities`` (calibrated) add the
    log-loss and the expected calibration error.
    """
    n_classes = len(class_names)
    labels = np.arange(n_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = float(accuracy_score(y_true, y_pred))
    support = cm.sum(axis=1)
    per_class = np.divide(cm.diagonal(), support, out=np.zeros(n_classes), where=support > 0)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                               zero_division=0)
    out = {
        "accuracy": acc,
        "accuracy_se": math.sqrt(acc * (1 - acc) / len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class_accuracy": {name: float(v) for name, v in zip(class_names, per_class)},
        "per_class_precision": {name: float(v) for name, v in zip(class_names, precision)},
        "per_class_recall": {name: float(v) for name, v in zip(class_names, recall)},
        "per_class_f1": {name: float(v) for name, v in zip(class_names, f1)},
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y_true)),
    }
    if scores is not None:
        out["top2_accuracy"] = top_k_accuracy(y_true, scores, 2)
        out["top3_accuracy"] = top_k_accuracy(y_true, scores, 3)
    if probabilities is not None:
        p_true = np.clip(np.asarray(probabilities)[np.arange(len(y_true)), np.asarray(y_true)], 1e-12, 1.0)
        out["log_loss"] = float(-np.mean(np.log(p_true)))
        out["ece"] = expected_calibration_error(y_true, probabilities)
        out["mean_confidence"] = float(np.asarray(probabilities).max(axis=1).mean())
    return out


def classification_report_table(metrics: dict, class_names: list[str]) -> pd.DataFrame:
    """Per-class precision / recall / F1 / support, plus macro and weighted averages, from saved metrics.

    Works for older metrics files too: it falls back to the confusion matrix, which every run saved.
    """
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    tp = cm.diagonal()
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    df = pd.DataFrame({"class": class_names, "precision": precision, "recall": recall, "f1": f1,
                       "support": support.astype(int)})
    weights = support / support.sum()
    summary = pd.DataFrame([
        {"class": "macro avg", "precision": precision.mean(), "recall": recall.mean(), "f1": f1.mean(),
         "support": int(support.sum())},
        {"class": "weighted avg", "precision": (precision * weights).sum(), "recall": (recall * weights).sum(),
         "f1": (f1 * weights).sum(), "support": int(support.sum())},
    ])
    return pd.concat([df, summary], ignore_index=True)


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
    out = {
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if multi else float("nan"),
        "accuracy_se": float(np.mean([m["accuracy_se"] for m in per_split])),
        "macro_f1_mean": float(f1s.mean()),
        "macro_f1_std": float(f1s.std(ddof=1)) if multi else float("nan"),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        "n_splits": len(per_split),
    }
    for key in ("macro_precision", "macro_recall", "weighted_f1", "top2_accuracy", "top3_accuracy", "log_loss",
                "ece"):
        if all(key in m for m in per_split):
            out[f"{key}_mean"] = float(np.mean([m[key] for m in per_split]))
    for key in ("per_class_precision", "per_class_recall", "per_class_f1"):
        if all(key in m for m in per_split):
            out[key] = {c: float(np.mean([m[key][c] for m in per_split])) for c in class_names}
    return out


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


def save_scores_csv(test_idx: np.ndarray, y_true: np.ndarray, scores: np.ndarray, probabilities: np.ndarray | None,
                    class_names: list[str], path: Path) -> Path:
    """Per-image class scores of a single-split run: ``score_<class>`` (SVM) and ``prob_<class>`` (calibrated).

    They give top-k accuracy, the reliability diagram and the confidence of every error, without the model.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"test_index": np.asarray(test_idx, dtype=np.int64),
                       "true_label": np.asarray(y_true, dtype=np.int64)})
    for c, name in enumerate(class_names):
        df[f"score_{name}"] = np.asarray(scores, dtype=np.float64)[:, c]
    if probabilities is not None:
        for c, name in enumerate(class_names):
            df[f"prob_{name}"] = np.asarray(probabilities, dtype=np.float64)[:, c]
    df.to_csv(path, index=False, float_format="%.7g")  # 7 significant digits: tiny probabilities keep their size
    return path
