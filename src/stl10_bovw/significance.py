"""Is the labelled-vs-unlabelled difference real? McNemar's test (Steps 4-5).

Why a statistical test? The two vocabularies can differ by less than one
percentage point on the same 8,000 test images. The binomial standard error in
``evaluation.py`` (about 0.55 points) describes the noise of ONE accuracy. But
both classifiers are scored on the SAME images, so their results are paired.
McNemar's test uses that pairing to ask: could a gap this size be chance?

How it works (McNemar, 1947). Only the images where exactly one of the two
classifiers is right say anything about which one is better:

    b = images only A gets right        c = images only B gets right

Images that both get right, or both get wrong, cancel out. The accuracy
difference is exactly acc_B - acc_A = (c - b) / n_test. If A and B were equally
good, each of the b + c disagreements would be a fair coin flip, so
b ~ Binomial(b + c, 1/2). The exact two-sided p-value is the probability of a
split at least as uneven as the observed one. p < 0.05 means a gap this large
would rarely happen by chance.

"Not significant" does not mean "equal". The 95% confidence interval answers how
large the real difference could be. For paired results the standard error of
acc_B - acc_A is sqrt((b + c)/n - ((c - b)/n)^2) / sqrt(n), and the interval is
the difference +/- 1.96 standard errors.

Several vocabulary sizes means several tests. Testing 6 values of k at the 5%
level gives up to a 1 - 0.95**6 = 26% chance of at least one false
"significant" result. Holm's correction (Holm, 1979) raises the p-values so
that this family-wise error rate stays at 5%.

Lectures 5, 11 and 12 do not cover this. McNemar's test is the standard way to
compare two classifiers evaluated on one test set (Dietterich, 1998, "Approximate
statistical tests for comparing supervised classification learning algorithms",
Neural Computation 10(7)).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .pipeline import RESULTS_TABLE, output_paths, run_name, variant_suffix
from .utils import load_json

SOURCES = ("unlabeled", "labeled")  # A = unlabelled (the brief's method), B = labelled (the comparison)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test for two classifiers A and B that labelled the same test images.

    Returns the 2x2 agreement counts, both accuracies, ``diff_images`` (= c - b: how many
    more test images B gets right), ``diff_se`` (standard error of acc_B - acc_A, a fraction),
    the exact two-sided ``p_value``, and the classic continuity-corrected chi-square statistic
    ``chi2`` = (|b - c| - 1)^2 / (b + c) with its ``p_chi2``. When b + c is in the hundreds,
    the two p-values are practically equal.
    """
    y_true, pred_a, pred_b = (np.asarray(v) for v in (y_true, pred_a, pred_b))
    if y_true.ndim != 1 or pred_a.shape != y_true.shape or pred_b.shape != y_true.shape:
        raise ValueError(f"y_true, pred_a and pred_b must be 1-D and equally long; got shapes "
                         f"{y_true.shape}, {pred_a.shape}, {pred_b.shape}")
    if y_true.size == 0:
        raise ValueError("no test images to compare")
    a_right, b_right = pred_a == y_true, pred_b == y_true
    only_a = int(np.count_nonzero(a_right & ~b_right))  # b
    only_b = int(np.count_nonzero(~a_right & b_right))  # c
    disagreements = only_a + only_b
    if disagreements == 0:  # identical correctness on every image: nothing to test
        chi2, p_chi2, p_exact = 0.0, 1.0, 1.0
    else:
        chi2 = max(abs(only_a - only_b) - 1, 0) ** 2 / disagreements
        p_chi2 = float(stats.chi2.sf(chi2, df=1))
        p_exact = float(stats.binomtest(only_a, disagreements, 0.5).pvalue)
    n = y_true.size
    diff_var = (disagreements / n - ((only_b - only_a) / n) ** 2) / n  # paired-proportions variance
    return {
        "n_test": int(n),
        "acc_a": float(a_right.mean()),
        "acc_b": float(b_right.mean()),
        "both_right": int(np.count_nonzero(a_right & b_right)),
        "only_a_right": only_a,
        "only_b_right": only_b,
        "both_wrong": int(np.count_nonzero(~a_right & ~b_right)),
        "diff_images": only_b - only_a,
        "diff_se": float(np.sqrt(max(diff_var, 0.0))),
        "chi2": float(chi2),
        "p_chi2": p_chi2,
        "p_value": p_exact,
    }


def holm_adjust(p_values) -> np.ndarray:
    """Holm-adjusted p-values, so that "adjusted p < alpha" keeps the family-wise error <= alpha.

    Sort the m p-values from smallest to largest, multiply the i-th smallest (i = 0, 1, ...)
    by (m - i), carry the running maximum forward so the order is kept, and cap at 1.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running_max = max(running_max, (p.size - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def summarize_over_splits(df: pd.DataFrame) -> pd.DataFrame:
    """One row per k from a multi-split (folds) comparison table: how consistent is the gap?

    Mean and SD of the per-fold difference (labelled - unlabelled, in points), in how many
    folds each vocabulary is ahead, and in how many folds McNemar's test is significant.

    Why a sign test as well? A single fold's McNemar test compares two particular trained
    classifiers; with only 1,000 training images the C picked by cross-validation varies from
    fold to fold and can move one fold's accuracy by a few points either way. The sign test
    asks the fold-level question instead: if neither vocabulary were better, each fold would be
    a coin flip for which one comes out ahead. ``p_sign`` is the exact two-sided binomial
    p-value of the observed split (ties left out), ``p_sign_holm`` its Holm correction over
    the k values. It is approximate: the folds share the test set and some training images,
    so they are not fully independent.
    """
    g = df.groupby("k", sort=True)
    out = pd.DataFrame({
        "n_splits": g.size(),
        "acc_unlabeled_mean": g["acc_unlabeled"].mean(),
        "acc_labeled_mean": g["acc_labeled"].mean(),
        "diff_points_mean": g["diff_points"].mean(),
        "diff_points_sd": g["diff_points"].std(ddof=1),
        "labeled_ahead": g["diff_images"].apply(lambda d: int((d > 0).sum())),
        "unlabeled_ahead": g["diff_images"].apply(lambda d: int((d < 0).sum())),
        "n_significant": g["significant"].sum().astype(int),
    }).reset_index()
    decided = out["labeled_ahead"] + out["unlabeled_ahead"]  # folds with equal accuracy are left out
    out["p_sign"] = [float(stats.binomtest(int(a), int(n), 0.5).pvalue) if n else 1.0
                     for a, n in zip(out["labeled_ahead"], decided)]
    out["p_sign_holm"] = holm_adjust(out["p_sign"].to_numpy())
    return out


def mcnemar_table_path(cfg: Config) -> Path:
    """Where the comparison table goes; the same naming as the accuracy-vs-k figure."""
    return cfg.results_dir / "tables" / f"mcnemar_labeled_vs_unlabeled{variant_suffix(cfg)}.csv"


def _with_source_and_k(cfg: Config, source: str, k: int) -> Config:
    c = copy.deepcopy(cfg)
    c.vocabulary.source, c.vocabulary.k = source, int(k)
    return c


def finished_k_values(cfg: Config) -> list[int]:
    """Vocabulary sizes with a finished run for BOTH sources (from the results table)."""
    table = cfg.results_dir / "tables" / RESULTS_TABLE
    if not table.exists():
        raise FileNotFoundError(f"No results table at {table}: run `python scripts/run_experiments.py` first.")
    df = pd.read_csv(table)
    df = df[(df["experiment"] == cfg.experiment_name) & (df["protocol"] == cfg.data.protocol)
            & (df["kernel"] == cfg.classifier.kernel)]
    ks = [set(df.loc[df["source"] == s, "k"].astype(int)) for s in SOURCES]
    return sorted(ks[0] & ks[1])


def load_predictions(cfg: Config, name: str) -> pd.DataFrame | None:
    """A run's saved test predictions (None if missing), checked against its metrics JSON."""
    paths = output_paths(cfg, name)
    if not paths["predictions"].exists():
        return None
    df = pd.read_csv(paths["predictions"])
    if paths["metrics"].exists():  # guard against a stale predictions file
        recorded = {m["split"]: m["accuracy"] for m in load_json(paths["metrics"])["per_split"]}
        for col in (c for c in df.columns if c.startswith("pred_")):
            split = col.removeprefix("pred_")
            acc = float((df[col] == df["true_label"]).mean())
            if split not in recorded or not np.isclose(acc, recorded[split], rtol=0, atol=1e-9):
                raise ValueError(f"{paths['predictions'].name} does not match {paths['metrics'].name} "
                                 f"(split {split}): re-run {name}")
    return df


def compare_vocabulary_sources(cfg: Config, k_values: list[int] | None = None,
                               alpha: float = 0.05) -> tuple[pd.DataFrame, list[str]]:
    """McNemar's test, unlabelled (A) vs labelled (B) vocabulary, at every k and split.

    ``k_values`` defaults to every k with finished runs for both sources. Returns the table
    (one row per k and split, also saved to ``mcnemar_table_path(cfg)``) and the names of the
    runs without a predictions file (runs made before predictions were saved: re-run them).
    """
    if k_values is None:
        k_values = finished_k_values(cfg)
    z95 = float(stats.norm.ppf(0.975))  # 1.96: half-width of a 95% interval in standard errors
    rows, missing = [], []
    for k in sorted({int(k) for k in k_values}):
        names = {s: run_name(_with_source_and_k(cfg, s, k)) for s in SOURCES}
        preds = {s: load_predictions(cfg, names[s]) for s in SOURCES}
        missing += [names[s] for s in SOURCES if preds[s] is None]
        if any(p is None for p in preds.values()):
            continue
        a, b = preds["unlabeled"], preds["labeled"]
        if not (a["test_index"].equals(b["test_index"]) and a["true_label"].equals(b["true_label"])):
            raise ValueError(f"k={k}: the two runs were evaluated on different test images")
        splits = [c for c in a.columns if c.startswith("pred_")]
        if splits != [c for c in b.columns if c.startswith("pred_")]:
            raise ValueError(f"k={k}: the two runs have different splits ({splits} vs {list(b.columns)})")
        for col in splits:
            r = mcnemar_test(a["true_label"].to_numpy(), a[col].to_numpy(), b[col].to_numpy())
            diff_points = 100 * (r["acc_b"] - r["acc_a"])
            rows.append({
                "k": k, "split": col.removeprefix("pred_"), "n_test": r["n_test"],
                "acc_unlabeled": r["acc_a"], "acc_labeled": r["acc_b"],
                "diff_images": r["diff_images"], "diff_points": diff_points,
                "ci95_low_points": diff_points - z95 * 100 * r["diff_se"],
                "ci95_high_points": diff_points + z95 * 100 * r["diff_se"],
                "only_unlabeled_right": r["only_a_right"], "only_labeled_right": r["only_b_right"],
                "both_right": r["both_right"], "both_wrong": r["both_wrong"],
                "chi2": r["chi2"], "p_chi2": r["p_chi2"], "p_value": r["p_value"],
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_adjust(df["p_value"].to_numpy())
        df["significant"] = df["p_holm"] < alpha
        path = mcnemar_table_path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format="%.6g")
    return df, missing
