"""Steps 4-5: is the labelled-vs-unlabelled difference significant? McNemar's test.

For every vocabulary size k with finished runs for both sources, compares the
unlabelled and the labelled vocabulary on the same test images, image by image,
using the predictions every run saves in results/predictions/. Writes
    results/tables/mcnemar_labeled_vs_unlabeled.csv

Needs only the results folder (no dataset, no training): it takes seconds.
Runs made before predictions were saved must be re-run first
(python scripts/run_experiments.py).

Examples:
    python scripts/compare_vocabularies.py                       # default config, full protocol
    python scripts/compare_vocabularies.py --config configs/quick.yaml
    python scripts/compare_vocabularies.py --protocol folds      # one test per fold
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

try:  # use the source tree if the package was not installed with `pip install -e .`
    import stl10_bovw  # noqa: F401
except ImportError:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import sys

import pandas as pd

from stl10_bovw.config import KERNELS, PROTOCOLS, add_common_args, config_from_args
from stl10_bovw.significance import compare_vocabulary_sources, mcnemar_table_path, summarize_over_splits


def _report(df: pd.DataFrame) -> pd.DataFrame:
    """The table as printed: percentages and readable column names."""
    out = pd.DataFrame({
        "k": df["k"],
        "unlabelled": (100 * df["acc_unlabeled"]).map("{:.2f}%".format),
        "labelled": (100 * df["acc_labeled"]).map("{:.2f}%".format),
        "labelled - unlabelled": [f"{d:+d} images ({p:+.2f} pts)" for d, p in zip(df["diff_images"], df["diff_points"])],
        "95% CI (pts)": [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in zip(df["ci95_low_points"], df["ci95_high_points"])],
        "only unl. right": df["only_unlabeled_right"],
        "only lab. right": df["only_labeled_right"],
        "p (exact)": df["p_value"].map("{:.3g}".format),
        "p (Holm)": df["p_holm"].map("{:.3g}".format),
        "significant": df["significant"].map({True: "yes", False: "no"}),
    })
    if set(df["split"]) != {"full"}:
        out.insert(1, "split", df["split"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--k-list", "--k", dest="k_list", type=int, nargs="+", default=None,
                        help="vocabulary sizes to compare (default: every k with runs for both sources)")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=None)
    parser.add_argument("--kernel", choices=KERNELS, default=None)
    parser.add_argument("--alpha", type=float, default=0.05, help="significance level after Holm correction")
    args = parser.parse_args()
    cfg = config_from_args(args, {"data.protocol": args.protocol, "classifier.kernel": args.kernel})

    try:
        df, missing = compare_vocabulary_sources(cfg, args.k_list, alpha=args.alpha)
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if missing:
        print("No saved predictions for: " + ", ".join(missing))
        print("  Runs made before predictions were saved must be re-run: python scripts/run_experiments.py\n")
    if df.empty:
        print("Nothing to compare: no vocabulary size has predictions for both sources.")
        return 1

    n_test = int(df["n_test"].iloc[0])
    print(f"McNemar's test, unlabelled vs labelled vocabulary ({cfg.experiment_name}, {cfg.data.protocol} protocol, "
          f"{cfg.classifier.kernel} SVM); both runs are scored on the same {n_test:,} test images.")
    print(f"95% CI: plausible range of the true accuracy difference. p (Holm) is corrected for the {len(df)} tests; "
          f"'significant' means p (Holm) < {args.alpha:g}.\n")
    print(_report(df).to_string(index=False))
    multi = df["split"].nunique() > 1  # folds protocol: also summarise per k over the folds
    if multi:
        summ = summarize_over_splits(df)
        summary = pd.DataFrame({
            "k": summ["k"],
            "unlabelled (mean)": (100 * summ["acc_unlabeled_mean"]).map("{:.2f}%".format),
            "labelled (mean)": (100 * summ["acc_labeled_mean"]).map("{:.2f}%".format),
            "labelled - unlabelled": [f"{m:+.2f} +/- {sd:.2f} pts" for m, sd in
                                      zip(summ["diff_points_mean"], summ["diff_points_sd"])],
            "labelled ahead": [f"{a}/{t}" for a, t in zip(summ["labeled_ahead"], summ["n_splits"])],
            "unlabelled ahead": [f"{a}/{t}" for a, t in zip(summ["unlabeled_ahead"], summ["n_splits"])],
            "significant": [f"{a}/{t}" for a, t in zip(summ["n_significant"], summ["n_splits"])],
            "sign test p": summ["p_sign"].map("{:.3g}".format),
            "sign test p (Holm)": summ["p_sign_holm"].map("{:.3g}".format),
        })
        print(f"\nSummary over the {int(summ['n_splits'].max())} splits (difference: mean +/- SD over folds; "
              f"'significant': folds with p (Holm) < {args.alpha:g}; sign test: is one vocabulary ahead in more "
              f"folds than chance would give?):\n")
        print(summary.to_string(index=False))
        summary_path = mcnemar_table_path(cfg).with_name(mcnemar_table_path(cfg).stem + "_summary.csv")
        summ.to_csv(summary_path, index=False, float_format="%.6g")

    label = "Per-fold McNemar tests" if multi else "McNemar's test"
    sig = df[df["significant"]]
    if sig.empty:
        print(f"\n{label}: no difference is significant at alpha = {args.alpha:g} after Holm correction; "
              "the gaps between the two vocabularies are consistent with chance.")
    else:
        where = ", ".join(f"k = {k} (" + ("" if split == "full" else f"{split}, ")
                          + ("labelled" if d > 0 else "unlabelled") + " better)"
                          for k, split, d in zip(sig["k"], sig["split"], sig["diff_images"]))
        print(f"\n{label}, significant at alpha = {args.alpha:g} after Holm correction: {where}.")
    if multi:
        sign_sig = summ[summ["p_sign_holm"] < args.alpha]
        if sign_sig.empty:
            print(f"Sign test over folds: at no k is one vocabulary ahead in significantly more folds "
                  f"(alpha = {args.alpha:g}, Holm-corrected).")
        else:
            print("Sign test over folds, significant after Holm correction at: "
                  + ", ".join(f"k = {k}" for k in sign_sig["k"]) + ".")
    print(f"\nTable: {mcnemar_table_path(cfg)}")
    if multi:
        print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
