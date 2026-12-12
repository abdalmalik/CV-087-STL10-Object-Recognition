"""Step 1: look at the data - a grid of 50 random labelled samples + class counts.

Saves
    results/figures/samples_grid.png            50 random labelled training images
    results/figures/unlabeled_samples_grid.png  20 random unlabelled images
    results/tables/class_distribution.csv       images per class: train, test, each fold

Open samples_grid.png and check that the images are upright and not mirrored
(this validates the column-major -> row-major transpose in data.py).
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

import numpy as np
import pandas as pd

from stl10_bovw import data as D
from stl10_bovw.config import add_common_args, config_from_args
from stl10_bovw.plotting import plot_image_grid
from stl10_bovw.utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--n-samples", type=int, default=50, help="labelled samples in the grid")
    parser.add_argument("--n-unlabeled", type=int, default=20, help="unlabelled samples in the second grid")
    args = parser.parse_args()
    cfg = config_from_args(args)
    setup_logging(cfg.log_level)

    raw = D.ensure_dataset(cfg.data_dir)
    summary = D.verify_dataset(raw, official=False)
    names = summary["class_names"]
    train = D.STL10Images(raw, "train")
    unlabeled = D.STL10Images(raw, "unlabeled")
    y_train = D.load_labels(raw, "train")
    y_test = D.load_labels(raw, "test")
    rng = np.random.default_rng(cfg.seed)
    fig_dir = cfg.results_dir / "figures"
    table_dir = cfg.results_dir / "tables"

    # 1) 50 random labelled samples with their class names
    idx = np.sort(rng.choice(len(train), size=args.n_samples, replace=False))
    grid = plot_image_grid(train.get(idx), [f"{names[y_train[i]]} (#{i})" for i in idx],
                           fig_dir / "samples_grid.png", ncols=10,
                           suptitle=f"{args.n_samples} random labelled STL-10 training images (96x96)")
    # 2) unlabelled samples (note: they also contain classes outside the 10)
    uidx = np.sort(rng.choice(len(unlabeled), size=args.n_unlabeled, replace=False))
    ugrid = plot_image_grid(unlabeled.get(uidx), [f"unlabelled #{i}" for i in uidx],
                            fig_dir / "unlabeled_samples_grid.png", ncols=10,
                            suptitle=f"{args.n_unlabeled} random unlabelled images (no labels; other classes too)")

    # 3) class distribution per split and per official fold
    table = pd.DataFrame({"class": names,
                          "train": np.bincount(y_train, minlength=len(names)),
                          "test": np.bincount(y_test, minlength=len(names))})
    for f, fold in enumerate(D.load_folds(raw, n_train=len(y_train))):
        table[f"fold{f}"] = np.bincount(y_train[fold], minlength=len(names))
    table.loc[len(table)] = ["TOTAL", *table.drop(columns="class").sum().tolist()]
    table_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_dir / "class_distribution.csv", index=False)

    print("\nImages per split:")
    for split, info in summary["splits"].items():
        print(f"  {split:10s} {info['n_images']:>7,}")
    print("\nImages per class (train / test / official folds):")
    print(table.to_string(index=False))
    sample = train.get(np.arange(min(500, len(train)))).astype(np.float64)
    print("\nMean RGB of 500 training images:", np.round(sample.mean(axis=(0, 1, 2)), 1).tolist())
    print(f"\nSaved {grid}\n      {ugrid}\n      {table_dir / 'class_distribution.csv'}")
    print("Check the grid: animals/vehicles should be upright and not mirrored.")
    print("Next: edit docs/problem_statement.md, then run python scripts/run_baseline.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
