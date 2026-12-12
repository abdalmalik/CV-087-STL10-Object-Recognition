"""Steps 3/5: one full run of the main method.

dense SIFT -> k-means vocabulary (unlabelled or labelled images) -> BoVW
histograms -> SVM (C tuned by CV on training data) -> test-set evaluation.

Examples:
    python scripts/train.py --config configs/quick.yaml       # smoke test, about 10 s
    python scripts/train.py                                   # default: unlabelled vocabulary, k=500
    python scripts/train.py --vocab-source labeled --k 1000
    python scripts/train.py --protocol folds --n-jobs 4
    python scripts/train.py --set vocabulary.n_descriptors=50000 --set encoding.hellinger=true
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

from stl10_bovw.config import KERNELS, PROTOCOLS, VOCAB_SOURCES, add_common_args, config_from_args
from stl10_bovw.pipeline import output_paths, run_bovw, run_name
from stl10_bovw.utils import format_seconds, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--k", type=int, default=None, help="vocabulary size (number of visual words)")
    parser.add_argument("--vocab-source", choices=VOCAB_SOURCES, default=None, help="where the vocabulary comes from")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=None, help="full (5k/8k) or folds (official)")
    parser.add_argument("--kernel", choices=KERNELS, default=None, help="SVM kernel")
    args = parser.parse_args()
    cfg = config_from_args(args, {"vocabulary.k": args.k, "vocabulary.source": args.vocab_source,
                                  "data.protocol": args.protocol, "classifier.kernel": args.kernel})
    name = run_name(cfg)
    paths = output_paths(cfg, name)
    setup_logging(cfg.log_level, paths["log"])

    r = run_bovw(cfg)
    print(f"\nRun {name}")
    if r["n_splits"] > 1:
        print(f"  accuracy        {100 * r['accuracy_mean']:.2f}% +/- {100 * r['accuracy_std']:.2f} "
              f"(mean +/- SD over {r['n_splits']} folds; chance = 10%)")
    else:
        print(f"  accuracy        {100 * r['accuracy_mean']:.2f}% (+/- {100 * r['accuracy_se']:.2f} SE on "
              f"{r['per_split'][0]['n_test']} test images; chance = 10%)")
    print(f"  macro-F1        {r['macro_f1_mean']:.3f}")
    print("  per-class acc.  " + ", ".join(f"{c} {100 * a:.0f}%" for c, a in r["per_class_accuracy"].items()))
    print(f"  best C          {', '.join(f'{m['best_C']:g}' for m in r['per_split'])}")
    vocab = r["per_split"][0]["vocabulary"]
    print(f"  vocabulary      {vocab['source']}, k={vocab['k']}, {vocab['n_descriptors']:,} descriptors "
          f"from {vocab['n_images']:,} images")
    print(f"  runtime         {format_seconds(r['runtime_s'])} "
          f"({', '.join(f'{k} {format_seconds(v)}' for k, v in r['timings_s'].items())})")
    print(f"  peak RAM        {r['peak_ram_main_mb']} MB (main process; each worker adds ~100-200 MB)")
    print(f"  saved           {paths['metrics']}\n                  {paths['cm_png']}\n"
          f"                  {paths['predictions']}\n                  {paths['model']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
