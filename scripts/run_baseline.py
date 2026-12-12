"""Step 2: simple end-to-end baseline that gives a first number.

Features: 32x32 grayscale pixels ("tiny image", default) or an 8x8x8 RGB colour
histogram, then a standardised linear SVM with C tuned by cross-validation.
It is kept permanently so the main method can be compared against it.

Examples:
    python scripts/run_baseline.py                          # full protocol, tiny images
    python scripts/run_baseline.py --features color_hist
    python scripts/run_baseline.py --config configs/quick.yaml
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

from stl10_bovw.config import BASELINE_FEATURES, PROTOCOLS, add_common_args, config_from_args
from stl10_bovw.pipeline import baseline_run_name, output_paths, run_baseline
from stl10_bovw.utils import format_seconds, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--features", choices=BASELINE_FEATURES, default=None, help="baseline features")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=None, help="evaluation protocol")
    args = parser.parse_args()
    cfg = config_from_args(args, {"baseline.features": args.features, "data.protocol": args.protocol})
    name = baseline_run_name(cfg)
    setup_logging(cfg.log_level, output_paths(cfg, name)["log"])

    result = run_baseline(cfg)
    paths = output_paths(cfg, name)
    print(f"\nBaseline {name}")
    if result["n_splits"] > 1:
        print(f"  accuracy  {100 * result['accuracy_mean']:.2f}% +/- {100 * result['accuracy_std']:.2f} "
              f"(SD over {result['n_splits']} folds)")
    else:
        print(f"  accuracy  {100 * result['accuracy_mean']:.2f}% (+/- {100 * result['accuracy_se']:.2f} SE, "
              f"{result['per_split'][0]['n_test']} test images; chance = 10%)")
    print(f"  macro-F1  {result['macro_f1_mean']:.3f}")
    print(f"  best C    {', '.join(f'{m['best_C']:g}' for m in result['per_split'])}")
    print(f"  runtime   {format_seconds(result['runtime_s'])} (peak RAM {result['peak_ram_main_mb']} MB)")
    print(f"  saved     {paths['metrics']}\n            {paths['cm_png']}\n            {paths['predictions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
