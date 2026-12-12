"""Step 4: vocabulary-size sweep x vocabulary source (labelled vs unlabelled).

For every k in the sweep and both sources it runs the full pipeline and writes
    results/tables/vocab_size_results.csv          one row per run
    results/figures/accuracy_vs_k.png              two curves: labelled vs unlabelled
    results/figures/confusion_matrix_<run>.png     per run (+ CSVs in results/tables)
    results/metrics/<run>.json                     all metrics + config + versions
    results/predictions/<run>.csv                  predicted class of every test image

Afterwards, scripts/compare_vocabularies.py tests whether the labelled-vs-unlabelled
difference is significant (McNemar's test on those predictions).

Dense-SIFT features and vocabularies are cached, so an interrupted sweep can be
restarted cheaply; --skip-existing also skips runs that already have results.

Examples:
    python scripts/run_experiments.py                               # k in vocabulary.k_sweep, both sources
    python scripts/run_experiments.py --k-list 100 500 1000            # (alias: --k 100 500 1000)
    python scripts/run_experiments.py --sources unlabeled --protocol folds  # (alias: --vocab-source)
    python scripts/run_experiments.py --config configs/quick.yaml   # tiny version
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
import time

from stl10_bovw.config import KERNELS, PROTOCOLS, VOCAB_SOURCES, add_common_args, config_from_args
from stl10_bovw.pipeline import RESULTS_TABLE, accuracy_plot_path, run_sweep
from stl10_bovw.utils import format_seconds, now_iso, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    # `--k` / `--vocab-source` are aliases so every script shares the same flag names.
    parser.add_argument("--k-list", "--k", dest="k_list", type=int, nargs="+", default=None,
                        help="vocabulary sizes (default: vocabulary.k_sweep)")
    parser.add_argument("--sources", "--vocab-source", dest="sources", choices=VOCAB_SOURCES, nargs="+",
                        default=None, help="vocabulary sources (default: unlabeled labeled)")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=None)
    parser.add_argument("--kernel", choices=KERNELS, default=None)
    parser.add_argument("--skip-existing", action="store_true", help="skip runs whose results already exist")
    args = parser.parse_args()
    cfg = config_from_args(args, {"data.protocol": args.protocol, "classifier.kernel": args.kernel})
    k_values = args.k_list or cfg.vocabulary.k_sweep
    sources = args.sources or ["unlabeled", "labeled"]
    stamp = now_iso().replace(":", "").replace("-", "")[:15]
    setup_logging(cfg.log_level, cfg.results_dir / "logs" / f"sweep_{cfg.experiment_name}_{stamp}.log")
    print(f"Sweep: sources={sources}, k={k_values}, protocol={cfg.data.protocol}, kernel={cfg.classifier.kernel} "
          f"-> {len(sources) * len(k_values)} runs")

    t0 = time.perf_counter()
    df = run_sweep(cfg, sources, k_values, skip_existing=args.skip_existing)
    cols = ["source", "k", "accuracy_mean", "accuracy_std", "accuracy_se", "macro_f1_mean", "best_C",
            "wcss_per_descriptor", "runtime_s"]
    print("\nResults (accuracy as a fraction; std = over folds, se = binomial standard error):")
    print(df[cols].to_string(index=False))
    print(f"\nTotal time {format_seconds(time.perf_counter() - t0)}")
    print(f"Table:  {cfg.results_dir / 'tables' / RESULTS_TABLE}")
    print(f"Figure: {accuracy_plot_path(cfg)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
