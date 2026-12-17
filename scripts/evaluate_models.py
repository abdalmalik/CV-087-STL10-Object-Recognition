"""Compare every trained model on the same 8,000 test images and write an evaluation report.

From the per-image predictions saved by real training runs (nothing is estimated), it
recomputes for each model: accuracy with a 95% confidence interval, precision, recall
and F1 per class and their macro averages, the confusion matrix, top-2/top-3 accuracy
and the calibration of the class probabilities where a model saved them; and McNemar's
test between consecutive models. Each recomputed accuracy is checked against the
accuracy the run recorded.

Models (each one only if it has been trained):
    baseline      raw 32x32 pixels + linear SVM            configs/default.yaml
    main          the brief's BoVW model, k = 2,000         configs/default.yaml
    improved      dense multi-scale SIFT, pyramid, colour   configs/improved.yaml
    improved_v2   + soft votes, max pooling, mirror images  configs/improved_v2.yaml

Examples:
    python scripts/evaluate_models.py                    # results/evaluation/report.html, tables/, figures/
    python scripts/evaluate_models.py --out-dir elsewhere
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
from pathlib import Path

from stl10_bovw.config import PROJECT_ROOT
from stl10_bovw.report import build_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "evaluation",
                   help="where the report, tables and figures go (default: results/evaluation)")
    p.add_argument("--data-dir", default=None, help="dataset folder (only used to locate the configs' results)")
    args = p.parse_args(argv)
    try:
        out = build_report(args.out_dir, args.data_dir)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    comp = out["comparison"]
    print(f"\n{'model':<14} {'train':>6} {'CV acc':>8} {'test acc':>9} {'95% CI':>17} {'macro P':>8} {'macro R':>8} "
          f"{'macro F1':>8}  recorded = recomputed")
    for _, r in comp.iterrows():
        cv = "" if r["cv_accuracy"] is None or r["cv_accuracy"] != r["cv_accuracy"] else f"{100 * r['cv_accuracy']:.2f}%"
        print(f"{r['model']:<14} {int(r['train_images']):>6,} {cv:>8} {100 * r['test_accuracy']:>8.2f}% "
              f"[{100 * r['ci95_low']:5.2f}, {100 * r['ci95_high']:5.2f}]%  {r['macro_precision']:>7.3f} "
              f"{r['macro_recall']:>8.3f} {r['macro_f1']:>8.3f}  {'yes' if r['verified'] else 'NO'}")
    mc = out["mcnemar"]
    if len(mc):
        print("\nMcNemar's test (same test images):")
        for _, r in mc.iterrows():
            print(f"  {r['from']:<13} -> {r['to']:<13} {r['gain_points']:+6.2f} points  "
                  f"(only one right: {int(r['only_from_right']):,} vs {int(r['only_to_right']):,}; p = {r['p_value']:.2g})")
    print(f"\nReport: {out['html']}")
    print(f"Tables and figures: {args.out_dir}")
    return 0 if all(comp["verified"]) else 2


if __name__ == "__main__":
    sys.exit(main())
