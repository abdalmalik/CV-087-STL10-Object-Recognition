"""Step 7: live classroom demo. Classify random STL-10 test images with a saved model.

Nothing is trained here. The model (visual vocabulary + SVM) is loaded from
results/models/, where scripts/train.py and scripts/run_experiments.py saved it.
Every image shown comes from the test set, which was never used to build the
vocabulary or to train the SVM.

Examples:
    python scripts/demo.py                          # window: 8 random test images (unlabelled vocabulary, k = 2000)
    python scripts/demo.py --n 5 --seed 7           # 5 images; the same seed always draws the same images
    python scripts/demo.py --vocab-source labeled   # the model with the labelled vocabulary instead
    python scripts/demo.py --indices 4 130 7999     # chosen test images (0-based test-set indices)
    python scripts/demo.py --explain 130            # "under the hood" view of one test image
    python scripts/demo.py --no-window              # save PNGs to results/demo/ instead of opening a window

In the window: click an image to see how the model sees it, press N (or the
button) for new random images, press Q to close a window.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

try:  # use the source tree if the package was not installed with `pip install -e .`
    import stl10_bovw  # noqa: F401
except ImportError:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import math
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.widgets import Button

from stl10_bovw import data as D
from stl10_bovw.config import DEFAULT_CONFIG_PATH, PROTOCOLS, VOCAB_SOURCES, Config, load_config
from stl10_bovw.demo import (DEMO_FIGSIZE, MAX_IMAGES, LiveResult, TrainedModel, classify_images, draw_demo_grid,
                             draw_under_the_hood, load_trained_model, rank_of)
from stl10_bovw.pipeline import output_paths, run_name
from stl10_bovw.plotting import INK_2
from stl10_bovw.utils import load_json


# --------------------------------------------------------------------------- #
# What the demo works with
# --------------------------------------------------------------------------- #
@dataclass
class SavedRun:
    """What the saved evaluation recorded for this model: header text and the consistency check."""

    accuracy: float | None = None
    n_train: int | None = None
    n_test: int | None = None
    predictions: dict[int, int] = field(default_factory=dict)  # test index -> class predicted back then


@dataclass
class Round:
    """One set of classified test images."""

    indices: np.ndarray
    images: np.ndarray
    true: np.ndarray
    result: LiveResult
    seed: int | None  # None when the images were chosen with --indices or --explain


@dataclass
class Demo:
    model: TrainedModel
    test_images: D.STL10Images
    test_labels: np.ndarray
    saved: SavedRun
    out_dir: Path | None  # where PNGs are saved; None = do not save

    def random_indices(self, n: int, seed: int) -> np.ndarray:
        return np.random.default_rng(seed).choice(len(self.test_labels), size=n, replace=False)

    def run(self, indices, seed: int | None = None) -> Round:
        """Classify test images live and print a table of the results."""
        indices = np.asarray(indices, dtype=np.int64)
        images = self.test_images.get(indices)
        rnd = Round(indices, images, self.test_labels[indices], classify_images(self.model, images), seed)
        print_round(self, rnd)
        return rnd

    def subtitle(self) -> str:
        parts = [self.model.describe(), self.model.svm_label]
        s = self.saved
        if s.accuracy is not None:
            parts += [f"trained on {s.n_train:,} labelled images",
                      f"{100 * s.accuracy:.2f}% correct on all {s.n_test:,} test images"]
        return "  ·  ".join(parts)


def fresh_seed() -> int:
    """A new seed for every random draw. It is printed, so any draw can be repeated with --seed."""
    return secrets.randbelow(1_000_000)


def read_saved_run(cfg: Config, model: TrainedModel) -> SavedRun:
    paths = output_paths(cfg, model.name)
    run = SavedRun()
    if paths["metrics"].exists():
        for m in load_json(paths["metrics"]).get("per_split", []):
            if m.get("split") == model.split:
                run.accuracy, run.n_train, run.n_test = m["accuracy"], m["n_train"], m["n_test"]
    if paths["predictions"].exists():
        df = pd.read_csv(paths["predictions"])
        column = f"pred_{model.split}"
        if column in df.columns:
            run.predictions = dict(zip(df["test_index"].astype(int), df[column].astype(int)))
    return run


def open_test_set(cfg: Config) -> tuple[D.STL10Images, np.ndarray]:
    """Only the test files are needed, so a demo laptop does not need the 2.8 GB unlabelled file."""
    raw = D.raw_dir_for(cfg.data_dir)
    missing = [name for name in ("test_X.bin", "test_y.bin") if not (raw / name).exists()]
    if missing:
        raise D.DatasetError(f"The demo needs the STL-10 test set ({', '.join(missing)} not found in '{raw}').\n"
                             "Point STL10_DATA_DIR (or --data-dir) to the folder that contains raw\\stl10_binary.")
    return D.STL10Images(raw, "test"), D.load_labels(raw, "test")


def missing_model_message(path: Path, cfg: Config) -> str:
    v, protocol = cfg.vocabulary, cfg.data.protocol
    full = protocol == "full"
    lines = [f"No saved model at {path}.",
             "Train it first" + (" (k = 2000 takes about 3 minutes, smaller vocabularies less):" if full else ":"),
             f"    python scripts/train.py --vocab-source {v.source} --k {v.k}" + ("" if full else " --protocol folds")]
    found = sorted(p.name for p in path.parent.glob(f"*_{protocol}_*.joblib") if "_baseline_" not in p.name)
    if found:
        lines.append("Or use a saved model (pick it with --vocab-source / --k / --protocol, or --model PATH):")
        lines += [f"    {name}" for name in found]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Console output
# --------------------------------------------------------------------------- #
def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def print_header(demo: Demo) -> None:
    m, s = demo.model, demo.saved
    print(f"\nModel: {m.name}  ({m.describe()}, {m.svm_label}, split '{m.split}')")
    if s.accuracy is not None:
        print(f"       trained on {s.n_train:,} labelled images; saved evaluation: {100 * s.accuracy:.2f}% "
              f"correct on all {s.n_test:,} test images")
    else:
        print("       (no saved metrics for this model in the results folder)")


def score_digits(scores: np.ndarray) -> int:
    """Decimals that show about 3 significant digits: the folds models have scores near 0.01."""
    largest = float(np.abs(scores).max())
    return 2 if largest == 0 else max(2, 2 - math.floor(math.log10(largest)))


def print_round(demo: Demo, rnd: Round) -> None:
    names = demo.model.class_names
    n = len(rnd.indices)
    digits = score_digits(rnd.result.scores)
    if rnd.seed is not None:
        print(f"\n{n} random test images (seed {rnd.seed}; the same images again: --seed {rnd.seed})")
    else:
        print(f"\n{n} chosen test image{'s' if n != 1 else ''}")
    print(f"  {'test #':>6}  {'true':<9} {'predicted':<9}  {'result':<29}  top 3 classes by SVM score")
    for i, index in enumerate(rnd.indices):
        true, pred = int(rnd.true[i]), int(rnd.result.predicted[i])
        scores = rnd.result.scores[i]
        top3 = ", ".join(f"{names[c]} {scores[c]:+.{digits}f}" for c in np.argsort(-scores)[:3])
        verdict = "correct" if true == pred else f"WRONG: true class ranked {ordinal(rank_of(scores, true))}"
        print(f"  {int(index):>6}  {names[true]:<9} {names[pred]:<9}  {verdict:<29}  {top3}")
    line = f"  Correct here: {int(np.sum(rnd.result.predicted == rnd.true))} of {n}."
    saved = [(int(i), int(p)) for i, p in zip(rnd.indices, rnd.result.predicted) if int(i) in demo.saved.predictions]
    if saved:
        differ = [i for i, p in saved if demo.saved.predictions[i] != p]
        line += f" Same prediction as the saved evaluation for {len(saved) - len(differ)} of {len(saved)} images."
        if differ:
            line += (f"\n  WARNING: different from the saved evaluation for test images {differ}. "
                     "Was the model retrained after its predictions were saved?")
    print(line)


# --------------------------------------------------------------------------- #
# Figures: saved as PNG, or shown in a window
# --------------------------------------------------------------------------- #
def save_png(fig: Figure, demo: Demo, name: str) -> Path:
    demo.out_dir.mkdir(parents=True, exist_ok=True)
    path = demo.out_dir / f"{name}.png"
    fig.savefig(path, dpi=150)
    print(f"  saved {path}")
    return path


def save_round_png(demo: Demo, rnd: Round) -> Path:
    """A clean copy without the button, drawn off-screen at slide size."""
    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_demo_grid(fig, demo.model, rnd.images, rnd.indices, rnd.true, rnd.result, subtitle=demo.subtitle())
    tag = f"seed{rnd.seed}" if rnd.seed is not None else "test" + "-".join(str(int(i)) for i in rnd.indices)
    return save_png(fig, demo, f"demo_{demo.model.name}_{tag}")


def draw_explanation(fig: Figure, demo: Demo, rnd: Round, i: int) -> None:
    draw_under_the_hood(fig, demo.model, rnd.images[i], rnd.result, i, index=int(rnd.indices[i]),
                        true_label=int(rnd.true[i]))


def save_explanation_png(demo: Demo, rnd: Round, i: int) -> Path:
    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_explanation(fig, demo, rnd, i)
    return save_png(fig, demo, f"under_the_hood_{demo.model.name}_test{int(rnd.indices[i])}")


def prepare_window(fig: Figure, title: str) -> None:
    """Window title, and maximise the window once Tk has shown it (ignored where that is not supported)."""
    manager = fig.canvas.manager
    if manager is None:
        return
    manager.set_window_title(title)
    window = getattr(manager, "window", None)
    if window is not None and hasattr(window, "after"):
        def maximise() -> None:
            try:
                window.state("zoomed")
            except Exception:  # this window manager cannot maximise: keep the normal size
                pass
        window.after(100, maximise)


def open_explanation_window(demo: Demo, rnd: Round, i: int) -> Figure:
    fig = plt.figure(figsize=DEMO_FIGSIZE)
    prepare_window(fig, f"How the model sees test image #{int(rnd.indices[i])}")
    draw_explanation(fig, demo, rnd, i)
    fig.show()
    if demo.out_dir is not None:
        save_explanation_png(demo, rnd, i)
    return fig


class DemoWindow:
    """The live window. N or the button draws new random images; clicking an image explains it."""

    def __init__(self, demo: Demo, n: int):
        self.demo, self.n = demo, n
        self.fig = plt.figure(figsize=DEMO_FIGSIZE)
        prepare_window(self.fig, "CV-087 live demo")
        self.rnd: Round | None = None
        self.image_axes: list = []
        self.button: Button | None = None
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        # The labels need a fixed gap in points, so the cards are laid out again when the window
        # changes size (for example when it is maximised); the timer waits until resizing stops.
        self._resize_timer = self.fig.canvas.new_timer(interval=250)
        self._resize_timer.single_shot = True
        self._resize_timer.add_callback(self.redraw)
        self.fig.canvas.mpl_connect("resize_event", lambda _event: self._resize_timer.start())

    def show(self, rnd: Round) -> None:
        self.rnd = rnd
        self.redraw()
        if self.demo.out_dir is not None:
            save_round_png(self.demo, rnd)

    def redraw(self) -> None:
        if self.rnd is None:
            return
        if self.button is not None:
            self.button.disconnect_events()  # the old button disappears with fig.clear()
        self.fig.clear()
        r = self.rnd
        self.image_axes = draw_demo_grid(self.fig, self.demo.model, r.images, r.indices, r.true, r.result,
                                         subtitle=self.demo.subtitle(), leave_room_for_controls=True)
        self.fig.text(0.03, 0.045, "Click an image to see how the model sees it.     N: new random images.     "
                      "Q: close the window.", fontsize=10.5, color=INK_2, va="center")
        self.button = Button(self.fig.add_axes((0.80, 0.02, 0.17, 0.05)), "New random images",
                             color="#f3f3f3", hovercolor="#e7e7e7")
        self.button.label.set_fontsize(11)
        self.button.on_clicked(lambda _event: self.new_round())
        self.fig.canvas.draw_idle()

    def new_round(self) -> None:
        seed = fresh_seed()
        self.show(self.demo.run(self.demo.random_indices(self.n, seed), seed))

    def on_key(self, event) -> None:
        if event.key in ("n", "N"):
            self.new_round()

    def on_click(self, event) -> None:
        if event.button != 1 or self.rnd is None or event.inaxes not in self.image_axes:
            return
        open_explanation_window(self.demo, self.rnd, self.image_axes.index(event.inaxes))


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                   help="config that says where the data and results are (default: configs/default.yaml)")
    p.add_argument("--data-dir", default=None, help="dataset folder; overrides $STL10_DATA_DIR and the config")
    p.add_argument("--vocab-source", choices=VOCAB_SOURCES, default="unlabeled",
                   help="which saved model: vocabulary built from unlabelled (default) or labelled images")
    p.add_argument("--k", type=int, default=2000, help="vocabulary size of the saved model (default: 2000)")
    p.add_argument("--protocol", choices=PROTOCOLS, default="full",
                   help="full (default: SVM trained on all 5,000 images) or folds (official 1,000-image folds)")
    p.add_argument("--split", default=None, help="folds models only: which fold, e.g. fold3 (default: the first)")
    p.add_argument("--model", type=Path, default=None,
                   help="a saved model file (.joblib); replaces --vocab-source, --k and --protocol")
    p.add_argument("--n", type=int, default=8, help=f"number of random test images, 1-{MAX_IMAGES} (default: 8)")
    p.add_argument("--seed", type=int, default=None, help="seed of the random draw (default: a new one, printed)")
    p.add_argument("--indices", type=int, nargs="+", default=None, metavar="I",
                   help="classify these test images instead of random ones (0-based test-set indices)")
    p.add_argument("--explain", type=int, default=None, metavar="I",
                   help="only show the 'under the hood' view of test image I")
    p.add_argument("--no-window", action="store_true", help="save PNGs instead of opening a window")
    p.add_argument("--save", action="store_true", help="also save a PNG of everything the window shows")
    p.add_argument("--out-dir", type=Path, default=None, help="folder for the PNGs (default: results/demo)")
    args = p.parse_args(argv)
    if not 1 <= args.n <= MAX_IMAGES:
        p.error(f"--n must be between 1 and {MAX_IMAGES}")
    if args.indices and len(args.indices) > MAX_IMAGES:
        p.error(f"give at most {MAX_IMAGES} --indices")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = [("vocabulary.source", args.vocab_source), ("vocabulary.k", args.k), ("data.protocol", args.protocol)]
    if args.data_dir:
        overrides.append(("paths.data_dir", args.data_dir))
    cfg = load_config(args.config, overrides)

    model_path = args.model or output_paths(cfg, run_name(cfg))["model"]
    if not model_path.exists():
        print(missing_model_message(model_path, cfg), file=sys.stderr)
        return 1
    try:
        model = load_trained_model(model_path, args.split)
        test_images, test_labels = open_test_set(cfg)
    except (ValueError, D.DatasetError) as exc:
        print(exc, file=sys.stderr)
        return 1
    chosen = (args.indices or []) + ([args.explain] if args.explain is not None else [])
    bad = [i for i in chosen if not 0 <= i < len(test_labels)]
    if bad:
        print(f"No test image {bad[0]}: test images are numbered 0 to {len(test_labels) - 1}.", file=sys.stderr)
        return 1

    window = not args.no_window
    if window:
        try:
            plt.switch_backend("TkAgg")
        except Exception as exc:  # for example a Python installed without Tcl/Tk
            print(f"Cannot open a window ({exc}); saving PNGs instead.")
            window = False
    out_dir = (args.out_dir or cfg.results_dir / "demo") if (args.save or not window) else None
    demo = Demo(model, test_images, test_labels, read_saved_run(cfg, model), out_dir)
    print_header(demo)

    if args.explain is not None:
        rnd = demo.run([args.explain])
        if window:
            open_explanation_window(demo, rnd, 0)
            plt.show()
        else:
            save_explanation_png(demo, rnd, 0)
        return 0

    if args.indices:
        rnd = demo.run(args.indices)
    else:
        seed = args.seed if args.seed is not None else fresh_seed()
        rnd = demo.run(demo.random_indices(args.n, seed), seed)
    if window:
        DemoWindow(demo, n=args.n).show(rnd)
        plt.show()
    else:
        save_round_png(demo, rnd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
