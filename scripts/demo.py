"""Step 7: live classroom demo. Classify STL-10 test images, or your own pictures, with a saved model.

Nothing is trained here. The model (visual vocabulary + SVM) is loaded from
results/models/, where scripts/train.py and scripts/run_experiments.py saved it.
Every test image shown comes from the test set, which was never used to build
the vocabulary or to train the SVM. Your own pictures go through exactly the
same steps, after being cut to their centre square and shrunk to 96 x 96 px,
the size of the STL-10 images the model learned from.

Which model: the newest trained improved model (configs/improved_v2.yaml: soft
votes, max pooling, mirror images and class probabilities, on top of
configs/improved.yaml's denser multi-scale SIFT, 2x2 spatial pyramid and colour),
otherwise the brief's main model (plain BoVW, unlabelled vocabulary, k = 2000).
--main, --vocab-source, --k, --protocol, --config or --model pick another one.

Examples:
    python scripts/demo.py                          # window: 8 random test images
    python scripts/demo.py --main                   # the brief's main model, even if the improved one exists
    python scripts/demo.py --n 5 --seed 7           # 5 images; the same seed always draws the same images
    python scripts/demo.py --vocab-source labeled   # the model with the labelled vocabulary instead
    python scripts/demo.py --indices 4 130 7999     # chosen test images (0-based test-set indices)
    python scripts/demo.py --explain 6203           # "why this class?" and "how it works" for one test image
    python scripts/demo.py --images cat_1.jpg pics  # your own pictures: image files, or folders of them
    python scripts/demo.py --no-window              # save PNGs to results/demo/ instead of opening a window

In the window: click an image to see why the model chose its class (W) and how
it works step by step (H), press N (or the button) for new random images, U (or
the other button) to choose your own pictures, and Q to close a window. A picture
whose file name contains its class (cat_1.jpg, my dog.png) is marked correct or
wrong, like a test image.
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
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.widgets import Button

from stl10_bovw import data as D
from stl10_bovw.config import DEFAULT_CONFIG_PATH, PROTOCOLS, VOCAB_SOURCES, Config, load_config
from stl10_bovw.demo import (DEMO_FIGSIZE, IMAGE_TYPES, MAX_IMAGES, UNKNOWN, ImageFileError, LiveResult,
                             TrainedModel, UserImage, class_from_filename, classify_images, display_name,
                             draw_demo_grid, draw_under_the_hood, draw_why, load_trained_model, load_user_image,
                             percent, rank_of, top_classes, wrap_description)
from stl10_bovw.pipeline import output_paths, run_name
from stl10_bovw.plotting import INK_2
from stl10_bovw.utils import load_json

# The extension models (see README), newest first: the demo uses the first one that is trained.
IMPROVED_CONFIG_PATHS = [DEFAULT_CONFIG_PATH.parent / "improved_v2.yaml", DEFAULT_CONFIG_PATH.parent / "improved.yaml"]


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
    """One set of classified images: test images (random or chosen), or your own pictures."""

    images: np.ndarray  # (n, 96, 96, 3): exactly what the model saw
    true: np.ndarray  # true class of every image; UNKNOWN for a picture whose file name names no class
    result: LiveResult
    indices: np.ndarray | None = None  # test-set numbers; None for your own pictures
    seed: int | None = None  # the seed of a random draw; None for chosen test images and your own pictures
    pictures: list[UserImage] | None = None  # your own pictures; None for test images

    def caption(self, i: int) -> str:
        """Short name on a card: '#130' for a test image, the file name for a picture."""
        if self.pictures is None:
            return f"#{int(self.indices[i])}"
        return display_name(self.pictures[i].path, i + 1)

    def what(self, i: int) -> str:
        """Name in titles: 'test image #130', or "your picture 'cat_1'"."""
        if self.pictures is None:
            return f"test image #{int(self.indices[i])}"
        return f"your picture '{self.caption(i)}'"

    def title(self) -> str:
        n = len(self.images)
        s = "" if n == 1 else "s"
        if self.pictures is not None:
            return f"Your own pictures: {n} image{s} from this computer, classified live"
        kind = "random" if self.seed is not None else "chosen"
        return f"Live demo: {n} {kind} test image{s} the model has never seen"


@dataclass
class Demo:
    model: TrainedModel
    test_images: D.STL10Images
    test_labels: np.ndarray
    saved: SavedRun
    out_dir: Path | None  # where PNGs are saved; None = do not save
    train_images: D.STL10Images | None = None  # for the "why" view's training patches (None: not shown)

    def random_indices(self, n: int, seed: int) -> np.ndarray:
        return np.random.default_rng(seed).choice(len(self.test_labels), size=n, replace=False)

    def run(self, indices, seed: int | None = None) -> Round:
        """Classify test images live and print a table of the results."""
        indices = np.asarray(indices, dtype=np.int64)
        images = self.test_images.get(indices)
        rnd = Round(images, self.test_labels[indices], classify_images(self.model, images), indices=indices,
                    seed=seed)
        print_round(self, rnd)
        return rnd

    def run_pictures(self, paths: list[Path]) -> tuple[Round | None, list[str]]:
        """Classify your own pictures exactly like test images. Also returns why any file was skipped."""
        pictures, skipped = [], []
        for path in paths:
            try:
                pictures.append(load_user_image(path, self.model.params.image_size))
            except ImageFileError as exc:
                skipped.append(str(exc))
        for reason in skipped:
            print(f"\nSkipped {reason}")
        if not pictures:
            return None, skipped
        images = np.stack([p.image for p in pictures])
        true = np.array([class_from_filename(p.path, self.model.class_names) for p in pictures], dtype=np.int64)
        # The same call as for test images: dense SIFT -> nearest visual words -> histogram -> SVM.
        rnd = Round(images, true, classify_images(self.model, images), pictures=pictures)
        print_round(self, rnd)
        return rnd, skipped

    def subtitle(self) -> str:
        parts = [self.model.describe(), self.model.svm_label]
        s = self.saved
        if s.accuracy is not None:
            parts += [f"trained on {s.n_train:,} labelled images",
                      f"{100 * s.accuracy:.2f}% correct on all {s.n_test:,} test images"]
        if self.model.upgrades():  # an improved model's longer description gets a line (or two) of its own
            return wrap_description(parts[0], 105) + "\n" + "  ·  ".join(parts[1:])
        return "  ·  ".join(parts)


def fresh_seed() -> int:
    """A new seed for every random draw. It is printed, so any draw can be repeated with --seed."""
    return secrets.randbelow(1_000_000)


def read_saved_run(model: TrainedModel) -> SavedRun:
    """Test metrics and predictions saved with the model, in the results folder it was saved to."""
    results = model.path.parent.parent  # <results>/models/<run>.joblib -> <results>
    paths = {"metrics": results / "metrics" / f"{model.name}.json",
             "predictions": results / "predictions" / f"{model.name}.csv"}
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


def open_train_images(cfg: Config) -> D.STL10Images | None:
    """The training images, if present: the "why" view shows training patches that look like a visual word."""
    raw = D.raw_dir_for(cfg.data_dir)
    return D.STL10Images(raw, "train") if (raw / "train_X.bin").exists() else None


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


def picture_paths(items: list[str]) -> list[Path]:
    """The files named on the command line; a folder stands for the pictures in it, sorted by name."""
    paths: list[Path] = []
    for item in items:
        path = Path(item)
        if path.is_dir():  # iPhone (HEIC) and AVIF photos too, so that the loader says why they cannot be used
            paths += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES + (".heic", ".heif", ".avif"))
        else:
            paths.append(path)  # a missing or unreadable file is reported when it is loaded
    return paths


def at_most(paths: list[Path], limit: int = MAX_IMAGES) -> list[Path]:
    if len(paths) > limit:
        print(f"\n{len(paths)} pictures; the window has room for {limit}, so only the first {limit} are used.")
    return paths[:limit]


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
    if m.upgrades():
        print(f"       an improved model (configs/{m.experiment}.yaml); for the brief's main model add --main")
    if m.has_probabilities:
        print(f"       class probabilities: softmax of the SVM scores at temperature {m.temperature:.3g}, fitted on "
              "the training images' cross-validation scores")


def score_digits(scores: np.ndarray) -> int:
    """Decimals that show about 3 significant digits: the folds models have scores near 0.01."""
    largest = float(np.abs(scores).max())
    return 2 if largest == 0 else max(2, 2 - math.floor(math.log10(largest)))


def top3_text(names: list[str], result: LiveResult, row: int, digits: int) -> str:
    """'cat 87%, dog 9%, deer 2%' (probabilities), or 'cat +0.41, dog +0.28, bird +0.12' (SVM scores)."""
    if result.probabilities is not None:
        return ", ".join(f"{names[c]} {percent(p)}" for c, p in top_classes(result, row))
    return ", ".join(f"{names[c]} {v:+.{digits}f}" for c, v in top_classes(result, row))


def top3_heading(result: LiveResult) -> str:
    return "top 3 classes (probability)" if result.probabilities is not None else "top 3 classes by SVM score"


def print_round(demo: Demo, rnd: Round) -> None:
    if rnd.pictures is not None:
        print_pictures(demo, rnd)
        return
    names = demo.model.class_names
    n = len(rnd.indices)
    digits = score_digits(rnd.result.scores)
    if rnd.seed is not None:
        print(f"\n{n} random test images (seed {rnd.seed}; the same images again: --seed {rnd.seed})")
    else:
        print(f"\n{n} chosen test image{'s' if n != 1 else ''}")
    print(f"  {'test #':>6}  {'true':<9} {'predicted':<9}  {'result':<29}  {top3_heading(rnd.result)}")
    for i, index in enumerate(rnd.indices):
        true, pred = int(rnd.true[i]), int(rnd.result.predicted[i])
        scores = rnd.result.scores[i]
        verdict = "correct" if true == pred else f"WRONG: true class ranked {ordinal(rank_of(scores, true))}"
        print(f"  {int(index):>6}  {names[true]:<9} {names[pred]:<9}  {verdict:<29}  "
              f"{top3_text(names, rnd.result, i, digits)}")
    line = f"  Correct here: {int(np.sum(rnd.result.predicted == rnd.true))} of {n}."
    saved = [(int(i), int(p)) for i, p in zip(rnd.indices, rnd.result.predicted) if int(i) in demo.saved.predictions]
    if saved:
        differ = [i for i, p in saved if demo.saved.predictions[i] != p]
        line += f" Same prediction as the saved evaluation for {len(saved) - len(differ)} of {len(saved)} images."
        if differ:
            line += (f"\n  WARNING: different from the saved evaluation for test images {differ}. "
                     "Was the model retrained after its predictions were saved?")
    print(line)


def print_pictures(demo: Demo, rnd: Round) -> None:
    """The table for your own pictures. The numbers match the 'image 1', 'image 2' names in the figures."""
    names = demo.model.class_names
    n, size = len(rnd.images), demo.model.params.image_size
    digits = score_digits(rnd.result.scores)
    print(f"\n{n} of your own picture{'s' if n != 1 else ''}, each cut to its centre square and shrunk to "
          f"{size} x {size} px like an STL-10 image")
    print(f"  {'#':>2}  {'file':<26} {'size':>11}  {'true':<9} {'predicted':<9}  {'result':<29}  "
          f"{top3_heading(rnd.result)}")
    for i, picture in enumerate(rnd.pictures):
        true, pred = int(rnd.true[i]), int(rnd.result.predicted[i])
        scores = rnd.result.scores[i]
        if true == UNKNOWN:
            true_name, verdict = "?", "no class in the file name"
        else:
            true_name = names[true]
            verdict = "correct" if true == pred else f"WRONG: true class ranked {ordinal(rank_of(scores, true))}"
        name = picture.path.name if len(picture.path.name) <= 26 else picture.path.name[:23] + "..."
        width, height = picture.original_size
        print(f"  {i + 1:>2}  {name:<26} {f'{width} x {height}':>11}  {true_name:<9} {names[pred]:<9}  "
              f"{verdict:<29}  {top3_text(names, rnd.result, i, digits)}")
    known = rnd.true != UNKNOWN
    if known.any():
        print(f"  Correct here: {int(np.sum(rnd.result.predicted[known] == rnd.true[known]))} of {int(known.sum())} "
              "(the pictures named after their class).")
    if not known.all():
        print("  To check a prediction, put the class in the file name, for example cat_1.jpg or my dog.png.")


# --------------------------------------------------------------------------- #
# Figures: saved as PNG, or shown in a window
# --------------------------------------------------------------------------- #
def save_png(fig: Figure, demo: Demo, name: str) -> Path:
    demo.out_dir.mkdir(parents=True, exist_ok=True)
    path = demo.out_dir / f"{name}.png"
    fig.savefig(path, dpi=150)
    print(f"  saved {path}")
    return path


def draw_round(fig: Figure, demo: Demo, rnd: Round, leave_room_for_controls: bool = False) -> list[Axes]:
    captions = [rnd.caption(i) for i in range(len(rnd.images))]
    return draw_demo_grid(fig, demo.model, rnd.images, rnd.true, rnd.result, title=rnd.title(),
                          subtitle=demo.subtitle(), captions=captions, captions_below=rnd.pictures is not None,
                          leave_room_for_controls=leave_room_for_controls)


def save_round_png(demo: Demo, rnd: Round) -> Path:
    """A clean copy without the buttons, drawn off-screen at slide size."""
    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_round(fig, demo, rnd)
    if rnd.pictures is not None:
        tag = "your_pictures"
    elif rnd.seed is not None:
        tag = f"seed{rnd.seed}"
    else:
        tag = "test" + "-".join(str(int(i)) for i in rnd.indices)
    return save_png(fig, demo, f"demo_{demo.model.name}_{tag}")


VIEWS = {"why": "Why this class?", "how": "How it works"}  # the two views of one image, keys W and H


def picture_note(demo: Demo, rnd: Round, i: int) -> str:
    if rnd.pictures is None:
        return ""
    width, height = rnd.pictures[i].original_size
    size = demo.model.params.image_size
    return f"your {width} × {height} px picture, cut to its centre square and shrunk to {size} × {size}"


def draw_explanation(fig: Figure, demo: Demo, rnd: Round, i: int, view: str = "how") -> None:
    """One image in detail: why the model chose its class ("why"), or how it works step by step ("how")."""
    true = int(rnd.true[i])
    true_label = None if true == UNKNOWN else true
    if view == "why":
        draw_why(fig, demo.model, rnd.images[i], rnd.result, i, what=rnd.what(i), true_label=true_label,
                 note=picture_note(demo, rnd, i), train_images=demo.train_images)
    else:
        draw_under_the_hood(fig, demo.model, rnd.images[i], rnd.result, i, what=rnd.what(i), true_label=true_label,
                            note=picture_note(demo, rnd, i))


def explanation_tag(rnd: Round, i: int) -> str:
    return f"test{int(rnd.indices[i])}" if rnd.pictures is None else f"picture-{rnd.pictures[i].path.stem}"


def save_explanation_png(demo: Demo, rnd: Round, i: int) -> list[Path]:
    """Both views of image i: 'why_...' (linear models only) and 'under_the_hood_...'."""
    saved = []
    views = ("why", "how") if demo.model.explainable else ("how",)
    for view in views:
        fig = Figure(figsize=DEMO_FIGSIZE)
        draw_explanation(fig, demo, rnd, i, view)
        prefix = "why" if view == "why" else "under_the_hood"
        saved.append(save_png(fig, demo, f"{prefix}_{demo.model.name}_{explanation_tag(rnd, i)}"))
    return saved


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


class ExplanationWindow:
    """One image in detail. It opens on "Why this class?" (linear models); the button, W and H switch
    between that view and "How it works"."""

    def __init__(self, demo: Demo, rnd: Round, i: int):
        self.demo, self.rnd, self.i = demo, rnd, i
        self.view = "why" if demo.model.explainable else "how"
        self.fig = plt.figure(figsize=DEMO_FIGSIZE)
        prepare_window(self.fig, f"{rnd.what(i)[0].upper()}{rnd.what(i)[1:]}: why this class, how it works")
        self.button: Button | None = None
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.redraw()
        self.fig.show()

    def redraw(self) -> None:
        if self.button is not None:
            self.button.disconnect_events()  # the old button disappears with fig.clear()
        self.fig.clear()
        draw_explanation(self.fig, self.demo, self.rnd, self.i, self.view)
        self.button = None
        if self.demo.model.explainable:
            other = "how" if self.view == "why" else "why"
            ax = self.fig.add_axes((0.80, 0.94, 0.17, 0.045))
            self.button = Button(ax, f"{VIEWS[other]}  ({other[0].upper()})", color="#f3f3f3", hovercolor="#e7e7e7")
            self.button.label.set_fontsize(10.5)
            self.button.on_clicked(lambda _event: self.show_view(other))
        self.fig.canvas.draw_idle()

    def show_view(self, view: str) -> None:
        if view != self.view and (view == "how" or self.demo.model.explainable):
            self.view = view
            self.redraw()

    def on_key(self, event) -> None:
        if event.key in ("w", "W"):
            self.show_view("why")
        elif event.key in ("h", "H"):
            self.show_view("how")


def open_explanation_window(demo: Demo, rnd: Round, i: int) -> ExplanationWindow:
    window = ExplanationWindow(demo, rnd, i)
    if demo.out_dir is not None:
        save_explanation_png(demo, rnd, i)
    return window


def choose_pictures(fig: Figure, folder: Path | None) -> list[Path]:
    """The system's 'open file' dialog, from Tk (which also draws the window). Several files can be chosen."""
    from tkinter import filedialog  # only the window needs Tk

    names = filedialog.askopenfilenames(
        parent=getattr(fig.canvas.manager, "window", None), title=f"Choose up to {MAX_IMAGES} pictures to classify",
        initialdir=str(folder) if folder else None,
        filetypes=[("Pictures", " ".join(f"*{t}" for t in IMAGE_TYPES)), ("All files", "*.*")])
    return [Path(name) for name in names]  # nothing when the dialog was cancelled


def show_warning(fig: Figure, title: str, text: str) -> None:
    """A message box over the demo window: the console may be hidden behind it during a presentation."""
    from tkinter import messagebox

    messagebox.showwarning(title, text, parent=getattr(fig.canvas.manager, "window", None))


class DemoWindow:
    """The live window. N or a button draws new random images, U or the other button opens your own
    pictures, and clicking an image explains it."""

    def __init__(self, demo: Demo, n: int):
        self.demo, self.n = demo, n
        self.fig = plt.figure(figsize=DEMO_FIGSIZE)
        prepare_window(self.fig, "CV-087 live demo")
        self.rnd: Round | None = None
        self.image_axes: list = []
        self.buttons: list[Button] = []  # [open your pictures, new random images]
        self.explanations: list[ExplanationWindow] = []  # open detail windows (kept so their buttons keep working)
        self.picture_folder: Path | None = None  # the file dialog opens where the last pictures came from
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
        for button in self.buttons:
            button.disconnect_events()  # the old buttons disappear with fig.clear()
        self.fig.clear()
        self.image_axes = draw_round(self.fig, self.demo, self.rnd, leave_room_for_controls=True)
        self.fig.text(0.03, 0.045, "Click an image: why this class, and how it works.    N: new random images.    "
                      "U: your own pictures.    Q: close.", fontsize=10.5, color=INK_2, va="center")
        self.buttons = [self._button((0.61, 0.02, 0.17, 0.05), "Open your pictures…", self.open_pictures),
                        self._button((0.80, 0.02, 0.17, 0.05), "New random images", self.new_round)]
        self.fig.canvas.draw_idle()

    def _button(self, rect: tuple[float, float, float, float], label: str, action) -> Button:
        button = Button(self.fig.add_axes(rect), label, color="#f3f3f3", hovercolor="#e7e7e7")
        button.label.set_fontsize(11)
        button.on_clicked(lambda _event: action())
        return button

    def new_round(self) -> None:
        seed = fresh_seed()
        self.show(self.demo.run(self.demo.random_indices(self.n, seed), seed))

    def open_pictures(self) -> None:
        """Choose pictures on this computer and classify them like test images."""
        paths = choose_pictures(self.fig, self.picture_folder)
        if not paths:
            return  # cancelled: keep what the window shows
        self.picture_folder = paths[0].parent
        rnd, skipped = self.demo.run_pictures(at_most(paths))
        if skipped:
            show_warning(self.fig, "Some pictures could not be used", "\n\n".join(skipped))
        if rnd is not None:
            self.show(rnd)

    def on_key(self, event) -> None:
        if event.key in ("n", "N"):
            self.new_round()
        elif event.key in ("u", "U"):  # not O: matplotlib already uses O for its zoom tool
            self.open_pictures()

    def on_click(self, event) -> None:
        if event.button != 1 or self.rnd is None or event.inaxes not in self.image_axes:
            return
        self.explanations.append(open_explanation_window(self.demo, self.rnd, self.image_axes.index(event.inaxes)))


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                   help="config that says where the data and results are (default: configs/default.yaml)")
    p.add_argument("--data-dir", default=None, help="dataset folder; overrides $STL10_DATA_DIR and the config")
    p.add_argument("--main", action="store_true",
                   help="use the brief's main model (plain BoVW), even if the improved model is trained")
    p.add_argument("--vocab-source", choices=VOCAB_SOURCES, default=None,
                   help="main-method model: vocabulary built from unlabelled (default) or labelled images")
    p.add_argument("--k", type=int, default=None, help="main-method model: vocabulary size (default: 2000)")
    p.add_argument("--protocol", choices=PROTOCOLS, default=None,
                   help="full (default: SVM trained on all 5,000 images) or folds (official 1,000-image folds)")
    p.add_argument("--split", default=None, help="folds models only: which fold, e.g. fold3 (default: the first)")
    p.add_argument("--model", type=Path, default=None,
                   help="a saved model file (.joblib); replaces --main, --vocab-source, --k and --protocol")
    p.add_argument("--n", type=int, default=8, help=f"number of random test images, 1-{MAX_IMAGES} (default: 8)")
    p.add_argument("--seed", type=int, default=None, help="seed of the random draw (default: a new one, printed)")
    p.add_argument("--indices", type=int, nargs="+", default=None, metavar="I",
                   help="classify these test images instead of random ones (0-based test-set indices)")
    p.add_argument("--explain", type=int, default=None, metavar="I",
                   help="only show the 'under the hood' view of test image I")
    p.add_argument("--images", nargs="+", default=None, metavar="FILE",
                   help=f"classify your own pictures instead: image files, or folders of them (at most {MAX_IMAGES})")
    p.add_argument("--no-window", action="store_true", help="save PNGs instead of opening a window")
    p.add_argument("--save", action="store_true", help="also save a PNG of everything the window shows")
    p.add_argument("--out-dir", type=Path, default=None, help="folder for the PNGs (default: results/demo)")
    args = p.parse_args(argv)
    if not 1 <= args.n <= MAX_IMAGES:
        p.error(f"--n must be between 1 and {MAX_IMAGES}")
    if args.indices and len(args.indices) > MAX_IMAGES:
        p.error(f"give at most {MAX_IMAGES} --indices")
    if args.model and (args.main or args.vocab_source or args.k is not None or args.protocol):
        p.error("--model cannot be combined with --main, --vocab-source, --k or --protocol")
    if args.images and (args.indices or args.explain is not None):
        p.error("--images cannot be combined with --indices or --explain")
    return args


def improved_model_path(data_dir: str | None = None) -> Path | None:
    """The newest trained improved model (configs/improved_v2.yaml's, else configs/improved.yaml's).

    If neither is trained: where the newest would be saved (None if there is no such config).
    """
    paths = []
    for config in IMPROVED_CONFIG_PATHS:
        if config.exists():
            cfg = load_config(config, [("paths.data_dir", data_dir)] if data_dir else None)
            paths.append(output_paths(cfg, run_name(cfg))["model"])
    return next((path for path in paths if path.exists()), paths[0] if paths else None)


def choose_model_path(args: argparse.Namespace, cfg: Config) -> Path:
    """--model; else the improved model once it is trained, unless another model was asked for.

    --main, --vocab-source, --k, --protocol and a --config of its own all ask for the model that config
    describes (``--config configs/improved.yaml`` is therefore the improved model too).
    """
    if args.model:
        return args.model
    configured = output_paths(cfg, run_name(cfg))["model"]
    asked = (args.main or args.vocab_source or args.k is not None or args.protocol
             or Path(args.config).resolve() != DEFAULT_CONFIG_PATH.resolve())
    if asked:
        return configured
    improved = improved_model_path(args.data_dir)
    return improved if improved is not None and improved.exists() else configured


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # a file name the console cannot show prints as '?', not a crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    overrides = [("vocabulary.source", args.vocab_source or "unlabeled"),
                 ("vocabulary.k", 2000 if args.k is None else args.k), ("data.protocol", args.protocol or "full")]
    if args.data_dir:
        overrides.append(("paths.data_dir", args.data_dir))
    cfg = load_config(args.config, overrides)

    model_path = choose_model_path(args, cfg)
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
    paths = picture_paths(args.images) if args.images else []
    if args.images and not paths:
        print(f"No pictures ({', '.join(IMAGE_TYPES)}) in {', '.join(args.images)}.", file=sys.stderr)
        return 1

    window = not args.no_window
    if window:
        try:
            plt.switch_backend("TkAgg")
        except Exception as exc:  # for example a Python installed without Tcl/Tk
            print(f"Cannot open a window ({exc}); saving PNGs instead.")
            window = False
    out_dir = (args.out_dir or cfg.results_dir / "demo") if (args.save or not window) else None
    demo = Demo(model, test_images, test_labels, read_saved_run(model), out_dir, open_train_images(cfg))
    print_header(demo)

    if args.explain is not None:
        rnd = demo.run([args.explain])
        if window:
            explanation = open_explanation_window(demo, rnd, 0)  # noqa: F841 - kept alive while the window is open
            plt.show()
        else:
            save_explanation_png(demo, rnd, 0)
        return 0

    if args.images:
        rnd, _ = demo.run_pictures(at_most(paths))
        if rnd is None:
            print("None of the pictures could be read.", file=sys.stderr)
            return 1
    elif args.indices:
        rnd = demo.run(args.indices)
    else:
        seed = args.seed if args.seed is not None else fresh_seed()
        rnd = demo.run(demo.random_indices(args.n, seed), seed)
    if window:
        DemoWindow(demo, n=args.n).show(rnd)
        plt.show()
    else:
        save_round_png(demo, rnd)
        if rnd.pictures is not None:  # no window to click in, so save every picture's detail views too
            for i in range(len(rnd.images)):
                save_explanation_png(demo, rnd, i)
    return 0


if __name__ == "__main__":
    sys.exit(main())
