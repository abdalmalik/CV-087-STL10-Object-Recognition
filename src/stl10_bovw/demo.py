"""Live classroom demo (Step 7): classify test images with a saved model, no training.

The presentation scenario: train at home, save the model, then in class load it
from disk and classify a few random *test* images live. Test images were never
used to build the vocabulary or to train the SVM, so every prediction is about
an image the model has never seen.

What happens to one image (the "under the hood" figure draws exactly this):

    96 x 96 test image
      -> dense SIFT (L5): 121 patches of 16 x 16 px, each described by 128 numbers
      -> nearest visual word for every patch (L12)
      -> BoVW histogram: how often each of the k words occurs, L1-normalised (L12)
      -> linear SVM (L11): one score per class; the highest score wins

The demo calls the same functions as training and evaluation
(``compute_dense_sift``, ``words_for_descriptors``, ``bovw_vectors``), so a live
prediction equals the saved evaluation's prediction for that image.
``scripts/demo.py`` checks this against ``results/predictions/``.

Your own pictures (``load_user_image``) take the same path. Each one is first
cut to its centre square and shrunk to 96 x 96 px, the size of the STL-10
images the model learned from, and then goes through ``classify_images`` like a
test image.

The improved model (``configs/improved.yaml``) takes the same path with a
denser grid of patches at four sizes, a 2x2 spatial pyramid, and each image's
colour histogram appended to its BoVW vector (``append_color``). Improved model
v2 (``configs/improved_v2.yaml``) also lets every patch vote for its 5 nearest
words (soft votes, max pooling), averages the SVM scores of the image and its
mirror image, and turns the scores into class probabilities.

Three figures: the cards (each image with its top-3 classes), "why this class?"
(``draw_why``: where in the image the evidence lies and which visual words
spoke for the class, exact for a linear SVM, see ``explain.py``) and "how it
works" (``draw_under_the_hood``: the pipeline step by step for one image).

This module only computes and draws. The window, the button and the console
output live in ``scripts/demo.py``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .classifier import decision_scores, predict_from_scores, softmax
from .config import EncodingConfig, config_from_dict
from .encoding import WordVotes, append_color, bovw_vectors, vote_scale, word_votes
from .explain import Evidence, class_evidence, crop_patch, evidence_map, linear_parts
from .features import (DenseSiftParams, compute_dense_sift, grid_positions, make_keypoints, mirror_descriptors,
                       mirror_positions)
from .plotting import AXIS, INK, INK_2, SOURCE_LABELS

DEMO_FIGSIZE = (13.33, 7.5)  # inches: a 16:9 slide
MAX_IMAGES = 10  # the scenario asks for 5 to 10; more cards would leave no room for the labels
STATUS_GOOD = "#0aac23"  # status colours are always paired with a mark and a word, never alone
STATUS_BAD = "#dc3c3d"
TEXT_GOOD = "#006c10"  # a darker green that stays readable as text
WORD_COLORS = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3: distinct for colour-blind viewers too
REST_GRAY = "#a6a6a6"  # all other words, so the highlighted ones stand out
TRACK_GRAY = "#ececec"  # the empty part of a confidence bar
EVIDENCE_CMAP = "RdBu_r"  # evidence maps: red = speaks for the class, blue = against (colour-blind safe pair)
N_WORDS_SHOWN = 5  # "why" view: the visual words that spoke most for the predicted class
N_EXAMPLES_SHOWN = 3  # ... each with this many training patches that look like it
CHECK, CROSS = "✓", "✗"
UNKNOWN = -1  # true class of a picture whose file name names no class (see class_from_filename)
IMAGE_TYPES = (".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif")  # OpenCV reads these


# --------------------------------------------------------------------------- #
# Loading a trained model
# --------------------------------------------------------------------------- #
@dataclass
class TrainedModel:
    """A saved BoVW model: the visual vocabulary plus the SVM trained on its histograms."""

    path: Path
    split: str  # "full", or "fold0".."fold9" for the official folds protocol
    source: str  # where the vocabulary came from: "unlabeled" or "labeled"
    centers: np.ndarray  # (k, 128): one row per visual word (a k-means centre)
    classifier: Any  # fitted sklearn pipeline: StandardScaler + LinearSVC
    params: DenseSiftParams  # the dense-SIFT grid used in training
    encoding: EncodingConfig  # the histogram normalisation used in training
    rootsift: bool
    class_names: list[str]
    kernel: str = "linear"  # SVM kernel used in training
    vocabulary_meta: dict = field(default_factory=dict)  # how the vocabulary was built (k-means WCSS, ...)
    temperature: float | None = None  # softmax temperature: calibrated probabilities (newer models only)
    mirror_test: bool = False  # score = mean of the image's and its mirror image's SVM scores
    atlas: np.ndarray | None = None  # (k, n, 2): training patches closest to each word (explain.build_word_atlas)
    experiment: str = ""  # the config's experiment name: "main", "improved", "improved_v2", ...

    @property
    def k(self) -> int:
        return int(self.centers.shape[0])

    @property
    def has_probabilities(self) -> bool:
        return self.temperature is not None

    @property
    def explainable(self) -> bool:
        """A linear SVM's score splits exactly into the patches' evidence (the "why" view)."""
        return linear_parts(self.classifier) is not None

    @property
    def vote_scale(self) -> float:
        """Distance scale of the soft-assignment weights (see ``encoding.vote_scale``)."""
        return vote_scale(self.vocabulary_meta, self.centers)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def svm_label(self) -> str:
        """'linear SVM', or the kernel of the optional chi-square models."""
        return "linear SVM" if self.kernel == "linear" else f"SVM ({self.kernel} kernel)"

    def upgrades(self) -> list[str]:
        """What this model adds to the plain BoVW of the brief; empty for the main model."""
        plain = DenseSiftParams()
        out = []
        if (self.params.step, tuple(self.params.patch_sizes)) != (plain.step, plain.patch_sizes):
            out.append(f"SIFT every {self.params.step} px at {sizes_text(self.params.patch_sizes)}")
        if self.encoding.assignment == "soft":
            out.append(f"soft votes ({self.encoding.soft_neighbors} nearest words)")
        if self.encoding.pooling == "max":
            out.append("max pooling")
        if self.encoding.pyramid_levels > 1:
            n = 2 ** (self.encoding.pyramid_levels - 1)
            out.append(f"{n}×{n} spatial pyramid")
        if self.encoding.color_bins:
            out.append("colour histogram")
        if self.mirror_test:
            out.append("mirror averaging")
        return out

    def describe(self) -> str:
        """For example 'Unlabelled vocabulary, k = 2,000 words', plus what an improved model adds."""
        text = f"{SOURCE_LABELS.get(self.source, self.source)}, k = {self.k:,} words"
        return " + ".join([text, *self.upgrades()])


def load_trained_model(path: Path, split: str | None = None) -> TrainedModel:
    """Load a model saved by ``pipeline.run_bovw`` (``results/models/<run>.joblib``).

    Folds-protocol files hold one model per fold. ``split`` picks one (default:
    the first). joblib files are pickles, which can run code when loaded, so
    only load model files you made yourself.
    """
    path = Path(path)
    payload = joblib.load(path)
    entries = payload.get("models") or []
    if "feature_params" not in payload or not entries or "vocabulary" not in entries[0]:
        raise ValueError(f"{path.name} is not a BoVW model (the raw-pixel baseline has no visual vocabulary)")
    if split is None:
        entry = entries[0]
    else:
        matches = [m for m in entries if m["split"] == split]
        if not matches:
            raise ValueError(f"{path.name} has no split {split!r}; it has {[m['split'] for m in entries]}")
        entry = matches[0]
    cfg = config_from_dict(payload["config"])
    return TrainedModel(
        path=path,
        split=entry["split"],
        source=entry.get("vocabulary_meta", {}).get("source", cfg.vocabulary.source),
        centers=np.asarray(entry["vocabulary"], dtype=np.float32),
        classifier=entry["classifier"],
        params=payload["feature_params"],
        encoding=cfg.encoding,
        rootsift=cfg.features.rootsift,
        class_names=list(payload["class_names"]),
        kernel=cfg.classifier.kernel,
        vocabulary_meta=dict(entry.get("vocabulary_meta") or {}),
        temperature=entry.get("temperature"),
        mirror_test=cfg.augmentation.mirror_test,
        atlas=entry.get("atlas"),
        experiment=cfg.experiment_name,
    )


# --------------------------------------------------------------------------- #
# Classifying images live
# --------------------------------------------------------------------------- #
@dataclass
class LiveResult:
    """Everything computed for a batch of images (row i belongs to image i)."""

    descriptors: np.ndarray  # (n, patches, 128) dense SIFT: one descriptor per patch (121 for the main model)
    words: np.ndarray  # (n, patches) nearest visual word of every patch
    histograms: np.ndarray  # (n, d) vectors given to the SVM: BoVW (d = k), + pyramid cells and colour if used
    scores: np.ndarray  # (n, n_classes) SVM decision value of every class
    predicted: np.ndarray  # (n,) predicted class = the class with the highest score
    votes: WordVotes | None = None  # every patch's vote(s): its nearest word, or its m nearest (soft)
    votes_mirror: WordVotes | None = None  # the same for the mirror image (models with mirror averaging)
    histograms_mirror: np.ndarray | None = None  # the mirror image's SVM input
    probabilities: np.ndarray | None = None  # (n, n_classes) calibrated class probabilities (newer models)


def classify_images(model: TrainedModel, images: np.ndarray) -> LiveResult:
    """Run the trained pipeline on raw RGB images, shape (n, 96, 96, 3). Nothing is trained."""
    images = np.asarray(images)
    if images.ndim == 3:
        images = images[None]
    size = model.params.image_size
    if images.shape[1:3] != (size, size):
        raise ValueError(f"the model expects {size} x {size} images, got {images.shape[1]} x {images.shape[2]}")
    positions = grid_positions(model.params)
    sift = cv2.SIFT_create(sigma=model.params.sigma)
    keypoints = make_keypoints(positions)
    # Step 1 (L5): the same dense SIFT as in training, computed live from the pixels.
    descriptors = np.stack([compute_dense_sift(img, model.params, sift, keypoints) for img in images])
    # Steps 2-3 (L12): every patch votes for its nearest visual word (or its nearest few, with soft
    # assignment), then the votes are pooled into the normalised word histogram.
    scale = model.vote_scale if model.encoding.assignment == "soft" else 1.0
    votes = word_votes(descriptors, model.centers, model.encoding, model.rootsift, scale)
    histograms = bovw_vectors(votes, model.k, model.encoding, positions=positions, image_size=size)
    histograms = append_color(histograms, images, model.encoding)  # improved models: + colour histogram
    votes_mirror = histograms_mirror = None
    if model.mirror_test:  # the mirror image, from the same descriptors rearranged (no new SIFT)
        votes_mirror = word_votes(mirror_descriptors(descriptors), model.centers, model.encoding, model.rootsift,
                                  scale)
        histograms_mirror = append_color(bovw_vectors(votes_mirror, model.k, model.encoding,
                                                      positions=mirror_positions(positions, size), image_size=size),
                                         images, model.encoding)
    # Step 4 (L11): one-vs-rest SVM, one score per class; the highest wins.
    scores = decision_scores(model.classifier, histograms, histograms_mirror)
    predicted = np.asarray(predict_from_scores(model.classifier, scores), dtype=np.int64)
    probabilities = softmax(scores, model.temperature) if model.has_probabilities else None
    return LiveResult(descriptors, votes.nearest, histograms, scores, predicted, votes, votes_mirror,
                      histograms_mirror, probabilities)


def wrap_description(text: str, width: int) -> str:
    """Break a 'part + part + part' model description into lines of at most ``width`` characters, at the
    ' + ' between parts (a long improved-model description would run off the figure)."""
    lines: list[str] = []
    for part in text.split(" + "):
        if lines and len(lines[-1]) + 3 + len(part) <= width:
            lines[-1] += " + " + part
        else:
            lines.append(part if not lines else "+ " + part)
    return "\n".join(lines)


def signed(x: float) -> str:
    """'+0.42', '-0.18', and '0.00' (not '-0.00') for values that round to zero."""
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}"


def sizes_text(patch_sizes) -> str:
    """'16 × 16 px', or '4 sizes (12-32 px)' for a multi-scale grid."""
    sizes = sorted(int(p) for p in patch_sizes)
    return f"{sizes[0]} × {sizes[0]} px" if len(sizes) == 1 else f"{len(sizes)} sizes ({sizes[0]}–{sizes[-1]} px)"


def word_shares(words: np.ndarray, k: int) -> np.ndarray:
    """Share of an image's patches that fall on each visual word: the histogram the figures draw.

    For the main model this is exactly the SVM's input (L1-normalised counts). An improved model's SVM
    input starts with this same histogram (scaled) and adds the pyramid cells and the colour histogram.
    """
    return np.bincount(words, minlength=k) / max(len(words), 1)


def rank_of(scores: np.ndarray, label: int) -> int:
    """Rank of ``label`` among one image's class scores (1 = the highest score)."""
    return int(1 + np.sum(scores > scores[label]))


def top_classes(result: LiveResult, row: int, n: int = 3) -> list[tuple[int, float]]:
    """The ``n`` best classes of one image, best first, with their probability (calibrated models) or SVM score.

    Probabilities are a softmax of the scores, so both give the same order.
    """
    values = result.probabilities[row] if result.probabilities is not None else result.scores[row]
    order = np.argsort(-result.scores[row], kind="stable")[:n]
    return [(int(c), float(values[c])) for c in order]


def percent(p: float) -> str:
    """'87%'; '<1%' and '>99%' rather than a misleading 0% or 100%."""
    if p < 0.005:
        return "<1%"
    if p > 0.995:
        return ">99%"
    return f"{100 * p:.0f}%"


# --------------------------------------------------------------------------- #
# Your own pictures: prepared like STL-10 images, then classified like them
# --------------------------------------------------------------------------- #
class ImageFileError(ValueError):
    """A picture that cannot be used: missing, unreadable, or in a format OpenCV cannot decode."""


@dataclass
class UserImage:
    """One of your own pictures, prepared like the STL-10 images the model learned from."""

    path: Path
    original_size: tuple[int, int]  # (width, height) of the file, in pixels
    image: np.ndarray  # (size, size, 3) uint8 RGB: exactly what the model sees


def read_image_file(path: Path) -> np.ndarray:
    """Decode a picture into an RGB uint8 array of shape (height, width, 3)."""
    path = Path(path)
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise ImageFileError(f"{path.name}: cannot open the file ({exc.strerror or exc})") from exc
    # np.fromfile + imdecode instead of cv2.imread: on Windows, imread cannot open a path that contains
    # non-English characters (for example an Arabic folder name). IMREAD_COLOR also turns grayscale and
    # 16-bit pictures into ordinary 8-bit colour, and turns phone photos upright (their EXIF orientation).
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        raise ImageFileError(f"{path.name}: OpenCV cannot read this file. Use JPG, PNG, BMP, WebP, TIFF or GIF "
                             "(HEIC and AVIF are not supported: save the picture as JPG first).")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV gives B, G, R; STL-10 and the model use R, G, B
    if path.suffix.lower() in (".png", ".webp", ".tif", ".tiff"):  # formats that can have transparent pixels
        raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.shape[:2] == rgb.shape[:2]:
            # A transparent background becomes white, as image viewers show it. Ignoring transparency would
            # keep whatever colour the hidden pixels store (often black) and so invent edges SIFT would see.
            full = 255.0 if raw.dtype == np.uint8 else 65535.0 if raw.dtype == np.uint16 else 1.0
            alpha = raw[:, :, 3:].astype(np.float32) / full
            rgb = np.rint(rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return rgb


def prepare_image(rgb: np.ndarray, size: int = 96) -> np.ndarray:
    """Cut the centre square out of a picture and shrink it to ``size`` x ``size`` pixels.

    Why: the model was trained on 96 x 96 STL-10 images. Its dense-SIFT patches are 16 x 16 px (L5), a sixth
    of the image's width, and its visual words were learned at that scale (L12). In a 4000 x 3000 photo a
    16 px patch would cover a tiny fragment of the object, so its descriptor would look like nothing the
    model learned. The centre square keeps the middle, where the object usually is. Squashing the whole
    picture into a square instead would tilt its edges, and so change the gradient directions SIFT measures.
    """
    height, width = rgb.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = np.ascontiguousarray(rgb[top:top + side, left:left + side])
    if side == size:
        return square
    # INTER_AREA averages all the pixels that shrink into one, so no false edges (aliasing) appear.
    # A picture smaller than size x size (rare) is enlarged smoothly instead.
    method = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=method)


def load_user_image(path: Path, size: int = 96) -> UserImage:
    """Read a picture from disk and prepare it like an STL-10 image (see ``prepare_image``)."""
    rgb = read_image_file(path)
    return UserImage(Path(path), (rgb.shape[1], rgb.shape[0]), prepare_image(rgb, size))


def class_from_filename(path: Path, class_names: list[str]) -> int:
    """The true class written in a file name, or UNKNOWN.

    Only the person who chose a picture knows what it shows, so the file name can say it. If the name
    contains exactly one class name as a word of its own (cat_1.jpg, my dog.png, Ship-3.webp), that is the
    true class and the card shows ✓ or ✗, like a test image. Otherwise (IMG_2034.jpg, cats.jpg,
    cat_and_dog.jpg) the class stays unknown and the card shows only the prediction.
    """
    words = set(re.split(r"[^a-z]+", Path(path).stem.lower()))
    found = [c for c, name in enumerate(class_names) if name.lower() in words]
    return found[0] if len(found) == 1 else UNKNOWN


def display_name(path: Path, number: int) -> str:
    """The name of picture ``number`` (1, 2, ...) in the figures: its file name without the extension.

    matplotlib draws text letter by letter, left to right, without joining the letters, so an Arabic (or any
    other non-English) name would come out garbled. Such pictures are called 'image 1', 'image 2', ... in the
    figures; the console prints their real names next to the same numbers.
    """
    stem = Path(path).stem
    return stem if stem.isascii() else f"image {number}"


# --------------------------------------------------------------------------- #
# Figure 1: the live demo, one card per image
# --------------------------------------------------------------------------- #
def grid_shape(n: int, max_cols: int = 5) -> tuple[int, int]:
    """Rows x columns for n cards: at most 5 per row, rows as even as possible (8 -> 2 x 4)."""
    rows = math.ceil(n / max_cols)
    return rows, math.ceil(n / rows)


def _status(ok: bool) -> tuple[str, str]:
    """Text and colour of a verdict: a mark and a word, so it never relies on colour alone."""
    return (f"{CHECK} Correct", TEXT_GOOD) if ok else (f"{CROSS} Misclassified", STATUS_BAD)


def _hspace_for_gap(gap_pt: float, total_pt: float, n: int) -> float:
    """GridSpec hspace that leaves ``gap_pt`` points between ``n`` stacked axes.

    matplotlib measures hspace as a fraction of the mean axes height, so a fixed
    gap for text needs a different hspace for every figure size.
    """
    if n < 2:
        return 0.0
    return n * gap_pt / max(total_pt - (n - 1) * gap_pt, 1.0)


def _plain_axes(ax: Axes, keep_left: bool = False) -> None:
    for side in ("top", "right") if keep_left else ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _fit(text: str, width_pt: float, char_pt: float = 4.7) -> str:
    """Shorten ``text`` with '…' to fit ``width_pt`` points (8.5 pt text: about 4.7 pt per character)."""
    room = max(int(width_pt / char_pt), 2)
    return text if len(text) <= room else text[:room - 1] + "…"


def draw_demo_grid(fig: Figure, model: TrainedModel, images: np.ndarray, true_labels: np.ndarray,
                   result: LiveResult, *, title: str, subtitle: str, captions: list[str],
                   captions_below: bool = False, leave_room_for_controls: bool = False) -> list[Axes]:
    """One card per image: the verdict, the image, 'True / Predicted', and its BoVW histogram.

    ``true_labels`` holds UNKNOWN for a picture whose class nobody gave (see ``class_from_filename``): its
    card shows only the prediction. ``captions`` name the images: short ones ('#130') next to the histogram
    title, file names on a line of their own under the labels (``captions_below``). Returns the image axes
    in card order, so the demo window knows which image was clicked.
    """
    n = len(images)
    names = model.class_names
    true_labels = np.asarray(true_labels)
    known = true_labels != UNKNOWN
    fig.text(0.03, 0.965, title, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.912, subtitle, fontsize=11, color=INK_2, va="top", linespacing=1.5)
    if known.any():  # a score only over the images whose true class is known
        n_correct = int(np.sum(result.predicted[known] == true_labels[known]))
        fig.text(0.97, 0.965, f"{n_correct} of {int(known.sum())} correct", fontsize=17, fontweight="bold",
                 color=INK, ha="right", va="top")
        fig.text(0.97, 0.912, "on these images" if known.all() else "named after their class", fontsize=11,
                 color=INK_2, ha="right", va="top")

    rows, cols = grid_shape(n)
    panel = 0.36  # height of the top-3 panel under each image, relative to the image
    left, right, wspace = 0.03, 0.97, 0.18
    top = 0.84 - 0.03 * subtitle.count("\n")  # a two-line subtitle (improved model) needs a little more room
    bottom = 0.11 if leave_room_for_controls else 0.04
    fig_w_pt, fig_h_pt = 72 * fig.get_figwidth(), 72 * fig.get_figheight()
    row_gap_pt = 30.0  # room for the verdict above each image
    text_gap_pt = 70.0 if captions_below else 54.0  # room for the label lines and the histogram title
    # Few images (one row): the cards would be taller than their content, so centre them instead.
    card_w_pt = (right - left) * fig_w_pt / (cols + (cols - 1) * wspace)
    needed_pt = rows * ((1 + panel) * card_w_pt + text_gap_pt) + (rows - 1) * row_gap_pt  # image + top-3 panel
    slack = (top - bottom) - needed_pt / fig_h_pt
    if slack > 0:
        top, bottom = top - slack / 2, bottom + slack / 2
    grid_pt = (top - bottom) * fig_h_pt
    outer = fig.add_gridspec(rows, cols, left=left, right=right, top=top, bottom=bottom, wspace=wspace,
                             hspace=_hspace_for_gap(row_gap_pt, grid_pt, rows))
    card_pt = (grid_pt - (rows - 1) * row_gap_pt) / rows
    panel_title = "Top 3 classes" + (" · probability" if result.probabilities is not None else " · SVM score")
    image_axes = []
    for i in range(n):
        card = outer[i // cols, i % cols].subgridspec(2, 1, height_ratios=[1, panel],
                                                      hspace=_hspace_for_gap(text_gap_pt, card_pt, 2))
        true, pred = int(true_labels[i]), int(result.predicted[i])
        if true == UNKNOWN:  # a picture nobody named: a neutral card, the prediction only
            status, status_color, edge_color = "? True class not given", INK_2, REST_GRAY
        else:
            status, status_color = _status(pred == true)
            edge_color = STATUS_GOOD if pred == true else STATUS_BAD

        ax_img = fig.add_subplot(card[0])
        ax_img.imshow(images[i], interpolation="nearest")  # nearest: shows how small 96 x 96 really is
        ax_img.set_anchor("S")  # keep the image right above its labels
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_edgecolor(edge_color)
            spine.set_linewidth(4)
        ax_img.set_title(status, fontsize=11, fontweight="bold", color=status_color, pad=5)
        label_style = dict(xy=(0.5, 0), xycoords="axes fraction", textcoords="offset points", ha="center",
                           va="top", fontsize=12, color=INK)
        ax_img.annotate(f"True: {'?' if true == UNKNOWN else names[true]}", xytext=(0, -6), **label_style)
        ax_img.annotate(f"Predicted: {names[pred]}", xytext=(0, -22), fontweight="bold", **label_style)
        if captions_below:  # a file name gets the card's full width
            ax_img.annotate(_fit(captions[i], card_w_pt, char_pt=5.2), xytext=(0, -40),
                            **{**label_style, "fontsize": 9.5, "color": INK_2})
        image_axes.append(ax_img)

        ax_t = fig.add_subplot(card[1])
        draw_top_classes(ax_t, model, result, i, true_label=true, color=INK if true == UNKNOWN else edge_color,
                         width_pt=card_w_pt)
        ax_t.set_title(panel_title, fontsize=8.5, color=INK_2, loc="left", pad=2)
        if not captions_below:  # a short name shares this line with the panel title
            ax_t.set_title(_fit(captions[i], card_w_pt - 4.7 * len(panel_title) - 10), fontsize=8.5,
                           color=INK_2, loc="right", pad=2)
    return image_axes


def draw_top_classes(ax: Axes, model: TrainedModel, result: LiveResult, row: int, *, true_label: int, color: str,
                     width_pt: float) -> None:
    """The 3 best classes of one image, one line each: name, bar, probability (or SVM score).

    Models without probabilities show SVM scores; their bars run from the image's lowest class score to its
    highest. ``width_pt`` is the panel's width, which fixes the name and number columns.
    """
    names = model.class_names
    top = top_classes(result, row)
    pred = top[0][0]
    if result.probabilities is not None:
        fills = [v for _, v in top]
        labels = [percent(v) for _, v in top]
    else:
        s = result.scores[row]
        lo, hi = float(s.min()), float(s.max())
        fills = [(v - lo) / (hi - lo) if hi > lo else 1.0 for _, v in top]
        labels = [f"{v:+.2f}" for _, v in top]
    x0 = min(66.0 / width_pt, 0.45)  # bars start after the class names...
    x1 = 1.0 - min(30.0 / width_pt, 0.2)  # ...and end before the numbers
    n = len(top)
    for rank, ((c, _), fill, label) in enumerate(zip(top, fills, labels)):
        y = n - 1 - rank
        weight = "bold" if c == pred else "normal"
        ax.barh(y, x1 - x0, left=x0, height=0.5, color=TRACK_GRAY, zorder=1)
        ax.barh(y, max(fill, 0.01) * (x1 - x0), left=x0, height=0.5, color=color if c == pred else REST_GRAY,
                zorder=2)
        name = names[c] + (" (true)" if c == true_label and c != pred else "")
        ax.text(0.0, y, _fit(name, x0 * width_pt - 3, char_pt=4.6), ha="left", va="center", fontsize=8.5,
                color=INK, fontweight=weight)
        ax.text(1.0, y, label, ha="right", va="center", fontsize=8.5, color=INK, fontweight=weight)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# --------------------------------------------------------------------------- #
# Figure 2: under the hood (how the model sees one image)
# --------------------------------------------------------------------------- #
def draw_under_the_hood(fig: Figure, model: TrainedModel, image: np.ndarray, result: LiveResult, row: int, *,
                        what: str, true_label: int | None, note: str = "") -> None:
    """Dense-SIFT grid -> one descriptor -> BoVW histogram -> SVM scores, for one image.

    ``what`` names the image in the title ('test image #130', "your picture 'cat_1'"); ``note`` is added to
    the line below the title (for a picture: how it was prepared).
    """
    names = model.class_names
    positions = grid_positions(model.params)  # (n_patches, 3): x, y, patch size
    words = result.words[row]
    counts = np.bincount(words, minlength=model.k)
    top = [int(w) for w in np.argsort(-counts, kind="stable")[:3] if counts[w] > 0]  # most frequent words here
    example = int(np.flatnonzero(words == top[0])[0])  # first patch of the most frequent word
    pred = int(result.predicted[row])

    verdict = f"Predicted: {names[pred]}"
    if true_label is not None:
        status, _ = _status(pred == true_label)
        verdict = f"True: {names[true_label]}  ·  Predicted: {names[pred]} ({status})"
    fig.text(0.03, 0.965, f"How the model sees {what}", fontsize=17, fontweight="bold", color=INK, va="top")
    model_text = wrap_description(f"{model.describe()}, {model.svm_label}", 140)
    if model.upgrades():  # the longer description of an improved model gets a line (or two) of its own
        details = f"{verdict}" + (f"  ·  {note}" if note else "") + f"\n{model_text}"
    else:
        details = f"{verdict}  ·  {model_text}" + (f"  ·  {note}" if note else "")
    fig.text(0.03, 0.912, details, fontsize=11, color=INK_2, va="top", linespacing=1.5)
    top_y = 0.83 - 0.03 * details.count("\n")

    # 1. The image and its dense grid; the patches of the 3 most frequent words are coloured.
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.03, right=0.39, top=top_y, bottom=0.17)[0])
    ax.imshow(image, interpolation="nearest")
    x, y, p = positions[example]
    sizes = sorted({int(q) for q in positions[:, 2]})
    grid = positions[positions[:, 2] == p]  # several patch sizes: dots for the example's size only
    dense = len(grid) > 200
    ax.scatter(grid[:, 0], grid[:, 1], s=5 if dense else 10, c="white", edgecolors=INK,
               linewidths=0.4 if dense else 0.5, zorder=2)
    handles = []
    for j, w in enumerate(top):
        sel = words == w
        ax.scatter(positions[sel, 0], positions[sel, 1], s=40 if dense else 75, c=WORD_COLORS[j],
                   edgecolors="white", linewidths=1.0 if dense else 1.2, zorder=3)
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=9, markerfacecolor=WORD_COLORS[j],
                              markeredgecolor="white", label=f"word {w}: {counts[w]} of {len(words):,} patches"))
    ax.add_patch(Rectangle((x - p / 2 - 0.5, y - p / 2 - 0.5), p, p, fill=False, edgecolor=WORD_COLORS[0],
                           linewidth=2.5, zorder=4))
    ax.set_xticks([])
    ax.set_yticks([])
    grid_title = (f"1  Dense SIFT grid (L5): {len(words)} patches, {int(p)} × {int(p)} px" if len(sizes) == 1
                  else f"1  Dense SIFT (L5): {len(words):,} patches, {len(sizes)} sizes; dots = {int(p)} px")
    ax.set_title(grid_title, loc="left", fontsize=11.5, color=INK, pad=8)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.01), frameon=False, fontsize=10,
              title="Most frequent visual words here (square = the patch on the right)", title_fontsize=9.5,
              labelcolor=INK, alignment="left")

    right = fig.add_gridspec(3, 2, left=0.47, right=0.98, top=top_y, bottom=0.11, width_ratios=[1, 3.4],
                             hspace=0.95, wspace=0.12)

    # 2. One patch and its SIFT descriptor: 4 x 4 cells x 8 gradient directions = 128 numbers.
    ax_p = fig.add_subplot(right[0, 0])
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)  # SIFT works on the grayscale image
    x0, y0, size = int(round(x - p / 2)), int(round(y - p / 2)), int(p)
    ax_p.imshow(gray[y0:y0 + size, x0:x0 + size], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for t in (size / 4, size / 2, 3 * size / 4):  # the 4 x 4 cells of the descriptor
        ax_p.axhline(t - 0.5, color="white", linewidth=0.8, alpha=0.85)
        ax_p.axvline(t - 0.5, color="white", linewidth=0.8, alpha=0.85)
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    for spine in ax_p.spines.values():
        spine.set_edgecolor(WORD_COLORS[0])
        spine.set_linewidth(2.5)
    ax_p.set_title("2  One patch", loc="left", fontsize=11.5, color=INK, pad=8)

    ax_d = fig.add_subplot(right[0, 1])
    d = result.descriptors[row, example]
    n_dims = len(d)
    for c in range(1, n_dims // 8, 2):  # shade every other cell (8 orientation bins per cell)
        ax_d.axvspan(8 * c - 0.5, 8 * c + 7.5, color="#f3f3f3", zorder=0)
    ax_d.bar(np.arange(n_dims), d, width=0.8, color=WORD_COLORS[0], zorder=2)
    ax_d.set_xlim(-0.5, n_dims - 0.5)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    _plain_axes(ax_d)
    ax_d.set_xlabel(f"{n_dims} numbers = 4 × 4 cells × 8 gradient directions (one band per cell)",
                    fontsize=9, color=INK_2)
    ax_d.set_title(f"→ its SIFT descriptor; nearest visual word: word {top[0]}", loc="left", fontsize=11.5,
                   color=INK, pad=8)

    # 3. The BoVW histogram (L12): the share of patches whose nearest visual word is each word. It is the main
    # model's SVM input. With soft votes or max pooling the SVM gets a variant of it, which the caption names:
    # drawn as such, those votes cover most words and hide the idea of the histogram.
    ax_h = fig.add_subplot(right[1, :])
    enc = model.encoding
    pooled = enc.assignment == "soft" or enc.pooling == "max"
    h = word_shares(words, model.k)
    used = np.flatnonzero(h)
    ax_h.vlines(used, 0, h[used], color=REST_GRAY, linewidth=1.2)
    for j, w in enumerate(top):
        ax_h.vlines([w], 0, [h[w]], color=WORD_COLORS[j], linewidth=3.5, zorder=3)
    # A key in the empty band above the bars: labels on the bars would collide when two words are close.
    ax_h.legend(handles=[Line2D([], [], color=WORD_COLORS[j], linewidth=3.5, label=f"word {w}")
                         for j, w in enumerate(top)], loc="upper left", ncol=len(top), frameon=False, fontsize=9,
                labelcolor=INK, handlelength=1.2, borderaxespad=0.1)
    ax_h.set_xlim(-0.5, len(h) - 0.5)
    ax_h.set_ylim(0, float(h.max()) * 1.6 if h.max() > 0 else 1.0)  # the top band stays free for the key
    _plain_axes(ax_h, keep_left=True)
    ax_h.tick_params(labelsize=8.5, colors=INK_2, length=3)
    ax_h.set_ylabel("share of patches", fontsize=9, color=INK_2)
    regions = sum(4**level for level in range(1, enc.pyramid_levels))  # 4 quarters (+ 16 cells at 3 levels)
    xlabel = f"visual word (0 to {model.k - 1:,})"
    if pooled:  # the SVM gets soft / max-pooled votes instead of this histogram
        vote = (f"each patch votes for its {enc.soft_neighbors} nearest words" if enc.assignment == "soft"
                else "each patch votes for its nearest word")
        pool = "each word keeps its strongest vote" if enc.pooling == "max" else "the votes are added up"
        rest = ([f"the same for each of {regions} image regions"] if regions else []) + (
            ["plus the colour histogram"] if enc.color_bins else [])
        xlabel += f".  For the SVM, {vote}, and\n{pool}" + ("; " + ", ".join(rest) if rest else "") + "."
    else:
        more = ([f"the same histogram for each of {regions} image regions"] if regions else []) + (
            ["the colour histogram"] if enc.color_bins else [])
        if more:  # the SVM of an improved model sees more than this histogram
            xlabel += f".  The SVM also gets {' and '.join(more)}."
    ax_h.set_xlabel(xlabel, fontsize=9, color=INK_2)
    plain = (enc.normalization == "l1" and not enc.hellinger and not pooled and not regions
             and not enc.color_bins)  # the drawn histogram is exactly the SVM's input
    histogram_title = ("3  Nearest visual word for every patch (L12) → histogram = the SVM's input" if plain
                       else "3  Nearest visual word for every patch (L12) → word histogram")
    ax_h.set_title(histogram_title, loc="left", fontsize=11.5, color=INK, pad=8)
    ax_h.text(1.0, 1.0, f"{len(np.unique(words))} of {model.k:,} words used", transform=ax_h.transAxes,
              ha="right", va="top", fontsize=9, color=INK_2)

    # 4. The SVM: one score per class (one-vs-rest); the highest score wins. A calibrated model shows its
    # scores as probabilities (softmax at its temperature, same order), so the winner stands out.
    ax_s = fig.add_subplot(right[2, :])
    probs = result.probabilities[row] if result.probabilities is not None else None
    s = probs if probs is not None else result.scores[row]
    ax_s.bar(np.arange(len(s)), s, width=0.7, color=[INK if c == pred else "#c2c2c2" for c in range(len(s))],
             zorder=2)
    ax_s.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax_s.annotate("predicted" if probs is None else f"predicted: {percent(float(s[pred]))}",
                  (pred, max(float(s[pred]), 0.0)), xytext=(0, 3), textcoords="offset points",
                  ha="center", va="bottom", fontsize=9, color=INK)
    if probs is None:
        lo, hi = float(min(s.min(), 0.0)), float(max(s.max(), 0.0))
        ax_s.set_ylim(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo) + 1e-9)
    else:
        ax_s.set_ylim(0, 1.3)
        ax_s.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    labels = [f"{name}\n(true)" if c == true_label else name for c, name in enumerate(names)]
    ax_s.set_xticks(np.arange(len(s)), labels, fontsize=9, color=INK)
    _plain_axes(ax_s, keep_left=True)
    ax_s.tick_params(axis="y", labelsize=8.5, colors=INK_2, length=3)
    ax_s.tick_params(axis="x", length=0)
    ax_s.set_ylabel("SVM score" if probs is None else "probability", fontsize=9, color=INK_2)
    svm = f"{model.svm_label[0].upper()}{model.svm_label[1:]}"
    ax_s.set_title(f"4  {svm} (L11): one score per class" + ("" if probs is None else ", as a probability")
                   + f"; the highest wins → {names[pred]}", loc="left", fontsize=11.5, color=INK, pad=8)


# --------------------------------------------------------------------------- #
# Figure 3: why this class? (the linear SVM's exact evidence, see explain.py)
# --------------------------------------------------------------------------- #
@dataclass
class Why:
    """One image's evidence for its predicted class and for the class it is compared with."""

    classes: list[int]  # [predicted class, compared class]: the true class if the prediction is wrong, else the 2nd
    evidence: list[Evidence]  # the same order
    votes: WordVotes  # this image's votes (n_patches, m)
    votes_mirror: WordVotes | None  # its mirror image's (models with mirror averaging)

    def top_words(self, n: int = N_WORDS_SHOWN) -> list[int]:
        """The visual words that raised the predicted class's score most."""
        word = self.evidence[0].word
        order = np.argsort(-word, kind="stable")[:n]
        return [int(w) for w in order if word[w] > 0]

    def patches_of(self, word: int) -> list[tuple[float, int, bool]]:
        """This image's patches that voted for ``word``, by their share of the predicted class's score:
        (share, patch index, seen in the mirror image), largest share first, one entry per patch."""
        ev = self.evidence[0]
        best: dict[tuple[int, bool], float] = {}
        for pair, votes, mirrored in ((ev.pair, self.votes, False), (ev.pair_mirror, self.votes_mirror, True)):
            if pair is None or votes is None:
                continue
            for p, j in zip(*np.nonzero(votes.words == word)):
                key = (int(p), mirrored)
                best[key] = max(best.get(key, -np.inf), float(pair[p, j]))
        return sorted(((v, p, m) for (p, m), v in best.items()), reverse=True)


def explain_prediction(model: TrainedModel, result: LiveResult, row: int, true_label: int | None = None) -> Why | None:
    """Split one image's scores into its patches' evidence (None if the SVM is not linear)."""
    if not model.explainable:
        return None
    pred = int(result.predicted[row])
    if true_label is not None and true_label not in (UNKNOWN, pred):
        other = int(true_label)
    else:
        other = int(np.argsort(-result.scores[row], kind="stable")[1])
    votes = result.votes.take(row) if result.votes is not None else WordVotes.hard(result.words[row])
    votes_m = result.votes_mirror.take(row) if result.votes_mirror is not None else None
    mirror = {}
    if votes_m is not None and result.histograms_mirror is not None:
        mirror = dict(x_mirror=result.histograms_mirror[row], votes_mirror=votes_m)
    positions = grid_positions(model.params)
    evidence = [class_evidence(model.classifier, c, result.histograms[row], votes, model.k, model.encoding,
                               positions, model.params.image_size, **mirror) for c in (pred, other)]
    return Why([pred, other], evidence, votes, votes_m)


def _evidence_rgba(values: np.ndarray) -> np.ndarray:
    """Evidence in -1..1 -> RGBA: red for, blue against, transparent where there is little evidence."""
    v = np.clip(values, -1.0, 1.0)
    rgba = matplotlib.colormaps[EVIDENCE_CMAP]((v + 1.0) / 2.0)
    rgba[..., 3] = 0.85 * np.abs(v) ** 0.7
    return rgba


def _patch_axes(ax: Axes, patch: np.ndarray, edge: str | None = None) -> None:
    ax.imshow(patch, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(edge or "#d0d0d0")
        spine.set_linewidth(2.2 if edge else 0.8)


def draw_why(fig: Figure, model: TrainedModel, image: np.ndarray, result: LiveResult, row: int, *, what: str,
             true_label: int | None, note: str = "", train_images: Any = None) -> Why | None:
    """Why this class: where in the image the evidence for (and against) the class lies, the class
    probabilities, and the visual words that spoke most for the class, next to training patches like them.

    ``train_images`` (an ``STL10Images`` of the training split) shows those training patches; without it
    the view shows other patches of this image instead. Returns the evidence (None if the SVM is not linear).
    """
    names = model.class_names
    pred = int(result.predicted[row])
    scores = result.scores[row]
    probs = result.probabilities[row] if result.probabilities is not None else None

    def confidence(c: int) -> str:
        return percent(probs[c]) if probs is not None else f"SVM score {scores[c]:+.2f}"

    verdict = f"Predicted: {names[pred]} ({confidence(pred)})"
    if true_label is not None:
        status, _ = _status(pred == true_label)
        verdict = f"True: {names[true_label]}  ·  {verdict}  ·  {status}"
    fig.text(0.03, 0.965, f"Why the model says “{names[pred]}” for {what}", fontsize=17, fontweight="bold",
             color=INK, va="top")
    details = (verdict + (f"  ·  {note}" if note else "") + "\n"
               + wrap_description(f"{model.describe()}, {model.svm_label}", 140))
    fig.text(0.03, 0.912, details, fontsize=11, color=INK_2, va="top", linespacing=1.5)
    top_y = 0.83 - 0.03 * details.count("\n")

    why = explain_prediction(model, result, row, true_label)
    if why is None:
        fig.text(0.5, 0.45, "This model's SVM kernel is not linear, so its score cannot be split into the\n"
                 "evidence of each patch. The 'how it works' view shows what the model computes.",
                 ha="center", va="center", fontsize=13, color=INK_2)
        return None

    positions = grid_positions(model.params)
    size = model.params.image_size
    row1 = fig.add_gridspec(1, 3, left=0.03, right=0.98, top=top_y, bottom=0.36, width_ratios=[1, 1, 1.2],
                            wspace=0.22)  # room for the class names left of panel 3

    # 1-2. Evidence maps: every patch's share of the score, spread over its pixels (exact, see explain.py).
    maps = [evidence_map(ev.patch, positions, size) for ev in why.evidence]
    # One colour scale for both maps, set by the 99th percentile of |evidence|: a few extreme pixels would
    # otherwise wash out the rest (stronger pixels show the full colour).
    vmax = float(np.percentile(np.abs(np.stack(maps)), 99)) or max(float(np.abs(m).max()) for m in maps) or 1.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
    base = 0.3 + 0.7 * gray / 255.0  # a light gray copy, so the colours stand out
    for j, (ev, emap) in enumerate(zip(why.evidence, maps)):
        ax = fig.add_subplot(row1[0, j])
        ax.imshow(base, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.imshow(_evidence_rgba(emap / vmax), interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_anchor("N")
        c = why.classes[j]
        role = "predicted" if j == 0 else ("true class" if c == true_label else "2nd best")
        ax.set_title(f"{j + 1}  Evidence for {names[c]} ({role}, {confidence(c)})", loc="left", fontsize=11.5,
                     color=INK, pad=8)
        ax.set_xlabel(f"score {signed(ev.score)} = patches {signed(ev.patch.sum())}"
                      + (f" + colour {signed(ev.colour)}" if model.encoding.color_bins else "")
                      + f" + bias {signed(ev.constant)}", fontsize=9.5, color=INK_2, labelpad=6)
    cax = fig.add_axes((0.03 + 0.05, 0.297, 0.48, 0.018))
    bar = fig.colorbar(ScalarMappable(norm=Normalize(-vmax, vmax), cmap=EVIDENCE_CMAP), cax=cax,
                       orientation="horizontal")
    bar.set_ticks([-vmax, 0, vmax], labels=["against the class", "0", "for the class"])
    bar.ax.tick_params(labelsize=9, colors=INK_2, length=0)
    bar.outline.set_visible(False)

    # 3. All class probabilities (or SVM scores), best first.
    ax_p = fig.add_subplot(row1[0, 2])
    order = np.argsort(-scores, kind="stable")
    values = probs if probs is not None else scores
    shown = values[order]
    colors = [INK if c == pred else (WORD_COLORS[0] if c == why.classes[1] else "#c2c2c2") for c in order]
    ax_p.barh(np.arange(len(order)), shown, height=0.68, color=colors, zorder=2)
    ax_p.set_yticks(np.arange(len(order)), [names[c] + (" (true)" if c == true_label else "") for c in order],
                    fontsize=10, color=INK)
    ax_p.invert_yaxis()
    _plain_axes(ax_p, keep_left=True)
    ax_p.tick_params(axis="y", length=0)
    ax_p.tick_params(axis="x", labelsize=8.5, colors=INK_2, length=3)
    if probs is not None:
        ax_p.set_xlim(0, 1.12)
        ax_p.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
        for y, v in enumerate(shown):
            ax_p.text(v + 0.015, y, percent(v), va="center", fontsize=9, color=INK)
        ax_p.set_title("3  Class probabilities (calibrated SVM scores)", loc="left", fontsize=11.5, color=INK, pad=8)
    else:
        ax_p.axvline(0, color=AXIS, linewidth=0.8)
        ax_p.set_title("3  SVM score of every class", loc="left", fontsize=11.5, color=INK, pad=8)

    # 4. The visual words that spoke most for the predicted class, with training patches like them.
    words = why.top_words()
    fig.text(0.03, 0.235, f"4  The visual words that spoke most for {names[pred]}: framed, where the word is in "
             "this image; next to it, " + ("training patches closest to the word (L12)"
                                           if model.atlas is not None and train_images is not None
                                           else "other patches of this image with the same word"),
             fontsize=11.5, color=INK, va="bottom")
    if not words:
        return why
    groups = fig.add_gridspec(1, N_WORDS_SHOWN, left=0.03, right=0.98, top=0.215, bottom=0.07, wspace=0.22)
    flipped = np.ascontiguousarray(image[:, ::-1])
    for g, w in enumerate(words):
        cells = groups[0, g].subgridspec(1, 1 + N_EXAMPLES_SHOWN, wspace=0.08)
        found = why.patches_of(w)
        examples: list[np.ndarray] = []
        if found:
            _, p, mirrored = found[0]
            pos = mirror_positions(positions[p:p + 1], size)[0] if mirrored else positions[p]
            ax = fig.add_subplot(cells[0, 0])
            _patch_axes(ax, crop_patch(flipped if mirrored else image, pos), edge=WORD_COLORS[1])
            ax.set_title(f"word {w}  {why.evidence[0].word[w]:+.2f}", loc="left", fontsize=9.5, color=INK, pad=3)
        if model.atlas is not None and train_images is not None:
            pairs = [(int(r), int(q)) for r, q in model.atlas[w] if r >= 0][:N_EXAMPLES_SHOWN]
            if pairs:
                pictures = train_images.get(np.array([r for r, _ in pairs]))
                examples = [crop_patch(pic, positions[q]) for pic, (_, q) in zip(pictures, pairs)]
        else:
            for _, p, mirrored in found[1:1 + N_EXAMPLES_SHOWN]:
                pos = mirror_positions(positions[p:p + 1], size)[0] if mirrored else positions[p]
                examples.append(crop_patch(flipped if mirrored else image, pos))
        for e, patch in enumerate(examples):
            _patch_axes(fig.add_subplot(cells[0, 1 + e]), patch)
    fig.text(0.03, 0.025, "Red patches raise the class's SVM score, blue ones lower it. The split is exact: a linear "
             "SVM's score is a sum over the visual words, and each word's value comes from the patches that voted "
             "for it.", fontsize=9.5, color=INK_2, va="center")
    return why
