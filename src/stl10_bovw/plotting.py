"""Figures for the report (matplotlib, saved as PNG).

Colours: unlabelled vocabulary = blue, labelled vocabulary = orange (a
colour-blind-safe categorical pair); confusion matrices use a single-hue blue
ramp (light = near zero, dark = high). Text always uses neutral inks, and every
series is also named in a legend, so no information is carried by colour alone.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

from .evaluation import normalize_confusion  # noqa: E402

INK = "#191919"  # primary text
INK_2 = "#666666"  # secondary text (axes, legend, notes)
GRID = "#e7e7e7"  # hairline gridlines
AXIS = "#c2c2c2"  # axis lines
SOURCE_COLORS = {"unlabeled": "#257de0", "labeled": "#f47230"}
SOURCE_LABELS = {"unlabeled": "Unlabelled vocabulary", "labeled": "Labelled vocabulary"}
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.titlecolor": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _finish(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _style_axes(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)


def plot_image_grid(images: np.ndarray, titles: list[str], path: Path, ncols: int = 10,
                    suptitle: str | None = None) -> Path:
    """Grid of images with a caption above each (used for the 50-sample grid)."""
    n = len(images)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.3, nrows * 1.55))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, img, title in zip(np.atleast_1d(axes).ravel(), images, titles):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title, fontsize=8, color=INK, pad=3)
    if suptitle:
        fig.suptitle(suptitle, color=INK, fontsize=12, y=1.0)
    fig.tight_layout()
    return _finish(fig, path)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path, title: str | None = None,
                          annotate_min: float = 0.10) -> Path:
    """Row-normalised confusion matrix heatmap.

    Numbers are printed on the diagonal (per-class accuracy) and for confusions
    of at least ``annotate_min``; the full matrix is saved alongside as CSV.
    """
    norm = normalize_confusion(cm)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    im = ax.imshow(norm, cmap=BLUE_RAMP, vmin=0.0, vmax=1.0)
    for i in range(n):
        for j in range(n):
            v = norm[i, j]
            if i == j or v >= annotate_min:
                r, g, b = to_rgb(BLUE_RAMP(v))
                luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if luminance < 0.5 else INK,
                        fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(n), class_names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Fraction of the true class", color=INK_2)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(color=INK_2, length=2)
    note = (f"Row-normalised. Numbers shown on the diagonal and for confusions >= {annotate_min:.0%}; "
            "full matrix in the CSV.")
    ax.text(0.0, 1.015, note, transform=ax.transAxes, fontsize=8, color=INK_2, va="bottom", ha="left")
    if title:
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=20)
    return _finish(fig, path)


def _end_labels(ax: plt.Axes, ends: list[list[float]], min_gap_frac: float = 0.045) -> None:
    """Value labels right of each curve's last point, pushed apart if they would overlap."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    min_gap = min_gap_frac * (hi - lo)
    order = sorted(range(len(ends)), key=lambda j: ends[j][1])
    label_y = [ends[j][1] for j in order]
    for j in range(1, len(label_y)):  # bottom-up: keep at least min_gap between neighbours
        label_y[j] = max(label_y[j], label_y[j - 1] + min_gap)
    shift = (sum(ends[j][1] for j in order) - sum(label_y)) / len(label_y)  # re-centre the group
    for j, y_lab in zip(order, label_y):
        x, y = ends[j]
        ax.annotate(f"{y:.1f}%", (x, y), xytext=(x * 1.13, y_lab + shift), textcoords="data",
                    va="center", fontsize=9, color=INK_2)


def plot_accuracy_vs_k(df: pd.DataFrame, path: Path, title: str | None = None,
                       baseline: tuple[str, float] | None = None) -> Path:
    """Test accuracy against vocabulary size, one line per vocabulary source.

    Error bars: +/-1 standard deviation over folds (folds protocol) or +/-1
    binomial standard error of the test accuracy (full protocol).
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    _style_axes(ax)
    all_k: set[int] = set()
    err_kind = "SE"
    ends: list[list[float]] = []  # [x, y] of each curve's last point, for the end labels
    sources = [s for s in ("unlabeled", "labeled") if (df["source"] == s).any()]
    for i, source in enumerate(sources):
        sub = df[df["source"] == source].sort_values("k")
        acc = 100 * sub["accuracy_mean"].to_numpy(dtype=float)
        std = sub["accuracy_std"].to_numpy(dtype=float)
        se = sub["accuracy_se"].to_numpy(dtype=float)
        if np.all(np.isfinite(std)):
            err, err_kind = 100 * std, "SD over folds"
        else:
            err, err_kind = 100 * se, "binomial SE"
        ks = sub["k"].to_numpy(dtype=int)
        all_k.update(ks.tolist())
        # Small horizontal dodge (x0.97 / x1.03 on the log axis) so overlapping error bars stay apart.
        dodge = 1.0 + 0.03 * (2 * i - (len(sources) - 1)) if len(sources) > 1 else 1.0
        ax.errorbar(ks * dodge, acc, yerr=err, color=SOURCE_COLORS[source], linewidth=2, marker="o",
                    markersize=7, markeredgecolor="white", markeredgewidth=1.5, capsize=3, elinewidth=1,
                    label=SOURCE_LABELS[source], zorder=3)
        ends.append([ks[-1] * dodge, acc[-1]])
    if baseline is not None:
        name, value = baseline
        ax.axhline(100 * value, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        # White box: the label stays readable where an error bar crosses it.
        ax.annotate(f"{name}: {100 * value:.1f}%", (0.0, 100 * value), xycoords=("axes fraction", "data"),
                    xytext=(4, 5), textcoords="offset points", fontsize=9, color=INK_2, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    if all_k:
        ticks = sorted(all_k)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(k) for k in ticks])
        ax.minorticks_off()
        ax.set_xlim(min(ticks) / 1.25, max(ticks) * 1.6)
    _end_labels(ax, ends)
    ax.set_xlabel("Vocabulary size k (number of visual words, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    # Legend in one row above the plot area, so it can never cover data or the baseline line.
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=9,
              title=f"error bars: +/-1 {err_kind}", title_fontsize=8, labelcolor=INK, alignment="left",
              borderaxespad=0.3)
    if title:
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=42)
    return _finish(fig, path)
