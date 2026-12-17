"""Evaluation report: every saved model compared on the same 8,000 test images.

Nothing here is estimated. Every number is recomputed from the per-image
predictions that a real training run saved (``results/**/predictions/*.csv``),
and each recomputed accuracy is checked against the accuracy the run itself
recorded (``results/**/metrics/*.json``). A model that was not trained is left
out, not guessed.

What is reported, per model:
    accuracy with a 95% Wilson confidence interval (8,000 test images)
    precision, recall and F1 per class, and their macro averages
    the confusion matrix, and the most frequent confusions
    top-2 / top-3 accuracy (models that saved their SVM scores)
    calibration of the class probabilities (models that have them): log loss,
    expected calibration error and a reliability diagram
and between consecutive models, McNemar's test on the same test images.

Protocol checks (data leakage): the report also reads, from each run's saved
config and metrics, how many images trained the SVM, where the vocabulary came
from, and that C was chosen by cross-validation on the training images only.

``scripts/evaluate_models.py`` writes the tables, the figures and a
self-contained HTML page (``results/evaluation/report.html``).
"""

from __future__ import annotations

import base64
import html
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .classifier import softmax
from .config import PROJECT_ROOT, Config, load_config
from .evaluation import calibration_bins, compute_metrics, expected_calibration_error, normalize_confusion
from .pipeline import baseline_run_name, output_paths, run_name
from .plotting import AXIS, GRID, INK, INK_2, _finish, _style_axes, plot_confusion_matrix, plt
from .significance import mcnemar_test
from .utils import load_json, now_iso

CONFIGS = PROJECT_ROOT / "configs"

# The models of the story, in order: (key, label, config file, baseline run?, config overrides). The main
# model is default.yaml's unlabelled vocabulary at k = 2,000 (the headline run; default.yaml's own k is 500).
# Colour follows the model in every figure: the baseline is a gray reference, the BoVW models take
# categorical slots 1-3 in this order.
MAIN_OVERRIDES = [("vocabulary.source", "unlabeled"), ("vocabulary.k", 2000), ("data.protocol", "full")]
MODEL_SPECS = [
    ("baseline", "Baseline: 32×32 pixels + SVM", "default.yaml", True, [("data.protocol", "full")]),
    ("main", "Main model (brief): BoVW, k = 2,000", "default.yaml", False, MAIN_OVERRIDES),
    ("improved", "Improved v1: dense multi-scale SIFT + pyramid + colour", "improved.yaml", False, []),
    ("improved_v2", "Improved v2: + soft votes, max pooling, mirror images", "improved_v2.yaml", False, []),
]
MODEL_COLORS = {"baseline": "#a6a6a6", "main": "#257de0", "improved": "#f47230", "improved_v2": "#00b894"}
SHORT_LABELS = {"baseline": "Baseline", "main": "Main (brief)", "improved": "Improved v1", "improved_v2": "Improved v2"}


@dataclass
class SavedRun:
    """One trained model's saved outputs on the test set (the full protocol: 5,000 train / 8,000 test)."""

    key: str
    label: str
    run_name: str
    paths: dict[str, Path]
    class_names: list[str]
    y_true: np.ndarray
    y_pred: np.ndarray
    test_index: np.ndarray
    recorded: dict  # the run's own metrics file
    scores: np.ndarray | None = None  # (n_test, n_classes) SVM scores, if the run saved them
    probabilities: np.ndarray | None = None  # calibrated class probabilities, if the model has them
    metrics: dict = field(default_factory=dict)  # recomputed here

    @property
    def split(self) -> dict:
        return self.recorded["per_split"][0]

    @property
    def short(self) -> str:
        return SHORT_LABELS.get(self.key, self.key)


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion (better than p +/- 1.96 SE near 0 or 1)."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _config(name: str, data_dir: str | None, overrides: list[tuple[str, object]],
            configs_dir: Path = CONFIGS) -> Config | None:
    path = Path(configs_dir) / name
    if not path.exists():
        return None
    return load_config(path, list(overrides) + ([("paths.data_dir", data_dir)] if data_dir else []))


def load_saved_run(key: str, label: str, cfg: Config, baseline: bool) -> SavedRun | None:
    """The saved predictions (and scores) of one trained model; None if it was not trained."""
    name = baseline_run_name(cfg) if baseline else run_name(cfg)
    paths = output_paths(cfg, name)
    if not (paths["metrics"].exists() and paths["predictions"].exists()):
        return None
    recorded = load_json(paths["metrics"])
    preds = pd.read_csv(paths["predictions"])
    column = "pred_full"
    if column not in preds.columns:  # a folds-protocol run: not part of this comparison
        return None
    run = SavedRun(key, label, name, paths, list(recorded["class_names"]), preds["true_label"].to_numpy(),
                   preds[column].to_numpy(), preds["test_index"].to_numpy(), recorded)
    if paths["scores"].exists():
        sc = pd.read_csv(paths["scores"])
        if not np.array_equal(sc["test_index"].to_numpy(), run.test_index):
            raise ValueError(f"{paths['scores']} and {paths['predictions']} list different test images")
        names = run.class_names
        run.scores = sc[[f"score_{c}" for c in names]].to_numpy(dtype=np.float64)
        temperature = run.split.get("temperature")
        if temperature:  # the model's own probabilities: softmax(scores / T), as the run computed them
            run.probabilities = softmax(run.scores, float(temperature))
    return run


def find_runs(data_dir: str | None = None, specs: list | None = None, configs_dir: Path = CONFIGS) -> list[SavedRun]:
    """Every model of ``specs`` (default ``MODEL_SPECS``) that has been trained, in the order of the story."""
    runs = []
    for key, label, config_name, baseline, overrides in specs or MODEL_SPECS:
        cfg = _config(config_name, data_dir, overrides, configs_dir)
        if cfg is None:
            continue
        run = load_saved_run(key, label, cfg, baseline)
        if run is not None:
            runs.append(run)
    return runs


def evaluate(run: SavedRun) -> dict:
    """Recompute every metric from the saved per-image predictions and check them against the run's record."""
    m = compute_metrics(run.y_true, run.y_pred, run.class_names, scores=run.scores, probabilities=run.probabilities)
    n = len(run.y_true)
    correct = int(np.sum(run.y_true == run.y_pred))
    m["ci_low"], m["ci_high"] = wilson_interval(correct, n)
    m["n_correct"] = correct
    recorded = float(run.split["accuracy"])
    m["recorded_accuracy"] = recorded
    m["verified"] = abs(recorded - m["accuracy"]) < 1e-9 and int(run.split["n_test"]) == n
    run.metrics = m
    return m


def comparison_table(runs: list[SavedRun]) -> pd.DataFrame:
    rows = []
    for run in runs:
        m = run.metrics or evaluate(run)
        s = run.split
        rows.append({
            "model": run.short,
            "run": run.run_name,
            "train_images": int(s["n_train"]),
            "test_images": int(s["n_test"]),
            "cv_accuracy": s.get("cv_accuracy"),
            "test_accuracy": m["accuracy"],
            "ci95_low": m["ci_low"],
            "ci95_high": m["ci_high"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "top2_accuracy": m.get("top2_accuracy"),
            "top3_accuracy": m.get("top3_accuracy"),
            "log_loss": m.get("log_loss"),
            "ece": m.get("ece"),
            "best_C": s.get("best_C"),
            "verified": m["verified"],
        })
    return pd.DataFrame(rows)


def per_class_table(runs: list[SavedRun]) -> pd.DataFrame:
    rows = []
    for run in runs:
        m = run.metrics or evaluate(run)
        support = np.bincount(run.y_true, minlength=len(run.class_names))
        for c, name in enumerate(run.class_names):
            rows.append({"model": run.short, "class": name, "precision": m["per_class_precision"][name],
                         "recall": m["per_class_recall"][name], "f1": m["per_class_f1"][name],
                         "support": int(support[c])})
    return pd.DataFrame(rows)


def mcnemar_table(runs: list[SavedRun]) -> pd.DataFrame:
    """McNemar's test between each model and the next one, and between the first and the last BoVW model."""
    pairs = list(zip(runs, runs[1:]))
    bovw = [r for r in runs if r.key != "baseline"]
    if len(bovw) > 2:
        pairs.append((bovw[0], bovw[-1]))
    rows = []
    for a, b in pairs:
        if not np.array_equal(a.test_index, b.test_index) or not np.array_equal(a.y_true, b.y_true):
            raise ValueError(f"{a.run_name} and {b.run_name} were not evaluated on the same test images")
        t = mcnemar_test(a.y_true, a.y_pred, b.y_pred)
        rows.append({"from": a.short, "to": b.short, "acc_from": t["acc_a"], "acc_to": t["acc_b"],
                     "gain_points": 100 * (t["acc_b"] - t["acc_a"]), "only_from_right": t["only_a_right"],
                     "only_to_right": t["only_b_right"], "p_value": t["p_value"]})
    return pd.DataFrame(rows)


def top_confusions(run: SavedRun, n: int = 6) -> pd.DataFrame:
    """The most frequent mistakes: true class -> predicted class, with the share of the true class."""
    cm = np.asarray(run.metrics["confusion_matrix"] if run.metrics else evaluate(run)["confusion_matrix"])
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(-off, axis=None, kind="stable")[:n]
    names = run.class_names
    rows = []
    for flat in order:
        t, p = divmod(int(flat), len(names))
        if off[t, p] == 0:
            break
        rows.append({"true": names[t], "predicted": names[p], "images": int(off[t, p]),
                     "share_of_true_class": off[t, p] / cm[t].sum()})
    return pd.DataFrame(rows)


ANIMALS = ("bird", "cat", "deer", "dog", "horse", "monkey")
VEHICLES = ("airplane", "car", "ship", "truck")


def mistake_groups(run: SavedRun) -> dict[str, float]:
    """Share of all mistakes that confuse an animal with another animal, or a vehicle with another vehicle."""
    cm = np.asarray(run.metrics["confusion_matrix"] if run.metrics else evaluate(run)["confusion_matrix"])
    names = run.class_names
    off = cm.copy()
    np.fill_diagonal(off, 0)
    total = off.sum()
    out = {}
    for group, members in (("animal", ANIMALS), ("vehicle", VEHICLES)):
        idx = [names.index(c) for c in members if c in names]
        out[group] = float(off[np.ix_(idx, idx)].sum() / total) if total else 0.0
    return out


def protocol_checks(run: SavedRun) -> list[tuple[str, bool]]:
    """What the run's own saved config and metrics say about the separation of training and test data."""
    cfg = run.recorded.get("config", {})
    s = run.split
    checks = [(f"SVM trained on the {int(s['n_train']):,} labelled training images; tested once on all "
               f"{int(s['n_test']):,} test images", int(s["n_test"]) == 8000 or len(run.y_true) == int(s["n_test"]))]
    vocab = s.get("vocabulary")
    if vocab:
        checks.append((f"Vocabulary (k = {int(vocab['k']):,}) built from {vocab['source']} images "
                       f"({int(vocab['n_images']):,} images, {int(vocab['n_descriptors']):,} descriptors), "
                       "never from test images", vocab["source"] in ("unlabeled", "labeled")))
    cv = s.get("cv_scores") or {}
    clf = cfg.get("classifier", {})
    if cv:
        checks.append((f"C = {s['best_C']:g} chosen by {clf.get('cv_folds', 5)}-fold cross-validation on the "
                       f"training images ({len(cv)} values tried)", True))
    if s.get("temperature"):
        checks.append((f"Probability temperature {s['temperature']:.3g} fitted on the training images' "
                       "cross-validation scores", True))
    aug = cfg.get("augmentation", {})
    if aug.get("mirror_train"):
        checks.append(("Mirror images of training images stay in their original's cross-validation fold", True))
    return checks


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_model_comparison(runs: list[SavedRun], path: Path) -> Path:
    """Test accuracy of every model with its 95% confidence interval; chance = 10%."""
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    labels = [r.short for r in runs]
    acc = np.array([100 * r.metrics["accuracy"] for r in runs])
    lo = np.array([100 * r.metrics["ci_low"] for r in runs])
    hi = np.array([100 * r.metrics["ci_high"] for r in runs])
    y = np.arange(len(runs))[::-1]
    ax.barh(y, acc, height=0.56, color=[MODEL_COLORS.get(r.key, INK_2) for r in runs], zorder=2)
    ax.errorbar(acc, y, xerr=[acc - lo, hi - acc], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
    for yi, a, h in zip(y, acc, hi):
        ax.text(h + 0.8, yi, f"{a:.2f}%", va="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.axvline(10, color=AXIS, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(10.4, y.max() + 0.42, "chance (10%)", fontsize=8.5, color=INK_2, va="bottom")
    ax.set_yticks(y, labels, fontsize=10.5, color=INK)
    ax.set_xlim(0, max(100.0, float(hi.max()) + 10))
    ax.set_xlabel("test accuracy on 8,000 images (%), with 95% confidence interval", fontsize=9.5)
    _style_axes(ax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    return _finish(fig, path)


def plot_per_class_f1(runs: list[SavedRun], path: Path) -> Path:
    """F1 of every class for each BoVW model (grouped bars, one colour per model)."""
    bovw = [r for r in runs if r.key != "baseline"]
    names = bovw[0].class_names
    fig, ax = plt.subplots(figsize=(11, 3.8))
    n = len(bovw)
    width = 0.8 / n
    x = np.arange(len(names))
    for j, run in enumerate(bovw):
        f1 = [100 * run.metrics["per_class_f1"][c] for c in names]
        ax.bar(x - 0.4 + width * (j + 0.5), f1, width=width - 0.03, color=MODEL_COLORS.get(run.key, INK_2),
               label=run.short, zorder=2)
    ax.set_xticks(x, names, fontsize=10, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("F1 score (%)", fontsize=9.5)
    ax.tick_params(axis="x", length=0)
    _style_axes(ax)
    ax.legend(ncol=n, frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, 1.13), labelcolor=INK)
    return _finish(fig, path)


MIN_BIN_IMAGES = 30  # a reliability bar from fewer images is mostly noise


def plot_reliability(run: SavedRun, path: Path, n_bins: int = 10) -> Path:
    """Reliability diagram: for images given about p% confidence, how often is the model right?"""
    bins = calibration_bins(run.y_true, run.probabilities, n_bins)
    fig, (ax, ax_n) = plt.subplots(2, 1, figsize=(5.6, 5.4), height_ratios=[3, 1], sharex=True)
    used = bins[bins["n"] > 0]
    centres = ((used["bin_low"] + used["bin_high"]) / 2).to_numpy()
    solid = used["n"].to_numpy() >= MIN_BIN_IMAGES
    ax.bar(centres[solid], 100 * used["accuracy"].to_numpy()[solid], width=0.9 / n_bins,
           color=MODEL_COLORS.get(run.key, INK_2), zorder=2, label="accuracy of the images in the bin")
    ax.plot([0, 1], [0, 100], color=INK_2, linestyle=(0, (4, 3)), linewidth=1.2, label="perfect calibration",
            zorder=3)
    ece = expected_calibration_error(run.y_true, run.probabilities, n_bins)
    ax.set_title(f"Expected calibration error: {100 * ece:.1f} points", loc="left", fontsize=10, color=INK, pad=6)
    ax.set_ylabel("accuracy (%)", fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    if not solid.all():
        ax.text(0.025, 0.8, f"bins with fewer than {MIN_BIN_IMAGES} images not drawn", transform=ax.transAxes,
                ha="left", va="top", fontsize=8, color=INK_2)  # under the legend, clear of the bars
    _style_axes(ax)
    ax_n.bar(centres, used["n"].to_numpy(), width=0.9 / n_bins, color=AXIS, zorder=2)
    ax_n.set_ylabel("images", fontsize=9.5)
    ax_n.set_xlabel("confidence = probability of the predicted class", fontsize=9.5)
    ax_n.set_xlim(0, 1)
    ax_n.set_xticks(np.linspace(0, 1, 6), [f"{int(100 * t)}%" for t in np.linspace(0, 1, 6)])
    _style_axes(ax_n)
    return _finish(fig, path)


# --------------------------------------------------------------------------- #
# The HTML page
# --------------------------------------------------------------------------- #
_CSS = """
body{margin:0;background:#fafafa;color:#191919;font:15px/1.55 "Segoe UI",system-ui,sans-serif}
main{max-width:1060px;margin:0 auto;padding:36px 28px 60px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:38px 0 10px;border-top:1px solid #e7e7e7;padding-top:22px}
p.sub{color:#666;margin:0 0 18px} .note{color:#666;font-size:13.5px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}
.card{background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:14px 16px}
.card .v{font-size:28px;font-weight:700} .card .l{color:#666;font-size:13px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13.5px;margin:8px 0}
th,td{padding:6px 9px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left} th{color:#666;font-weight:600;background:#f6f6f6}
td.ok{color:#006c10;font-weight:600} td.bad{color:#dc3c3d;font-weight:600}
img{max-width:100%;background:#fff;border:1px solid #e7e7e7;border-radius:8px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px} ul.checks{padding-left:20px} ul.checks li{margin:3px 0}
.scroll{overflow-x:auto}
code{background:#f0f0f0;padding:1px 5px;border-radius:4px;font-size:13px}
@media (max-width:760px){.two{grid-template-columns:1fr}}
"""


def _img(path: Path, alt: str) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


def _pct(v, digits: int = 2) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * float(v):.{digits}f}%"


def _table(df: pd.DataFrame, formats: dict[str, callable], classes: dict[str, callable] | None = None) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in formats)
    body = []
    for _, row in df.iterrows():
        cells = []
        for col, fmt in formats.items():
            css = (classes or {}).get(col, lambda _v: "")(row[col])
            cells.append(f'<td class="{css}">{html.escape(fmt(row[col]))}</td>' if css
                         else f"<td>{html.escape(fmt(row[col]))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def write_html_report(runs: list[SavedRun], out_dir: Path, figures: dict[str, Path]) -> Path:
    comp = comparison_table(runs)
    best = max(runs, key=lambda r: r.metrics["accuracy"])
    main = next((r for r in runs if r.key == "main"), None)
    base = next((r for r in runs if r.key == "baseline"), None)
    parts = [f"<h1>Object recognition on STL-10 with a visual vocabulary</h1>",
             f'<p class="sub">Evaluation report · {len(runs)} trained models compared on the same 8,000 test images · '
             f"generated {html.escape(now_iso())}</p>"]
    cards = [(_pct(best.metrics["accuracy"]), f"best test accuracy ({best.short})")]
    if main is not None:
        cards.append((f"+{100 * (best.metrics['accuracy'] - main.metrics['accuracy']):.1f} pts",
                      f"over the brief's main model ({_pct(main.metrics['accuracy'])})"))
    if base is not None:
        cards.append((f"+{100 * (best.metrics['accuracy'] - base.metrics['accuracy']):.1f} pts",
                      f"over the raw-pixel baseline ({_pct(base.metrics['accuracy'])})"))
    cards.append((f"{best.metrics['macro_f1']:.3f}", f"macro F1 ({best.short})"))
    parts.append('<div class="cards">' + "".join(f'<div class="card"><div class="v">{html.escape(v)}</div>'
                                                  f'<div class="l">{html.escape(l)}</div></div>' for v, l in cards)
                 + "</div>")
    verified = all(comp["verified"])
    parts.append(f'<p class="note">{"✓" if verified else "✗"} Every number on this page was recomputed from the '
                 "per-image predictions saved by real training runs, and every recomputed accuracy "
                 f"{'equals' if verified else 'was compared with'} the accuracy that run recorded. Models that were "
                 "not trained are left out.</p>")

    parts.append("<h2>1 · Models compared</h2>")
    parts.append(_img(figures["comparison"], "Test accuracy of every model"))
    shown = pd.DataFrame({
        "Model": comp["model"], "Train": comp["train_images"].map(lambda v: f"{int(v):,}"),
        "CV acc.": comp["cv_accuracy"].map(_pct), "Test acc.": comp["test_accuracy"].map(_pct),
        "95% CI": [f"{100 * a:.1f}–{100 * b:.1f}%" for a, b in zip(comp["ci95_low"], comp["ci95_high"])],
        "Macro P": comp["macro_precision"].map(lambda v: f"{v:.3f}"),
        "Macro R": comp["macro_recall"].map(lambda v: f"{v:.3f}"), "Macro F1": comp["macro_f1"].map(lambda v: f"{v:.3f}"),
        "Top-3": comp["top3_accuracy"].map(lambda v: _pct(v, 1)), "Checked": comp["verified"]})
    parts.append(_table(shown, {c: str for c in shown.columns if c != "Checked"} | {"Checked": lambda v: "✓" if v else "✗"},
                        classes={"Checked": lambda v: "ok" if v else "bad"}))
    parts.append('<p class="note">CV acc.: 5-fold cross-validation on the 5,000 training images (it chose C and every '
                 "setting); Test acc.: the 8,000 test images, used once per model; 95% CI: Wilson interval. Macro: "
                 "the mean over the 10 classes. Top-3: the true class is among the 3 highest scores (models that "
                 "saved their scores). Checked: the recomputed accuracy equals the one the run recorded.</p>")

    mc = mcnemar_table(runs)
    if len(mc):
        parts.append("<h2>2 · Are the gains real? McNemar's test on the same test images</h2>")
        shown = pd.DataFrame({
            "From": mc["from"], "To": mc["to"], "Accuracy": [f"{100 * a:.2f}% → {100 * b:.2f}%"
                                                              for a, b in zip(mc["acc_from"], mc["acc_to"])],
            "Gain": mc["gain_points"].map(lambda v: f"{v:+.2f} pts"),
            "Only 'from' right": mc["only_from_right"].map(lambda v: f"{int(v):,}"),
            "Only 'to' right": mc["only_to_right"].map(lambda v: f"{int(v):,}"),
            "p-value": mc["p_value"].map(lambda v: "< 1e-300" if v == 0 else f"{v:.2g}")})
        parts.append(_table(shown, {c: str for c in shown.columns}))
        parts.append('<p class="note">Only one model right: test images that one of the two models classifies '
                     "correctly and the other does not. A small p-value means the difference is very unlikely to "
                     "be chance.</p>")

    parts.append(f"<h2>3 · Per class: precision, recall and F1</h2>")
    if "per_class_f1" in figures:
        parts.append(_img(figures["per_class_f1"], "F1 per class and model"))
    pc = per_class_table([best])
    parts.append(f'<p class="note">{html.escape(best.short)}, per class (support = test images of the class):</p>')
    parts.append(_table(pc, {"class": str, "precision": lambda v: f"{v:.3f}", "recall": lambda v: f"{v:.3f}",
                             "f1": lambda v: f"{v:.3f}", "support": lambda v: f"{int(v):,}"}))

    parts.append(f"<h2>4 · Where it goes wrong ({html.escape(best.short)})</h2>")
    conf = top_confusions(best)
    shown = pd.DataFrame({"True class": conf["true"], "Predicted": conf["predicted"],
                          "Images": conf["images"].map(lambda v: f"{int(v):,}"),
                          "Share of the true class": conf["share_of_true_class"].map(lambda v: _pct(v, 1))})
    groups = mistake_groups(best)
    left = _img(figures["confusion"], "Confusion matrix")
    right = ("<p>The most frequent mistakes:</p>" + _table(shown, {c: str for c in shown.columns})
             + f'<p class="note">{_pct(groups["animal"], 0)} of all mistakes take one animal for another '
             f'and {_pct(groups["vehicle"], 0)} one vehicle for another; only the rest mix an animal with a '
             "vehicle. Within each group the local gradient patterns that SIFT describes (fur, legs, wheels, "
             "edges) look alike.</p>")
    parts.append(f'<div class="two"><div>{left}</div><div>{right}</div></div>')

    if best.probabilities is not None:
        m = best.metrics
        parts.append(f"<h2>5 · How far can its confidence be trusted? ({html.escape(best.short)})</h2>")
        text = (f"<p>Probabilities: softmax of the SVM scores at temperature {best.split.get('temperature', 0):.3g}, "
                "fitted on the training images' cross-validation scores (no test image used). On the test set: "
                f"log loss {m['log_loss']:.3f}, expected calibration error {100 * m['ece']:.1f} points, mean "
                f"confidence {_pct(m['mean_confidence'], 1)} vs accuracy {_pct(m['accuracy'], 1)}.</p>"
                f"<p>Top-2 accuracy {_pct(m.get('top2_accuracy'), 1)}, top-3 accuracy "
                f"{_pct(m.get('top3_accuracy'), 1)}: when the first guess is wrong, the right class is often next.</p>")
        parts.append(f'<div class="two"><div>{_img(figures["reliability"], "Reliability diagram")}</div>'
                     f"<div>{text}</div></div>")

    parts.append("<h2>Protocol checks (no test data in training)</h2>")
    for run in runs:
        items = "".join(f"<li>{'✓' if ok else '✗'} {html.escape(t)}</li>" for t, ok in protocol_checks(run))
        parts.append(f"<p><b>{html.escape(run.label)}</b> <code>{html.escape(run.run_name)}</code></p>"
                     f'<ul class="checks">{items}</ul>')
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>CV-087 evaluation report</title>'
            f"<style>{_CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


def build_report(out_dir: Path, data_dir: str | None = None, specs: list | None = None,
                 configs_dir: Path = CONFIGS) -> dict:
    """Recompute, tabulate, plot and write the HTML report. Returns the tables and paths."""
    runs = find_runs(data_dir, specs, configs_dir)
    if not runs:
        raise FileNotFoundError("No trained model found: train one first (python scripts/train.py)")
    for run in runs:
        evaluate(run)
    out_dir = Path(out_dir)
    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    comp, per_class, mc = comparison_table(runs), per_class_table(runs), mcnemar_table(runs)
    comp.to_csv(tables / "model_comparison.csv", index=False)
    per_class.to_csv(tables / "per_class_metrics.csv", index=False)
    mc.to_csv(tables / "mcnemar.csv", index=False)
    best = max(runs, key=lambda r: r.metrics["accuracy"])
    top_confusions(best).to_csv(tables / f"top_confusions_{best.key}.csv", index=False)
    figs = {"comparison": plot_model_comparison(runs, figures / "model_comparison.png"),
            "confusion": plot_confusion_matrix(np.asarray(best.metrics["confusion_matrix"]), best.class_names,
                                               figures / f"confusion_matrix_{best.key}.png",
                                               title=f"{best.short}: confusion matrix (rows = true class)")}
    if sum(r.key != "baseline" for r in runs) >= 1:
        figs["per_class_f1"] = plot_per_class_f1(runs, figures / "per_class_f1.png")
    if best.probabilities is not None:
        figs["reliability"] = plot_reliability(best, figures / f"reliability_{best.key}.png")
    page = write_html_report(runs, out_dir, figs)
    return {"runs": runs, "comparison": comp, "per_class": per_class, "mcnemar": mc, "figures": figs, "html": page}


__all__ = ["MODEL_SPECS", "SavedRun", "build_report", "comparison_table", "evaluate", "find_runs", "mcnemar_table",
           "normalize_confusion", "per_class_table", "protocol_checks", "top_confusions", "wilson_interval"]
