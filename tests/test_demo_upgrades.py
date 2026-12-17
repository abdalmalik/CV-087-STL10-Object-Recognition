"""The demo with improved model v2: soft votes, mirror averaging and probabilities live, the top-3 cards,
the "why this class?" view and the window that switches between the two detail views."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.figure import Figure

from stl10_bovw import data as D
from stl10_bovw.demo import (DEMO_FIGSIZE, UNKNOWN, classify_images, draw_demo_grid, draw_under_the_hood, draw_why,
                             explain_prediction, load_trained_model, percent, signed, top_classes,
                             wrap_description)
from stl10_bovw.encoding import encode_images
from stl10_bovw.features import grid_positions
from stl10_bovw.pipeline import feature_stores, output_paths, run_bovw, run_name
from stl10_bovw.vocabulary import Vocabulary

from conftest import tiny_config
from test_explain import v2_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo.py"


@pytest.fixture(scope="module")
def v2(synthetic_dataset, tmp_path_factory):
    cfg = v2_config(synthetic_dataset["data_dir"], tmp_path_factory.mktemp("demo_v2"))
    run_bovw(cfg)
    return cfg


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("demo_script_v2", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_script_v2"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("demo_script_v2", None)


def _load(cfg):
    model = load_trained_model(output_paths(cfg, run_name(cfg))["model"])
    raw = D.raw_dir_for(cfg.data_dir)
    return model, D.STL10Images(raw, "test"), D.load_labels(raw, "test"), D.STL10Images(raw, "train")


def test_v2_live_prediction_equals_the_saved_evaluation(v2):
    model, test_images, test_labels, _ = _load(v2)
    assert model.mirror_test and model.has_probabilities and model.atlas is not None
    assert "soft votes (3 nearest words)" in model.upgrades() and "mirror averaging" in model.upgrades()
    rows = np.arange(len(test_labels))
    result = classify_images(model, test_images.get(rows))
    saved = pd.read_csv(output_paths(v2, run_name(v2))["predictions"])
    np.testing.assert_array_equal(result.predicted, saved["pred_full"].to_numpy())
    # The live vectors equal the training-time encoding from the feature cache, mirror images included.
    params, _, test_store, _ = feature_stores(v2, D.raw_dir_for(v2.data_dir), need_unlabeled=False)
    vocab = Vocabulary(model.centers, model.vocabulary_meta)
    kw = dict(positions=grid_positions(params), image_size=params.image_size, use_rootsift=False)
    k_dim = result.histograms.shape[1] - 4**3
    np.testing.assert_allclose(result.histograms[:, :k_dim], encode_images(test_store, rows, vocab, v2.encoding, **kw),
                               atol=1e-6)
    np.testing.assert_allclose(result.histograms_mirror[:, :k_dim],
                               encode_images(test_store, rows, vocab, v2.encoding, mirror=True, **kw), atol=1e-6)
    # Probabilities: softmax of the (mirror-averaged) scores; the order of the classes is the scores' order.
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(result.probabilities.argmax(axis=1), result.scores.argmax(axis=1))
    saved_scores = pd.read_csv(output_paths(v2, run_name(v2))["scores"])
    np.testing.assert_allclose(result.probabilities[:, 0], saved_scores[f"prob_{model.class_names[0]}"], atol=1e-5)
    top = top_classes(result, 0)
    assert len(top) == 3 and top[0][0] == result.predicted[0] and top[0][1] >= top[1][1] >= top[2][1]


def test_small_helpers():
    assert [percent(p) for p in (0.001, 0.0049, 0.5, 0.874, 0.996)] == ["<1%", "<1%", "50%", "87%", ">99%"]
    assert [signed(v) for v in (0.42, -0.18, -0.003, 0.0)] == ["+0.42", "-0.18", "0.00", "0.00"]
    text = "Unlabelled vocabulary, k = 2,000 words + SIFT every 4 px + soft votes + max pooling + colour histogram"
    wrapped = wrap_description(text, 50)
    assert all(len(line) <= 50 for line in wrapped.splitlines()) and wrapped.replace("\n", " ") == text
    assert wrap_description("short", 50) == "short"


def test_cards_and_detail_views_draw(v2, tmp_path):
    model, test_images, test_labels, train_images = _load(v2)
    idx = np.array([3, 17, 42, 99, 0, 58, 61, 7])
    images = test_images.get(idx)
    result = classify_images(model, images)
    fig = Figure(figsize=DEMO_FIGSIZE)
    axes = draw_demo_grid(fig, model, images, test_labels[idx], result, title="t", subtitle="s",
                          captions=[f"#{i}" for i in idx])
    assert len(axes) == 8
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles.count("Top 3 classes · probability") == 8
    fig.savefig(tmp_path / "cards.png")

    for true_label in (int(test_labels[idx[1]]), None):  # a test image, and a picture nobody named
        fig = Figure(figsize=DEMO_FIGSIZE)
        why = draw_why(fig, model, images[1], result, 1, what="test image #17", true_label=true_label,
                       train_images=train_images)
        assert why is not None and why.classes[0] == result.predicted[1]
        texts = " ".join(t.get_text() for t in fig.texts) + " ".join(ax.get_title(loc="left") for ax in fig.axes)
        assert "Evidence for" in texts and "Class probabilities" in texts
        assert "training patches closest to the word" in texts
        fig.savefig(tmp_path / "why.png")
    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_under_the_hood(fig, model, images[1], result, 1, what="test image #17", true_label=int(test_labels[17]))
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert any(t.startswith("3  Nearest visual word for every patch") for t in titles)  # the classic histogram
    assert any("as a probability" in t for t in titles)  # a calibrated model's scores as probabilities
    captions = " ".join(ax.get_xlabel() for ax in fig.axes)  # what the SVM gets instead of the histogram
    assert f"votes for its {model.encoding.soft_neighbors} nearest words" in captions and "strongest vote" in captions
    fig.savefig(tmp_path / "how.png")


def test_why_compares_with_the_true_class_when_wrong(v2):
    model, test_images, test_labels, _ = _load(v2)
    images = test_images.get(np.arange(len(test_labels)))
    result = classify_images(model, images)
    for row in range(len(test_labels)):
        true = int(test_labels[row])
        why = explain_prediction(model, result, row, true)
        pred = int(result.predicted[row])
        expected = true if true != pred else int(np.argsort(-result.scores[row])[1])
        assert why.classes == [pred, expected]
        assert explain_prediction(model, result, row, UNKNOWN).classes[1] == int(np.argsort(-result.scores[row])[1])
    why = explain_prediction(model, result, 0)
    for w in why.top_words():
        found = why.patches_of(w)
        assert found and found == sorted(found, reverse=True)  # this image's patches that voted for word w


@pytest.fixture()
def v2_args(v2, tmp_path, monkeypatch):
    monkeypatch.delenv("STL10_DATA_DIR", raising=False)
    monkeypatch.delenv("STL10_CACHE_DIR", raising=False)
    config = v2.to_dict()
    config.pop("resolved_paths")
    path = tmp_path / "v2.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return ["--config", str(path), "--data-dir", str(v2.data_dir), "--k", "16", "--out-dir", str(tmp_path / "png")]


def test_script_with_probabilities_saves_both_detail_views(script, v2_args, tmp_path, capsys):
    assert script.main(v2_args + ["--no-window", "--explain", "5"]) == 0
    out = capsys.readouterr().out
    assert "top 3 classes (probability)" in out and "%" in out and "class probabilities: softmax" in out
    assert "Same prediction as the saved evaluation for 1 of 1 images." in out
    png = tmp_path / "png"
    for prefix in ("why", "under_the_hood"):
        assert (png / f"{prefix}_v2_unlabeled_k16_full_linear_test5.png").exists()


def test_detail_window_switches_between_why_and_how(script, v2, monkeypatch):
    plt.switch_backend("Agg")
    model, test_images, test_labels, train_images = _load(v2)
    demo = script.Demo(model, test_images, test_labels, script.read_saved_run(model), out_dir=None,
                       train_images=train_images)
    shown: list[Figure] = []
    monkeypatch.setattr(Figure, "show", lambda fig, *args, **kwargs: shown.append(fig))
    rnd = demo.run([3, 4])
    window = script.open_explanation_window(demo, rnd, 1)
    assert window.view == "why" and len(shown) == 1
    assert any(t.get_text().startswith("Why the model says") for t in window.fig.texts)
    window.on_key(SimpleNamespace(key="h"))
    assert window.view == "how" and any(t.get_text().startswith("How the model sees") for t in window.fig.texts)
    window.fig.canvas.draw()
    window.button.ax.figure.canvas.callbacks.process(
        "button_press_event", _press(window.fig.canvas, window.button.ax))
    window.button.ax.figure.canvas.callbacks.process(
        "button_release_event", _press(window.fig.canvas, window.button.ax, "button_release_event"))
    assert window.view == "why"  # the button switches back
    plt.close("all")


def _press(canvas, ax, name="button_press_event"):
    from matplotlib.backend_bases import MouseEvent

    box = ax.get_window_extent()
    return MouseEvent(name, canvas, (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2, button=1)


def test_the_demo_prefers_the_newest_trained_improved_model(script, synthetic_dataset, tmp_path, monkeypatch):
    older = tiny_config(synthetic_dataset["data_dir"], tmp_path / "v1", tmp_path / "cache")
    older.experiment_name = "improved"
    newer = v2_config(synthetic_dataset["data_dir"], tmp_path / "v2root")
    paths = []
    for name, cfg in (("improved_v2.yaml", newer), ("improved.yaml", older)):
        d = cfg.to_dict()
        d.pop("resolved_paths")
        (tmp_path / name).write_text(yaml.safe_dump(d), encoding="utf-8")
        paths.append(tmp_path / name)
    monkeypatch.setattr(script, "IMPROVED_CONFIG_PATHS", paths)
    v2_model = output_paths(newer, run_name(newer))["model"]
    assert script.improved_model_path() == v2_model  # nothing trained: where v2 would be
    run_bovw(older)
    assert script.improved_model_path() == output_paths(older, run_name(older))["model"]  # only v1 trained
    run_bovw(newer)
    assert script.improved_model_path() == v2_model  # both trained: the newest
