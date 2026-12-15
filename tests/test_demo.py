"""Live demo (Step 7): a saved model must classify raw test images exactly as the evaluation did."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure

from stl10_bovw import data as D
from stl10_bovw.demo import (DEMO_FIGSIZE, classify_images, draw_demo_grid, draw_under_the_hood, grid_shape,
                             load_trained_model, rank_of)
from stl10_bovw.encoding import encode_images
from stl10_bovw.features import grid_positions
from stl10_bovw.pipeline import feature_stores, output_paths, run_bovw, run_name
from stl10_bovw.vocabulary import Vocabulary

from conftest import tiny_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo.py"


@pytest.fixture(scope="module")
def trained(synthetic_dataset, tmp_path_factory):
    """A small unlabelled-vocabulary model (k = 16) trained and saved like a real run."""
    root = tmp_path_factory.mktemp("demo")
    cfg = tiny_config(synthetic_dataset["data_dir"], root / "results", root / "cache")
    run_bovw(cfg)
    return cfg


@pytest.fixture(scope="module")
def script():
    """scripts/demo.py as a module (registered in sys.modules, which its dataclasses need)."""
    spec = importlib.util.spec_from_file_location("demo_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_script"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("demo_script", None)


def _model_and_test_set(cfg):
    model = load_trained_model(output_paths(cfg, run_name(cfg))["model"])
    raw = D.raw_dir_for(cfg.data_dir)
    return model, D.STL10Images(raw, "test"), D.load_labels(raw, "test")


def test_live_prediction_equals_the_saved_evaluation(trained):
    model, test_images, test_labels = _model_and_test_set(trained)
    assert (model.k, model.source, model.split, model.kernel) == (16, "unlabeled", "full", "linear")
    rows = np.arange(len(test_labels))
    result = classify_images(model, test_images.get(rows))

    # The histograms computed live from the pixels equal those built from the training-time feature cache...
    params, _, test_store, _ = feature_stores(trained, D.raw_dir_for(trained.data_dir), need_unlabeled=False)
    cached = encode_images(test_store, rows, Vocabulary(model.centers, {}), trained.encoding,
                           positions=grid_positions(params), image_size=params.image_size, use_rootsift=False)
    np.testing.assert_array_equal(result.histograms, cached)
    # ...so every prediction equals the one saved by the evaluation run.
    saved = pd.read_csv(output_paths(trained, run_name(trained))["predictions"])
    np.testing.assert_array_equal(result.predicted, saved["pred_full"].to_numpy())
    # The prediction is the class with the highest SVM score (one-vs-rest).
    np.testing.assert_array_equal(result.predicted, result.scores.argmax(axis=1))
    assert result.words.shape == (len(rows), 121) and result.descriptors.shape == (len(rows), 121, 128)


def test_a_baseline_model_is_refused(tmp_path):
    path = tmp_path / "baseline.joblib"
    joblib.dump({"models": [{"split": "full", "classifier": None}], "config": {}, "class_names": []}, path)
    with pytest.raises(ValueError, match="not a BoVW model"):
        load_trained_model(path)


def test_an_unknown_split_is_refused(trained):
    with pytest.raises(ValueError, match="no split 'fold3'"):
        load_trained_model(output_paths(trained, run_name(trained))["model"], split="fold3")


def test_grid_shape_keeps_rows_even():
    assert [grid_shape(n) for n in (1, 5, 6, 7, 8, 10)] == [(1, 1), (1, 5), (2, 3), (2, 4), (2, 4), (2, 5)]
    for n in range(1, 11):
        rows, cols = grid_shape(n)
        assert cols <= 5 and rows * cols >= n > (rows - 1) * cols


def test_rank_of():
    scores = np.array([0.1, 0.5, -0.2])
    assert [rank_of(scores, c) for c in range(3)] == [2, 1, 3]


def test_figures_draw(trained, tmp_path):
    model, test_images, test_labels = _model_and_test_set(trained)
    indices = np.array([3, 17, 42, 99, 0, 58, 61, 7])
    images = test_images.get(indices)
    result = classify_images(model, images)

    fig = Figure(figsize=DEMO_FIGSIZE)
    image_axes = draw_demo_grid(fig, model, images, indices, test_labels[indices], result, subtitle="test")
    assert len(image_axes) == len(indices)
    n_correct = int(np.sum(result.predicted == test_labels[indices]))
    assert f"{n_correct} of {len(indices)} correct" in [t.get_text() for t in fig.texts]
    fig.savefig(tmp_path / "grid.png")

    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_under_the_hood(fig, model, images[1], result, 1, index=17, true_label=int(test_labels[17]))
    fig.savefig(tmp_path / "under_the_hood.png")
    assert (tmp_path / "grid.png").stat().st_size > 0 and (tmp_path / "under_the_hood.png").stat().st_size > 0


# --------------------------------------------------------------------------- #
# scripts/demo.py
# --------------------------------------------------------------------------- #
@pytest.fixture()
def demo_args(trained, tmp_path, monkeypatch):
    """Command-line arguments that point the script at the synthetic data and the small model."""
    monkeypatch.delenv("STL10_DATA_DIR", raising=False)
    monkeypatch.delenv("STL10_CACHE_DIR", raising=False)
    config = trained.to_dict()
    config.pop("resolved_paths")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return ["--config", str(path), "--data-dir", str(trained.data_dir), "--k", "16", "--out-dir",
            str(tmp_path / "png")]


def test_script_saves_the_demo_figure(script, demo_args, tmp_path, capsys):
    assert script.main(demo_args + ["--no-window", "--n", "4", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "4 random test images (seed 3" in out
    assert "Same prediction as the saved evaluation for 4 of 4 images." in out
    assert (tmp_path / "png" / "demo_test_unlabeled_k16_full_linear_seed3.png").exists()


def test_script_explains_one_image(script, demo_args, tmp_path):
    assert script.main(demo_args + ["--no-window", "--explain", "5"]) == 0
    assert (tmp_path / "png" / "under_the_hood_test_unlabeled_k16_full_linear_test5.png").exists()


def test_script_reports_problems_clearly(script, demo_args, capsys):
    assert script.main(demo_args[:-2] + ["--no-window", "--k", "999"]) == 1
    err = capsys.readouterr().err
    assert "No saved model" in err and "test_unlabeled_k16_full_linear.joblib" in err  # lists what is there
    assert script.main(demo_args + ["--no-window", "--indices", "3", "100"]) == 1
    assert "numbered 0 to 99" in capsys.readouterr().err


def test_score_digits(script):
    assert [script.score_digits(np.array(v)) for v in ([0.6, -0.2], [0.05, 0.01], [0.004], [2.5], [0.0])] == [
        3, 4, 5, 2, 2]


def test_ordinal(script):
    assert [script.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st", "111th"]


def test_window_controls(script, trained, monkeypatch):
    """The window's handlers, driven with synthetic mouse and key events (Agg: no real window)."""
    plt.switch_backend("Agg")
    model, test_images, test_labels = _model_and_test_set(trained)
    demo = script.Demo(model, test_images, test_labels, script.read_saved_run(trained, model), out_dir=None)
    seeds = iter([11, 12])
    monkeypatch.setattr(script, "fresh_seed", lambda: next(seeds))
    window = script.DemoWindow(demo, n=4)
    window.show(demo.run(demo.random_indices(4, 10), 10))
    canvas = window.fig.canvas
    canvas.draw()  # final axes positions

    def centre(ax):
        box = ax.get_window_extent()
        return (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2

    window.on_key(SimpleNamespace(key="n"))  # N: a new random draw
    assert window.rnd.seed == 11 and len(window.image_axes) == 4

    canvas.draw()
    for name in ("button_press_event", "button_release_event"):  # click the button
        canvas.callbacks.process(name, MouseEvent(name, canvas, *centre(window.button.ax), button=1))
    assert window.rnd.seed == 12

    canvas.draw()
    with pytest.warns(UserWarning, match="non-interactive"):  # Agg cannot show the new window
        canvas.callbacks.process("button_press_event",
                                 MouseEvent("button_press_event", canvas, *centre(window.image_axes[2]), button=1))
    assert len(plt.get_fignums()) == 2  # the under-the-hood window opened
    plt.close("all")
