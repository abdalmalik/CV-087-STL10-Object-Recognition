"""Live demo (Step 7): a saved model must classify raw test images exactly as the evaluation did,
and your own pictures exactly like test images."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure

from stl10_bovw import data as D
from stl10_bovw.demo import (DEMO_FIGSIZE, UNKNOWN, ImageFileError, class_from_filename, classify_images,
                             display_name, draw_demo_grid, draw_under_the_hood, grid_shape, load_trained_model,
                             load_user_image, rank_of, read_image_file)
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


def _save_picture(path: Path, image: np.ndarray) -> Path:
    """Save an RGB(A) or gray array as an image editor would. tofile also works with Arabic folder names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3:  # OpenCV writes B, G, R(, A)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR if image.shape[2] == 3 else cv2.COLOR_RGBA2BGRA)
    ok, data = cv2.imencode(path.suffix, image)
    assert ok
    data.tofile(path)
    return path


def _centre(ax):
    box = ax.get_window_extent()
    return (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2


def _click(canvas, ax):
    for name in ("button_press_event", "button_release_event"):
        canvas.callbacks.process(name, MouseEvent(name, canvas, *_centre(ax), button=1))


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
    image_axes = draw_demo_grid(fig, model, images, test_labels[indices], result, title="test", subtitle="test",
                                captions=[f"#{i}" for i in indices])
    assert len(image_axes) == len(indices)
    n_correct = int(np.sum(result.predicted == test_labels[indices]))
    assert f"{n_correct} of {len(indices)} correct" in [t.get_text() for t in fig.texts]
    fig.savefig(tmp_path / "grid.png")

    # Pictures whose true class nobody gave: neutral cards, and no score in the header.
    fig = Figure(figsize=DEMO_FIGSIZE)
    image_axes = draw_demo_grid(fig, model, images, np.full(len(indices), UNKNOWN), result, title="test",
                                subtitle="test", captions=["a_very_long_file_name_from_a_phone"] * len(indices),
                                captions_below=True)
    assert {ax.get_title() for ax in image_axes} == {"? True class not given"}
    assert not any("correct" in t.get_text() for t in fig.texts)
    fig.savefig(tmp_path / "grid_unknown.png")

    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_under_the_hood(fig, model, images[1], result, 1, what="test image #17", true_label=int(test_labels[17]))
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
    demo = script.Demo(model, test_images, test_labels, script.read_saved_run(model), out_dir=None)
    seeds = iter([11, 12])
    monkeypatch.setattr(script, "fresh_seed", lambda: next(seeds))
    window = script.DemoWindow(demo, n=4)
    window.show(demo.run(demo.random_indices(4, 10), 10))
    canvas = window.fig.canvas
    canvas.draw()  # final axes positions

    window.on_key(SimpleNamespace(key="n"))  # N: a new random draw
    assert window.rnd.seed == 11 and len(window.image_axes) == 4

    canvas.draw()
    _click(canvas, window.buttons[1].ax)  # the "New random images" button
    assert window.rnd.seed == 12

    canvas.draw()
    # Record fig.show() instead of relying on Agg's "non-interactive" warning: matplotlib skips that
    # warning on Linux without a display (e.g. the GitHub Actions runner), so it is platform-dependent.
    shown: list[Figure] = []
    monkeypatch.setattr(Figure, "show", lambda fig, *args, **kwargs: shown.append(fig))
    canvas.callbacks.process("button_press_event",
                             MouseEvent("button_press_event", canvas, *_centre(window.image_axes[2]), button=1))
    assert len(plt.get_fignums()) == 2 and len(shown) == 1  # the under-the-hood window opened and was shown
    plt.close("all")


# --------------------------------------------------------------------------- #
# Your own pictures
# --------------------------------------------------------------------------- #
def test_a_saved_test_image_is_classified_exactly_like_the_test_image(trained, tmp_path):
    """A lossless 96 x 96 copy of a test image, even in a folder with an Arabic name, gets the same pixels,
    histogram and prediction as the test image itself: pictures take exactly the test images' path."""
    model, test_images, _ = _model_and_test_set(trained)
    rows = np.array([3, 17, 42])
    originals = test_images.get(rows)
    paths = [_save_picture(tmp_path / "صور الاختبار" / f"test_{r}.png", img) for r, img in zip(rows, originals)]
    pictures = [load_user_image(p, model.params.image_size) for p in paths]
    images = np.stack([p.image for p in pictures])
    np.testing.assert_array_equal(images, originals)
    assert all(p.original_size == (96, 96) for p in pictures)
    from_files, live = classify_images(model, images), classify_images(model, originals)
    np.testing.assert_array_equal(from_files.histograms, live.histograms)
    np.testing.assert_array_equal(from_files.predicted, live.predicted)


def test_a_large_wide_picture_is_cut_to_its_centre_and_shrunk(trained, tmp_path):
    model, test_images, _ = _model_and_test_set(trained)
    original = test_images.get(np.array([5]))[0]
    big = original.repeat(2, axis=0).repeat(2, axis=1)  # 192 x 192: every pixel doubled
    band = np.zeros((192, 48, 3), np.uint8)
    band[..., 0] = 255  # red bands left and right, which the centre square leaves out
    picture = load_user_image(_save_picture(tmp_path / "wide.png", np.concatenate([band, big, band], axis=1)),
                              model.params.image_size)
    assert picture.original_size == (288, 192)  # width x height of the file
    # The centre square is the doubled image, and INTER_AREA averages every 2 x 2 block back to one pixel.
    np.testing.assert_array_equal(picture.image, original)


def test_gray_and_transparent_pictures_become_rgb(tmp_path):
    rgb = read_image_file(_save_picture(tmp_path / "gray.png", np.full((50, 40), 90, np.uint8)))
    assert rgb.shape == (50, 40, 3) and (rgb == 90).all()

    rgba = np.zeros((20, 30, 4), np.uint8)
    rgba[:, :15, 2] = 200  # left half: opaque blue
    rgba[:, :15, 3] = 255  # right half: transparent, and its hidden colour is black
    rgb = read_image_file(_save_picture(tmp_path / "logo.png", rgba))
    assert (rgb[:, :15] == [0, 0, 200]).all()  # R, G, B order, like STL-10
    assert (rgb[:, 15:] == 255).all()  # transparent became white, not black


def test_unusable_files_are_reported_by_name(tmp_path):
    (tmp_path / "notes.jpg").write_text("not a picture")
    with pytest.raises(ImageFileError, match="notes.jpg: OpenCV cannot read"):
        load_user_image(tmp_path / "notes.jpg")
    with pytest.raises(ImageFileError, match="missing.png: cannot open"):
        load_user_image(tmp_path / "missing.png")


def test_true_class_from_the_file_name():
    names = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
    cases = {"cat.jpg": "cat", "Cat_2.png": "cat", "my dog (3).jpeg": "dog", "Ship-3.webp": "ship",
             "car3.jpg": "car", "IMG_2034.jpg": None, "cats.jpg": None, "category.png": None,
             "cat_and_dog.jpg": None, "قطة.jpg": None}
    for name, expected in cases.items():
        assert class_from_filename(Path(name), names) == (UNKNOWN if expected is None else names.index(expected)), name


def test_display_name():
    assert display_name(Path("photos/cat_1.jpg"), 1) == "cat_1"
    assert display_name(Path("photos/قطة.jpg"), 3) == "image 3"  # matplotlib cannot draw Arabic text correctly


def test_script_classifies_your_own_pictures(script, demo_args, trained, tmp_path, capsys):
    model, test_images, test_labels = _model_and_test_set(trained)
    folder = tmp_path / "pictures"
    named = f"{model.class_names[int(test_labels[3])]}_1"
    _save_picture(folder / f"{named}.png", test_images.get(np.array([3]))[0])
    _save_picture(folder / "IMG_0001.jpg", test_images.get(np.array([17]))[0])
    (folder / "notes.txt").write_text("not a picture")  # a folder only contributes its pictures
    assert script.main(demo_args + ["--no-window", "--images", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "2 of your own pictures" in out and "no class in the file name" in out
    assert "of 1 (the pictures named after their class)" in out
    png = tmp_path / "png"
    assert (png / "demo_test_unlabeled_k16_full_linear_your_pictures.png").exists()
    for stem in (named, "IMG_0001"):  # without a window, every picture's "under the hood" view is saved too
        assert (png / f"under_the_hood_test_unlabeled_k16_full_linear_picture-{stem}.png").exists()


def test_script_reports_unusable_pictures(script, demo_args, tmp_path, capsys):
    assert script.main(demo_args + ["--no-window", "--images", str(tmp_path / "missing.jpg")]) == 1
    captured = capsys.readouterr()
    assert "Skipped missing.jpg: cannot open the file" in captured.out
    assert "None of the pictures could be read" in captured.err
    with pytest.raises(SystemExit):
        script.main(demo_args + ["--images", "a.jpg", "--indices", "3"])


def test_window_opens_your_own_pictures(script, trained, tmp_path, monkeypatch):
    """U and the button open the file dialog (replaced here) and show the chosen pictures."""
    plt.switch_backend("Agg")
    model, test_images, test_labels = _model_and_test_set(trained)
    demo = script.Demo(model, test_images, test_labels, script.read_saved_run(model), out_dir=None)
    rows = [3, 17, 42]
    files = [_save_picture(tmp_path / f"{model.class_names[int(test_labels[r])]}_{r}.png", image)
             for r, image in zip(rows, test_images.get(np.array(rows)))]
    answers = iter([files, []])  # the three files, then a cancelled dialog
    monkeypatch.setattr(script, "choose_pictures", lambda fig, folder: next(answers))
    window = script.DemoWindow(demo, n=4)
    window.show(demo.run(demo.random_indices(4, 10), 10))
    canvas = window.fig.canvas
    canvas.draw()

    _click(canvas, window.buttons[0].ax)  # the "Open your pictures…" button
    assert window.rnd.pictures is not None and len(window.image_axes) == 3
    assert window.picture_folder == tmp_path
    # The class comes from the file names, and lossless copies get the test images' predictions.
    np.testing.assert_array_equal(window.rnd.true, test_labels[rows])
    np.testing.assert_array_equal(window.rnd.result.predicted, demo.run(rows).result.predicted)

    window.on_key(SimpleNamespace(key="u"))  # U again, then cancel: the pictures stay
    assert window.rnd.pictures is not None and len(window.image_axes) == 3
    plt.close("all")


# --------------------------------------------------------------------------- #
# The improved model (configs/improved.yaml): several patch sizes, 2x2 pyramid, colour
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def trained_improved(synthetic_dataset, tmp_path_factory):
    """A small model with the improved model's upgrades, trained and saved like a real run."""
    root = tmp_path_factory.mktemp("demo_improved")
    cfg = tiny_config(synthetic_dataset["data_dir"], root / "results", root / "cache")
    cfg.experiment_name = "improved"
    cfg.features.step, cfg.features.patch_sizes = 16, [16, 32]  # 36 + 25 = 61 patches, to stay fast
    cfg.encoding.pyramid_levels, cfg.encoding.color_bins = 2, 4
    cfg.classifier.n_jobs = 1
    cfg.validate()
    run_bovw(cfg)
    return cfg


def test_improved_model_live_prediction_equals_the_saved_evaluation(trained_improved, tmp_path):
    model, test_images, test_labels = _model_and_test_set(trained_improved)
    assert model.upgrades() == ["SIFT every 16 px at 2 sizes (16–32 px)", "2×2 spatial pyramid", "colour histogram"]
    rows = np.arange(len(test_labels))
    images = test_images.get(rows)
    result = classify_images(model, images)
    # The SVM sees 5 word histograms (whole image + 4 quarters) and the 4 x 4 x 4 colour histogram...
    assert result.histograms.shape == (len(rows), 5 * model.k + 4**3)
    assert result.words.shape == (len(rows), 61)
    # ...computed live exactly as in training, so every prediction equals the saved one.
    saved = pd.read_csv(output_paths(trained_improved, run_name(trained_improved))["predictions"])
    np.testing.assert_array_equal(result.predicted, saved["pred_full"].to_numpy())

    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_demo_grid(fig, model, images[:8], test_labels[:8], _subset(result, 8), title="test",
                   subtitle="line 1\nline 2", captions=[f"#{i}" for i in range(8)])
    fig.savefig(tmp_path / "grid_improved.png")
    fig = Figure(figsize=DEMO_FIGSIZE)
    draw_under_the_hood(fig, model, images[1], result, 1, what="test image #1", true_label=int(test_labels[1]))
    texts = " ".join(t.get_text() for t in fig.texts) + " ".join(ax.get_xlabel() for ax in fig.axes)
    assert "colour histogram" in texts and "4 image regions" in texts  # says what else the SVM gets
    fig.savefig(tmp_path / "under_the_hood_improved.png")


def _subset(result, n):
    return type(result)(*(getattr(result, f)[:n] for f in ("descriptors", "words", "histograms", "scores",
                                                              "predicted")))


def test_script_prefers_the_improved_model(script, demo_args, trained_improved, monkeypatch, capsys):
    improved = output_paths(trained_improved, run_name(trained_improved))["model"]
    monkeypatch.setattr(script, "improved_model_path", lambda data_dir=None: improved)
    monkeypatch.setattr(script, "DEFAULT_CONFIG_PATH", Path(demo_args[1]))  # the test config acts as the default
    no_k = [a for i, a in enumerate(demo_args) if i not in (0, 1, demo_args.index("--k"), demo_args.index("--k") + 1)]
    assert script.main(no_k + ["--no-window", "--n", "3", "--seed", "1"]) == 0  # nothing asked for: improved
    out = capsys.readouterr().out
    assert "Model: improved_unlabeled_k16_full_linear" in out and "add --main" in out
    assert "Same prediction as the saved evaluation for 3 of 3 images." in out  # read from its own results folder
    # --main, or any main-method choice (--k here), still gives the brief's model.
    assert script.main(no_k + ["--no-window", "--n", "3", "--seed", "1", "--main", "--k", "16"]) == 0
    assert "Model: test_unlabeled_k16_full_linear" in capsys.readouterr().out
    assert script.main(demo_args + ["--no-window", "--n", "3", "--seed", "1"]) == 0  # --config and --k given
    assert "Model: test_unlabeled_k16_full_linear" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.parse_args(["--model", "model.joblib", "--main"])
