"""Evaluation: the metrics, and the report that recomputes every number from saved predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import classification_report

from stl10_bovw.evaluation import (calibration_bins, classification_report_table, compute_metrics,
                                   expected_calibration_error, top_k_accuracy)
from stl10_bovw.pipeline import output_paths, run_baseline, run_bovw, run_name
from stl10_bovw.report import build_report, protocol_checks, wilson_interval
from stl10_bovw.utils import load_json

from conftest import CLASS_NAMES, tiny_config
from test_explain import v2_config


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_precision_recall_f1_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 500)
    pred = np.where(rng.random(500) < 0.6, y, rng.integers(0, 10, 500))
    m = compute_metrics(y, pred, CLASS_NAMES)
    ref = classification_report(y, pred, labels=range(10), target_names=CLASS_NAMES, output_dict=True,
                                zero_division=0)
    for name in CLASS_NAMES:
        assert m["per_class_precision"][name] == pytest.approx(ref[name]["precision"])
        assert m["per_class_recall"][name] == pytest.approx(ref[name]["recall"])
        assert m["per_class_f1"][name] == pytest.approx(ref[name]["f1-score"])
    assert m["macro_f1"] == pytest.approx(ref["macro avg"]["f1-score"])
    assert m["weighted_f1"] == pytest.approx(ref["weighted avg"]["f1-score"])
    # The same table can be rebuilt from the confusion matrix alone (older metrics files have only that).
    table = classification_report_table(m, CLASS_NAMES).set_index("class")
    for name in CLASS_NAMES:
        assert table.loc[name, "f1"] == pytest.approx(ref[name]["f1-score"])
    assert table.loc["macro avg", "precision"] == pytest.approx(ref["macro avg"]["precision"])


def test_top_k_accuracy():
    scores = np.array([[0.9, 0.5, 0.1], [0.2, 0.3, 0.8], [0.4, 0.6, 0.5]])
    y = np.array([0, 1, 0])
    assert top_k_accuracy(y, scores, 1) == pytest.approx(1 / 3)  # only the first image is right at once
    assert top_k_accuracy(y, scores, 2) == pytest.approx(2 / 3)
    assert top_k_accuracy(y, scores, 3) == pytest.approx(1.0)


def test_calibration_error():
    # Every image predicted with 80% confidence, and 80% of them right: perfectly calibrated.
    probs = np.tile([0.8, 0.2], (10, 1))
    y = np.array([0] * 8 + [1] * 2)
    assert expected_calibration_error(y, probs) == pytest.approx(0.0)
    bins = calibration_bins(y, probs)
    assert int(bins["n"].sum()) == 10 and bins.loc[bins["n"] > 0, "accuracy"].item() == pytest.approx(0.8)
    # The same confidence, but all wrong: the error is the whole 80%.
    assert expected_calibration_error(np.ones(10, int), probs) == pytest.approx(0.8)
    m = compute_metrics(y, probs.argmax(1), ["a", "b"], scores=np.log(probs), probabilities=probs)
    assert m["log_loss"] == pytest.approx(-np.mean(np.log([0.8] * 8 + [0.2] * 2)))
    assert m["mean_confidence"] == pytest.approx(0.8) and m["top2_accuracy"] == 1.0


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = wilson_interval(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.2  # never below 0, unlike p +/- 1.96 SE


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def three_models(synthetic_dataset, tmp_path_factory):
    """A baseline, a plain BoVW model and a v2-style model, trained like real runs, with their configs."""
    root = tmp_path_factory.mktemp("report")
    configs = root / "configs"
    configs.mkdir()
    main = tiny_config(synthetic_dataset["data_dir"], root / "results", root / "cache")
    run_baseline(main)
    run_bovw(main)
    v2 = v2_config(synthetic_dataset["data_dir"], root / "v2")
    run_bovw(v2)
    for name, cfg in (("main.yaml", main), ("v2.yaml", v2)):
        d = cfg.to_dict()
        d.pop("resolved_paths")
        (configs / name).write_text(yaml.safe_dump(d), encoding="utf-8")
    specs = [("baseline", "Baseline", "main.yaml", True, []), ("main", "Main", "main.yaml", False, []),
             ("improved_v2", "V2", "v2.yaml", False, [])]
    return {"root": root, "configs": configs, "specs": specs, "main": main, "v2": v2}


def test_report_recomputes_every_saved_run(three_models, tmp_path):
    out = build_report(tmp_path / "evaluation", specs=three_models["specs"], configs_dir=three_models["configs"])
    comp = out["comparison"]
    assert comp["model"].tolist() == ["Baseline", "Main (brief)", "Improved v2"]
    assert comp["verified"].all()  # recomputed accuracy == the accuracy each run recorded
    main, v2 = three_models["main"], three_models["v2"]
    recorded = load_json(output_paths(v2, run_name(v2))["metrics"])["per_split"][0]
    assert comp.loc[2, "test_accuracy"] == pytest.approx(recorded["accuracy"])
    for row in (1, 2):  # both BoVW runs saved their scores: top-k accuracy is known
        assert comp.loc[row, "top3_accuracy"] >= comp.loc[row, "test_accuracy"]
    assert pd.isna(comp.loc[1, "log_loss"]) and comp.loc[2, "log_loss"] > 0  # only v2 has probabilities
    assert recorded["temperature"] > 0 and main.classifier.calibrate is False
    # Tables, figures and the page.
    for name in ("model_comparison.csv", "per_class_metrics.csv", "mcnemar.csv"):
        assert (tmp_path / "evaluation" / "tables" / name).exists()
    per_class = pd.read_csv(tmp_path / "evaluation" / "tables" / "per_class_metrics.csv")
    assert len(per_class) == 3 * len(CLASS_NAMES)
    assert len(out["mcnemar"]) == 2  # baseline -> main -> v2
    page = out["html"].read_text(encoding="utf-8")
    assert "Every number on this page was recomputed" in page and "McNemar" in page and "data:image/png;base64" in page
    best = max(out["runs"], key=lambda r: r.metrics["accuracy"])
    assert ("reliability" in out["figures"]) == (best.probabilities is not None)
    # The protocol checks read each run's own record.
    checks = " ".join(text for text, ok in protocol_checks(out["runs"][2]) if ok)
    assert "Mirror images" in checks and "temperature" in checks and "cross-validation" in checks


def test_the_report_needs_a_trained_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path / "evaluation", specs=[("main", "Main", "missing.yaml", False, [])],
                     configs_dir=tmp_path)
