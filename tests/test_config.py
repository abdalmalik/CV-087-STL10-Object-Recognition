"""Configuration loading, validation and overrides."""

from __future__ import annotations

import pytest

from stl10_bovw.config import ConfigError, config_from_dict, load_config, parse_set_override
from stl10_bovw.utils import PROJECT_ROOT


def test_shipped_configs_are_valid():
    for name in ("default.yaml", "quick.yaml"):
        cfg = load_config(PROJECT_ROOT / "configs" / name, use_env=False)
        assert cfg.vocabulary.n_descriptors >= max(cfg.vocabulary.k_sweep)
    quick = load_config(PROJECT_ROOT / "configs" / "quick.yaml", use_env=False)
    default = load_config(PROJECT_ROOT / "configs" / "default.yaml", use_env=False)
    assert quick.features == default.features  # so the feature cache is shared
    assert quick.results_dir != default.results_dir  # smoke tests never overwrite results


def test_unknown_key_and_bad_values_are_rejected():
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict({"vocabulary": {"size": 100}})
    with pytest.raises(ConfigError, match="protocol"):
        config_from_dict({"data": {"protocol": "half"}})
    with pytest.raises(ConfigError, match="integer"):
        config_from_dict({"vocabulary": {"k": "many"}})


def test_overrides_and_env_precedence(monkeypatch, tmp_path):
    key, value = parse_set_override("vocabulary.n_descriptors=50000")
    assert key == "vocabulary.n_descriptors" and value == 50000
    assert parse_set_override("features.patch_sizes=[16, 24]")[1] == [16, 24]
    monkeypatch.setenv("STL10_DATA_DIR", str(tmp_path / "from_env"))
    cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    assert cfg.data_dir == tmp_path / "from_env"
    assert cfg.cache_dir == tmp_path / "from_env" / "cache"
    cli = load_config(PROJECT_ROOT / "configs" / "default.yaml",
                      [("paths.data_dir", str(tmp_path / "from_cli")), ("vocabulary.k", 200)])
    assert cli.data_dir == tmp_path / "from_cli" and cli.vocabulary.k == 200  # CLI beats env


def test_yaml_scientific_notation_strings_are_coerced():
    cfg = config_from_dict({"classifier": {"c_grid": ["1e-3", 0.1]}, "vocabulary": {"n_descriptors": "1e5"}})
    assert cfg.classifier.c_grid == [0.001, 0.1] and cfg.vocabulary.n_descriptors == 100000
