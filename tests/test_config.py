"""Config: single inheritance, dotted --set overrides, and typos that fail loudly."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from basic_units.utils.config import load_config

REPO = Path(__file__).parents[1]


@pytest.fixture
def base(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "seed: 0\nslow: {lr: 0.001, hidden: 32}\ngaps: [40, 150]\nextra: null\n"
    )
    return tmp_path


def write(folder, name, text):
    (folder / name).write_text(text)
    return folder / name


# ---------------------------------------------------------------- inheritance


def test_child_overrides_only_what_it_names(base):
    path = write(base, "exp.yaml", "base: base.yaml\nslow: {hidden: 8}\ngaps: [10]\n")
    assert load_config(path) == {
        "seed": 0,
        "slow": {"lr": 0.001, "hidden": 8},
        "gaps": [10],  # lists are replaced, not merged
        "extra": None,
    }


def test_inheritance_chains_and_nearest_file_wins(base):
    write(base, "mid.yaml", "base: base.yaml\nseed: 1\nslow: {hidden: 8}\n")
    path = write(base, "leaf.yaml", "base: mid.yaml\nseed: 2\n")
    cfg = load_config(path)
    assert (cfg["seed"], cfg["slow"]) == (2, {"lr": 0.001, "hidden": 8})


def test_base_path_is_relative_to_the_child_file(base):
    (base / "sub").mkdir()
    path = write(base / "sub", "exp.yaml", "base: ../base.yaml\nseed: 5\n")
    assert load_config(path)["seed"] == 5


def test_inheritance_cycle_raises(tmp_path):
    write(tmp_path, "a.yaml", "base: b.yaml\n")
    write(tmp_path, "b.yaml", "base: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "a.yaml")


# ---------------------------------------------------------------- --set


def test_overrides_win_over_files_and_get_natural_types(base):
    path = write(base, "exp.yaml", "base: base.yaml\nseed: 1\n")
    cfg = load_config(path, ["seed=7", "slow.lr=3e-4", "gaps=[1, 2]", "extra=true"])
    assert cfg == {"seed": 7, "slow": {"lr": 3e-4, "hidden": 32}, "gaps": [1, 2], "extra": True}


def test_exponent_floats_without_a_decimal_point_are_floats(base):
    """PyYAML alone reads `3e-4` as the string '3e-4'."""
    path = write(base, "exp.yaml", "base: base.yaml\nslow: {lr: 1e-3}\n")
    lr = load_config(path)["slow"]["lr"]
    assert isinstance(lr, float) and lr == 1e-3


def test_override_value_may_contain_an_equals_sign(base):
    assert load_config(base / "base.yaml", ["extra=a=b"])["extra"] == "a=b"


# ---------------------------------------------------------------- mistakes fail loudly


@pytest.mark.parametrize("override", ["slow.lrr=1", "sloww.lr=1", "new=1"])
def test_unknown_override_key_raises(base, override):
    with pytest.raises(KeyError):
        load_config(base / "base.yaml", [override])


def test_override_without_equals_raises(base):
    with pytest.raises(ValueError, match="key=value"):
        load_config(base / "base.yaml", ["seed"])


@pytest.mark.parametrize("override", ["slow=3", "seed.x=1"])
def test_override_cannot_swap_a_section_and_a_value(base, override):
    with pytest.raises(ValueError, match=override[:4]):
        load_config(base / "base.yaml", [override])


def test_unknown_key_in_a_child_file_raises_and_names_it(base):
    path = write(base, "exp.yaml", "base: base.yaml\nslow: {hiden: 8}\n")
    with pytest.raises(KeyError, match="slow.hiden"):
        load_config(path)


def test_child_file_cannot_replace_a_section_with_a_value(base):
    path = write(base, "exp.yaml", "base: base.yaml\nslow: 3\n")
    with pytest.raises(ValueError, match="slow"):
        load_config(path)


# ---------------------------------------------------------------- the repo's own configs


def test_every_repo_config_loads():
    paths = sorted((REPO / "configs").glob("*.yaml"))
    assert REPO / "configs" / "base.yaml" in paths
    for path in paths:
        assert isinstance(load_config(path)["seed"], int), path


def test_base_yaml_matches_the_spec_observation_size():
    """SPEC 3.2: 16 retina + 3 lamps + 8 noise = 27 channels at the starting values."""
    world = load_config(REPO / "configs" / "base.yaml")["world"]
    assert (world["n_cells"], world["n_lamps"], world["n_noise"]) == (16, 3, 8)
    assert world["steps"] == 50_000


def test_resolved_config_survives_a_yaml_round_trip(base):
    cfg = load_config(base / "base.yaml", ["slow.lr=1e-7"])
    path = write(base, "resolved.yaml", yaml.safe_dump(cfg))
    assert load_config(path) == cfg
