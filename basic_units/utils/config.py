"""YAML experiment configs with single inheritance and dotted command-line overrides.

    # configs/exp_credit.yaml
    base: base.yaml          # path relative to this file; loaded first, then this file on top
    world: {n_noise: 4}

    load_config("configs/exp_credit.yaml", ["world.steps=1000", "seed=3"])

Sections merge key by key; lists and single values are replaced. A child file or an override may
only use keys its base already has, so a typo stops the run instead of silently running the
default. New settings are therefore added to `configs/base.yaml` first.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads 1e-3 (no decimal point) as a float. YAML 1.1 says string."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


def _parse(text: str):
    return yaml.load(text, Loader=_Loader)


def merge(base: dict, over: dict, _path: str = "") -> dict:
    """`over` on top of `base`, as a new dict. KeyError for a key `base` lacks, ValueError when a
    section meets a plain value. A null in `base` accepts anything."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        path = f"{_path}{key}"
        if key not in base:
            raise KeyError(f"unknown config key {path!r} (known here: {sorted(base)})")
        old = base[key]
        if isinstance(old, dict) and isinstance(value, dict):
            out[key] = merge(old, value, f"{path}.")
        elif old is not None and isinstance(old, dict) != isinstance(value, dict):
            raise ValueError(f"config key {path!r}: cannot swap a section and a single value")
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_file(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config inheritance cycle: {' -> '.join(map(str, (*seen, path)))}")
    cfg = _parse(path.read_text()) or {}
    parent = cfg.pop("base", None)
    if parent is None:
        return cfg
    return merge(_load_file(path.parent / parent, (*seen, path)), cfg)


def _parse_override(text: str) -> dict:
    """'a.b=1' -> {'a': {'b': 1}}"""
    key, sep, raw = text.partition("=")
    if not sep:
        raise ValueError(f"override must be key=value, got {text!r}")
    value = _parse(raw)
    for part in reversed(key.strip().split(".")):
        value = {part: value}
    return value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """The resolved config: `path`, its chain of bases, then `overrides` in order."""
    cfg = _load_file(Path(path))
    for text in overrides or []:
        cfg = merge(cfg, _parse_override(text))
    return cfg
