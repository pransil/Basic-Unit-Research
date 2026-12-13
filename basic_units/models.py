"""The models compared in SPEC §4.5, assembled from the units.

M0   slow unit alone
"""

from __future__ import annotations

from basic_units.units.slow import SlowUnit


def build(name: str, cfg: dict, n_obs: int):
    if name == "M0":
        return SlowUnit(n_obs, **cfg["slow"])
    raise ValueError(f"unknown model {name!r}")
