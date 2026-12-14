"""Generates one long stream of observations, with ground truth and the oracle's predictions."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from basic_units.world.events import event_channels, event_names
from basic_units.world.extra import MEAN, NAMES, extra_channels
from basic_units.world.motifs import IDLE, MOTIF_NAMES, ONE_OFF, Rules, State
from basic_units.world.oracle import expected_next
from basic_units.world.shift import SHIFTING, SIGNALS, shift_channels


@dataclass(frozen=True)
class Stream:
    """One row per time step. `oracle[t]` predicts `obs[t + 1]`, as a model's output at t does.
    `layer0[t]` does too, for someone who knows the ball and the context lamp but no motifs.

    The truth arrays name the state shown at t. `motif` is an id from motifs.py (-1 between motifs,
    where `variant` and `step` are -1 too). The cues are `context`, `cell` and `direction`.
    """

    obs: np.ndarray
    oracle: np.ndarray
    layer0: np.ndarray
    cell: np.ndarray
    direction: np.ndarray
    context: np.ndarray
    motif: np.ndarray
    variant: np.ndarray
    step: np.ndarray
    groups: dict[str, slice]
    split: dict[int, int]  # motif id -> the step at which its variants first differ
    needed: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # group -> level needed at t (extra.py)


def _pick(options: tuple[tuple[float, State], ...], draw: float) -> State:
    """The option a uniform draw in [0, 1) falls on, when they are laid end to end."""
    for p, state in options:
        draw -= p
        if draw < 0:
            return state
    return options[-1][1]  # rounding left a sliver past the end


def _rules_over_time(cfg: dict) -> Callable[[int], Rules]:
    """The rules that decide the state at step t: motifs are off until their `start`."""
    starts = {name: cfg["motifs"][name]["start"] for name in MOTIF_NAMES[:ONE_OFF]}
    if not all(isinstance(s, int) and s >= 0 for s in starts.values()):
        raise ValueError(f"start: must be a step, 0 or later, got {starts}")
    phases = []
    for begin in sorted({0, *starts.values()}, reverse=True):
        now = copy.deepcopy(cfg)
        for name, start in starts.items():
            if start > begin:
                now["motifs"][name]["mean_gap"] = None
        phases.append((begin, Rules(now)))
    return lambda t: next(rules for begin, rules in phases if t >= begin)


def _walk(
    rules_at: Callable[[int], Rules], steps: int, window: list | None, rng: np.random.Generator
) -> list[State]:
    """The sequence of states. `window` is when the one-off may start, as shares of the stream."""
    rules = rules_at(0)
    state = rules.orbit[rng.integers(len(rules.orbit))]
    due = None if window is None else rng.uniform(*window) * steps
    draws = rng.random(steps)
    states = [state]
    for t in range(1, steps):
        if due is not None and t >= due and state.motif == IDLE:
            state, due = rules.start_one_off(state), None
        else:
            state = _pick(rules_at(t).next_states(state), draws[t])
        states.append(state)
    return states


def _join(blocks: list[np.ndarray], columns: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([*blocks, *(c[:, None] for c in columns)], axis=1).astype(np.float32)


def generate(cfg: dict, seed: int) -> Stream:
    """The stream for a `world` config and a seed. Events and noise have separate random streams, so
    changing the noise channels leaves the events as they were. So do the extra channels."""
    rules_at = _rules_over_time(cfg)
    rules = rules_at(0)  # for everything that does not depend on how often motifs start
    events, noise, more = np.random.default_rng(seed).spawn(3)
    states = _walk(rules_at, cfg["steps"], cfg["motifs"]["one_off"]["window"], events)

    foresee = cache(expected_next)
    signal = np.stack([rules.render(state) for state in states])
    no_motifs = np.stack([rules.render(rules.roll_on(state)) for state in states])
    static = noise.normal(0, cfg["noise_std"], (len(states), rules.n_noise))
    truth = np.array(states, dtype=np.int64)
    n_signal, n_obs = rules.n_signal, rules.n_signal + rules.n_noise
    extra = extra_channels(cfg["extra"], truth[:, State._fields.index("context")], static, more)
    extra |= shift_channels(cfg["extra"]["shift"], len(states), more)
    if cfg["extra"]["events"]:  # spawned only when on, so worlds without it stay as they were
        extra |= event_channels(cfg["extra"]["events"], len(states), more.spawn(1)[0])
    oracle = np.stack([foresee(rules_at(t + 1), s) for t, s in enumerate(states)])
    ignorant = np.concatenate([no_motifs, np.zeros_like(static)], axis=1)
    return Stream(
        obs=_join([signal, static], [c.obs for c in extra.values()]),
        oracle=_join([oracle], [c.oracle for c in extra.values()]),
        layer0=_join([ignorant], [c.oracle for c in extra.values()]),
        **{name: truth[:, i] for i, name in enumerate(State._fields)},
        groups={
            "retina": slice(0, rules.n_cells),
            "lamps": slice(rules.n_cells, n_signal),
            "noise": slice(n_signal, n_obs),
            **{name: slice(n_obs + i, n_obs + i + 1) for i, name in enumerate(extra)},
        },
        split=rules.split,
        needed={"noise": np.full(len(states), MEAN)} | {n: c.needed for n, c in extra.items()},
    )


def layout(cfg: dict) -> dict[str, slice]:
    """The channel groups that `generate` gives for a `world` config, without making the stream."""
    n_signal = cfg["n_cells"] + cfg["n_lamps"]
    n_obs = n_signal + cfg["n_noise"]
    extra = [name for name in NAMES if cfg["extra"][name]]
    if cfg["extra"]["shift"]:
        extra += [*SHIFTING, *SIGNALS]
    extra += event_names(cfg["extra"]["events"])
    return {
        "retina": slice(0, cfg["n_cells"]),
        "lamps": slice(cfg["n_cells"], n_signal),
        "noise": slice(n_signal, n_obs),
        **{name: slice(n_obs + i, n_obs + i + 1) for i, name in enumerate(extra)},
    }
